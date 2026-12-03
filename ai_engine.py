import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

import database as db
from answer_strategy import CACHE_VERSION, COMPACT_PROMPT, SYSTEM_PROMPT, TOPICS, classify, model_name
from candidate_ranking import diagnostic, log_ranking, merge_answers
from question_rules import answer_allowed, clean_prompt, normalize

log = logging.getLogger(__name__)

_gate = threading.Lock()
_retry_at = 0.


@lru_cache(maxsize=1)
def client():
    secret = os.getenv("GROQ_API_KEY")
    if not secret:
        raise RuntimeError("Missing GROQ_API_KEY in .env.")
    return OpenAI(api_key=secret, base_url="https://api.groq.com/openai/v1",
                  timeout=httpx.Timeout(9., connect=3., write=3., pool=2.), max_retries=0)


def request_fields(model, compact):
    return dict(model=model, reasoning_effort="low", temperature=.6, response_format={"type":"json_object"},
                max_completion_tokens=440 if compact else 1024,
                messages=[{"role":"system","content":COMPACT_PROMPT if compact else SYSTEM_PROMPT},
                          {"role":"user","content":""}])


def payload(question, excluded, context, compact=False, history=(), incumbents=(), expand=False, model=None):
    label, letters, guidance = classify(question)
    data = {"question":clean_prompt(question), "subject":label, "letter_restricted":letters, "strategy":guidance,
            "mode":"explore other subcategories" if expand else "initial suggestions",
            "previous_results":[], "incumbents":[], "exclude":[], "database_context":[]}
    envelope = request_fields(model or model_name(),compact)
    def encode():
        return json.dumps(data,ensure_ascii=True,separators=(",",":"))
    def fits():
        body = encode()
        envelope["messages"][-1]["content"] = body
        return len(body) <= (1150 if compact else 4000) and len(json.dumps(envelope,ensure_ascii=True)) <= (2300 if compact else 6600)
    if not fits():
        raise ValueError("Question exceeds the Groq request budget.")
    def add(field, entries):
        for entry in entries:
            data[field].append(entry)
            if not fits():
                data[field].pop()
                break
    # Round-robin across high, modest and rejected results before filling the remaining budget.
    buckets = [[],[],[]]
    for item in history:
        scores=item["scores"]
        counts={s:scores.count(s) for s in sorted(set(scores))}
        bucket=2 if 0 in counts else (0 if sum(scores)/len(scores)>=85 else 1)
        buckets[bucket].append({"answer":item["answer"],"points_counts":counts})
    outcomes=[b[i] for i in range(max(map(len,buckets),default=0)) for b in buckets if i<len(b)]
    add("previous_results",outcomes[:(3 if compact else 12)])
    add("incumbents",[{"answer":r["answer"],"assessment":r.get("rank_reason","unknown")} for r in incumbents[:(1 if compact else 4)]])
    for group in context[:(2 if compact else 6)]:
        add("database_context",[{"question":group["question"],"match":group.get("match","related"),
                                 "examples":group["examples"][:(1 if compact else 2)]}])
    add("exclude",excluded[:(16 if compact else 64)])
    if compact and (topic:=TOPICS.get(normalize(question))):
        data["examples"]={"avoid":topic.obvious[:2],"consider":topic.overlooked[:2]}
        if not fits():
            data.pop("examples")
    return encode()


def retry_delay(headers):
    value = headers.get("retry-after", "2")
    try:
        return max(0., float(value))
    except ValueError:
        try:
            return max(0., (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return 2.


def generate_answers(question, excluded=None, context=None, incumbents=(), expand=False):
    global _retry_at
    question = question.strip()
    if not question or len(question) > 500:
        raise ValueError("Enter a question of 1–500 characters.")
    excluded = list(dict.fromkeys(excluded or []))
    with _gate:
        started=time.perf_counter()
        model=model_name()
        history=db.previous_results(question)
        discouraged=[r["answer"] for r in history if 0 in r["scores"] or sum(r["scores"])/len(r["scores"])<=60]
        exclusions=list(dict.fromkeys([*discouraged,*excluded]))
        blocked={db.answer_key(a) for a in exclusions}
        def available():
            return [r for r in db.get_predictions(question,model) if db.answer_key(r["answer"]) not in blocked
                    and answer_allowed(question,r["answer"])]
        def ranked(rows):
            from solver import annotate_similarity
            t=time.perf_counter()
            played=db.get_answers(question,limit=0)
            annotate_similarity(question,rows,played)
            # A result can be recorded while the provider is answering.
            current_blocks = [*discouraged, *db.get_rejected_answers(question)]
            current_blocks.extend(r["answer"] for r in played if r.get("verified") and r["average"] <= 60)
            # Real scores remain in the local list; use their signal for ranking these additions.
            ordered=merge_answers(question, played, rows, rejected=current_blocks)
            keys={db.answer_key(r["answer"]) for r in rows}
            ordered=[r for r in ordered if db.answer_key(r["answer"]) in keys]
            log_ranking(question,ordered,"ai_ranking",(time.perf_counter()-t)*1000)
            return ordered
        cached=available()
        diagnostic("ai_cache",question=question,model=model,version=CACHE_VERSION,hits=len(cached),
                   elapsed_ms=round((time.perf_counter()-started)*1000,1))
        if cached:
            return ranked(cached)
        if time.monotonic() < _retry_at:
            raise RuntimeError(f"Groq rate limit. Retry in {int(_retry_at-time.monotonic())+1} s.")
        if context is None:
            from solver import get_database_context
            context = get_database_context(question)
        start = time.perf_counter()
        compact = False
        for attempt in range(2):
            body=payload(question,exclusions,context,compact,history,incumbents,expand,model)
            fields=request_fields(model,compact)
            fields["messages"][-1]["content"]=body
            diagnostic("groq_request",question=question,classification=classify(question)[:2],
                       model=model,version=CACHE_VERSION,bytes=len(json.dumps(fields,ensure_ascii=True)),
                       completion_limit=fields["max_completion_tokens"],mode="expand" if expand else "initial")
            try:
                response=client().chat.completions.create(**fields)
                break
            except APIStatusError as exc:
                code = exc.status_code
                log.warning("groq status=%d elapsed_ms=%.0f", code, (time.perf_counter()-start)*1000)
                if code == 413 and not attempt:
                    compact = True
                    continue
                if code == 429:
                    delay = retry_delay(exc.response.headers)
                    _retry_at = time.monotonic()+delay
                    if not attempt and delay <= 1.5:
                        time.sleep(delay)
                        continue
                    raise RuntimeError(f"Groq rate limit. Retry in {int(delay)+1} s.") from None
                raise RuntimeError(f"Groq HTTP {code}. " + {401:"Check the API key.", 413:"Context too large."}.get(code, "Try again later.")) from None
            except APITimeoutError:
                raise RuntimeError("Groq timed out. Local answers remain available.") from None
            except APIConnectionError:
                raise RuntimeError("Could not reach Groq. Check the connection.") from None
        log.info("groq elapsed_ms=%.0f payload_bytes=%d", (time.perf_counter()-start)*1000, len(body))
        try:
            data = json.loads(response.choices[0].message.content or "")
            values = data["answers"]
            if not isinstance(values, list):
                raise ValueError
        except (ValueError, TypeError, KeyError, IndexError):
            raise RuntimeError("Groq returned an unreadable answer list.") from None
        filtering=time.perf_counter()
        diagnostic("groq_raw",question=question,model=getattr(response,"model",None) or model,
                   names=[a[:160] if isinstance(a,str) else "<invalid entry>" for a in values[:32]],
                   elapsed_ms=round((filtering-start)*1000,1))
        names = []
        seen = blocked.copy()
        for item in values:
            if not isinstance(item, str):
                continue
            a = item.strip()
            if (not 1 <= len(a) <= 80 or any(ch in a for ch in "()[]{}\r\n|") or
                    re.match(r"^(?:\d+[.)]|[-*•])\s",a) or db.answer_key(a) in seen or not answer_allowed(question, a)):
                continue
            names.append(a)
            seen.add(db.answer_key(a))
            if len(names) == 8:
                break
        diagnostic("ai_filtered",question=question,names=names,elapsed_ms=round((time.perf_counter()-filtering)*1000,1))
        if not names:
            raise RuntimeError("Groq returned no additional eligible answers.")
        db.cache_predictions(question, model, names)
        fresh={db.answer_key(a) for a in names}
        rows=available()
        for row in rows:
            if db.answer_key(row["answer"]) in fresh:
                row["ai_origin"]="new"
        return ranked(rows)
