"""Qualitative ordering. Only database observations and archive rows carry game points."""
import json
import logging
import os
import re

import database as db
from answer_strategy import DEFAULT_GUESSES, TOPICS, classify
from question_rules import answer_allowed, compatible, is_subset, normalize

log = logging.getLogger(__name__)


def diagnostic(stage, **fields):
    if not log.isEnabledFor(logging.INFO):
        return
    text = json.dumps(fields, ensure_ascii=False, default=str)
    for variable in ("GROQ_API_KEY", "OPENAI_API_KEY"):
        secret = os.getenv(variable)
        if secret:
            text = text.replace(secret, "[redacted]")
    text = re.sub(r"(?:gsk_|sk-|Bearer )[A-Za-z0-9_.-]+", "[redacted]", text, flags=re.I)
    log.info("%s %s", stage, text)


def source_label(row):
    if row["source"] == "AI":
        return "AI " + row.get("ai_origin", "new")
    return row["source"]


def evidence(row):
    return {"Roblox": 4, "Archive": 3, "Related": 2, "AI": 1}.get(row["source"], 0)


def _quality(question, item, topic_sets, successful_words, broad_terms):
    name = db.answer_key(item["answer"])
    score = item.get("score")
    avg = item.get("average", score)
    if item.get("verified"):
        if avg >= 85:
            return (10, avg, score), "high confirmed same-question average"
        if avg >= 70:
            return (7, avg, score), "mixed results with multiple known plays"
        return (3 if avg >= 60 else 0, avg, score), "previous modest same-question score"

    obvious, overlooked, risky = topic_sets
    if name in obvious or name == normalize(question):
        return (2, evidence(item), 0), "immediate association for this prompt"
    if name in risky:
        return (1, evidence(item), 0), "recognition uncertain for this prompt"
    preferred = name in overlooked
    if score is not None:
        if score >= 85:
            return (9 if score==100 else 8, int(preferred), 0), "high exact archive result"
        return (3 if score>=60 else 0, score, 0), "modest exact archive result"
    if preferred:
        return (7, 1, int(item.get("match_kind")=="Normalized")), "recognizable overlooked topic example"
    if item.get("origin_band") == "low":
        return (2, 0, 0), "weak outcome on source prompt; current score unknown"
    if name in broad_terms:
        return (3, evidence(item), 0), "broader than a specific member of this candidate pool"
    if item.get("origin_band") == "strong":
        return (6, int(item.get("match_kind")=="Normalized"), item.get("match_confidence",0)), "high source result on a compatible prompt; current score unknown"
    if item["source"] == "Archive":
        return (5, 2, 0), "exact archive membership; points unknown"
    # A name can denote a song, object, place, etc. A shared broad domain alone is
    # insufficient to promote an archive witness into an unrelated question.
    witnesses = item.get("also_listed", ())
    if any(compatible(question,q) or is_subset(question,q) for q in witnesses):
        return (5, 1, 0), "name attested on compatible archive prompt"
    if item.get("near_weak"):
        return (3, 0, 0), "resembles an observed low-scoring answer more than a successful one"
    if successful_words.intersection(name.split()) or item.get("near_success"):
        return (5, 1, 0), "resembles a successful same-question candidate; score unknown"
    if item.get("off_topic"):
        return (2, 0, 0), "weak semantic fit against accepted examples"
    # Inclusion questions elicit compound names that repeat the place/container in
    # the prompt ("pocketknife" in a pocket). Use only as a tie-break for unknowns.
    location = re.search(r"\b(?:fits? in|atplace (?:at|in|on)) (?:your |an? |the )?([a-z]{4,})$", normalize(question))
    if location and name.startswith(location[1]):
        return (4,-1,0), "unverified name echoes the location or container in the prompt"
    letter_base = re.fullmatch(r"(.+) (?:starts|ends) with [a-z](?: or [a-z])*", normalize(question))
    if letter_base:
        broader = TOPICS.get(letter_base[1])
        if broader and any(name == db.answer_key(n) for n in broader.obvious):
            return (4,-1,0), "valid letter, but an immediate association in the parent category"
    if witnesses:
        return (4, 0, 0), "name attested elsewhere; contextual relevance and rarity uncertain"
    return (4, 0, 0), "eligible; recognition and rarity uncertain"


def merge_answers(question, *groups, rejected=()):
    banned = {db.answer_key(a) for a in rejected}
    unique = {}
    successful_words = set()
    for group in groups:
        for row in group:
            name = db.answer_key(row["answer"])
            if row.get("verified") and row.get("score") == 0:
                banned.add(name)
            if not name or name in banned or not answer_allowed(question,row["answer"]):
                continue
            if row.get("verified") and row.get("average", row["score"]) >= 85:
                successful_words.update(w for w in name.split() if len(w)>=4)
            old = unique.get(name)
            # Exact evidence survives duplicate predictions; keep the strongest related witness.
            if old is None or (evidence(row),row.get("origin_band")=="strong", row.get("match_confidence",0)) > (
                    evidence(old),old.get("origin_band")=="strong",old.get("match_confidence",0)):
                unique[name] = row
    topic = TOPICS.get(normalize(question))
    sets = tuple({db.answer_key(n) for n in group} for group in (topic.obvious,topic.overlooked,topic.risky)) if topic else (set(),set(),set())
    sets[0].update(DEFAULT_GUESSES.get(normalize(question), ()))
    broad_terms = {name.rsplit(" ",1)[-1] for name in unique if " " in name}
    ranked = []
    for name, row in unique.items():
        if name in banned:
            continue
        order, reason = _quality(question,row,sets,successful_words,broad_terms)
        ranked.append((order, dict(row, rank_reason=reason, rank_band=order[0])))
    # Stable ties retain the incumbent. Neither recency nor batch position is evidence.
    ranked.sort(key=lambda pair: pair[0],reverse=True)
    return [row for _,row in ranked]


def log_ranking(question, rows, stage, elapsed):
    diagnostic(stage, question=question, domain=classify(question)[0], letter_restricted=classify(question)[1],
               ranked=[(r["answer"],source_label(r),r.get("origin")) for r in rows],
               winner=rows[0]["rank_reason"] if rows else None, elapsed_ms=round(elapsed,1))


def needs_ai(rows):
    if not rows:
        return True
    # An already generated pool is reused. Expansion remains an explicit user action.
    if any(row.get("ai_origin") for row in rows):
        return False
    leader = rows[0]
    return leader.get("rank_band",0) < 6 or (
        leader.get("match_kind") == "Subset" and leader.get("rank_band",0) < 7)
