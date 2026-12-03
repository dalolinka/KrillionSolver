import logging
import threading
import time
from collections import OrderedDict
from functools import lru_cache

from rapidfuzz import fuzz
from rapidfuzz.distance import DamerauLevenshtein

import database as db
from candidate_ranking import diagnostic, log_ranking, merge_answers
from embeddings import Encoder
from question_rules import CATEGORIES, answer_allowed, compatible, is_subset, normalize, profile

log = logging.getLogger(__name__)


class SearchIndex:
    def __init__(self):
        self.questions = ()
        self.direct = {}
        self.normalized = {}
        self.vocabulary = set()
        self.encoder = None
        self.answer_vectors = OrderedDict()
        self.matrix = None
        self.lock = threading.RLock()

    def refresh(self):
        questions = tuple(db.get_questions())
        if self.questions == questions:
            return
        self.questions = questions
        self.direct = {}
        self.normalized = {}
        self.vocabulary = set()
        for q in questions:
            self.direct.setdefault(db.key(q), q)
            self.normalized.setdefault(normalize(q), []).append(q)
            self.vocabulary.update(normalize(q).split())
            profile(q)
        self.matrix = None
        self.matches.cache_clear()

    def warm(self):
        with self.lock:
            self.refresh()
            if self.encoder is None:
                self.encoder = Encoder()
            if self.matrix is None:
                self.matrix = self.encoder.corpus(self.questions)

    @lru_cache(maxsize=128)
    def matches(self, prompt):
        direct = self.direct.get(db.key(prompt))
        normalized = self.normalized.get(normalize(prompt), [])
        matches = [(direct, 100., "Exact")] if direct else []
        matches.extend((q, 100., "Normalized") for q in normalized if q != direct)
        if matches:
            return matches

        self.warm()
        if not self.questions:
            return []
        words = normalize(prompt).split()
        for i, word in enumerate(words):
            if len(word) >= 6 and word.isalpha() and word not in self.vocabulary and word not in CATEGORIES:
                close = [term for term in CATEGORIES if DamerauLevenshtein.distance(term, word, score_cutoff=1) <= 1]
                if len(close) == 1:
                    words[i] = close[0]
        repaired = " ".join(words)
        semantic = self.matrix @ self.encoder.encode([prompt])[0]
        for q, cosine in zip(self.questions, semantic):
            if not compatible(prompt, q) and not compatible(repaired, q):
                continue
            left = profile(repaired)[4] - profile(q)[4]
            right = profile(q)[4] - profile(repaired)[4]
            if left and right and left <= self.vocabulary and right <= self.vocabulary:
                # Two established different words are a poor basis for an OCR correction.
                continue
            a, b = repaired, normalize(q)
            fuzzy = max(fuzz.ratio(a, b), fuzz.token_sort_ratio(a, b))
            if fuzzy >= 91 or cosine >= .70:
                similarity = .45 * fuzzy + .55 * float(cosine) * 100
                matches.append((q, min(99., similarity), "Fuzzy" if fuzzy >= 91 else "Semantic"))
        return sorted(matches, key=lambda m: m[1], reverse=True)[:3]


INDEX = SearchIndex()


def warm_search():
    db.init_db()
    db.import_json()
    INDEX.warm()



def annotate_similarity(question, predictions, played):
    """Compare to actual gameplay examples in batches on the local/AI worker."""
    positive = [r["answer"] for r in played if r.get("verified") and r["average"] >= 85][:4]
    weak = [r["answer"] for r in played if r.get("verified") and r["average"] <= 60][:4]
    unknown = [row for row in predictions if row["source"] == "AI"]
    if not unknown or not (positive or weak):
        return
    start = time.perf_counter()
    with INDEX.lock:
        if INDEX.encoder is None:
            INDEX.warm()
        names = dict.fromkeys([*positive,*weak,*(r["answer"] for r in unknown)])
        cache = INDEX.answer_vectors
        missing = [name for name in names if name not in cache]
        for start_at in range(0,len(missing),32):
            batch = missing[start_at:start_at+32]
            cache.update(zip(batch,INDEX.encoder.encode(batch)))
        for row in unknown:
            vector = cache[row["answer"]]
            good = max((float(vector @ cache[a]) for a in positive), default=-1.)
            bad = max((float(vector @ cache[a]) for a in weak), default=-1.)
            row["near_success"] = good >= .58 and good > bad
            row["near_weak"] = bad >= .72 and bad > good+.12
            row["off_topic"] = len(positive) >= 2 and good < .08
        for name in names:
            cache.move_to_end(name)
        while len(cache) > 1024:
            cache.popitem(last=False)
    diagnostic("comparison_to_successes", question=question, count=len(predictions),
               elapsed_ms=round((time.perf_counter()-start)*1000,1))


def search(question):
    start = time.perf_counter()
    question = question.strip()
    if not question:
        return [], [], 0.
    with INDEX.lock:
        INDEX.refresh()
        matches = INDEX.matches(question)
        subsets = [q for q in INDEX.questions if is_subset(question, q)]
    items = db.get_answers(question)
    rows = list(items)
    context = []

    def add_related(q, group, kind, confidence):
        valid = merge_answers(q, group, rejected=db.get_rejected_answers(q))
        if not valid:
            return
        context.append({"question": q, "match": kind, "confidence":round(confidence),
                        "examples": [{"answer": r["answer"], "source": r["source"], "score_here": r["score"]}
                                     for r in valid[:4]]})
        if db.key(q) != db.key(question):
            for r in valid[:12]:
                value = r.get("average", r.get("score"))
                band = "unknown" if value is None else ("strong" if value >= 85 else "low")
                rows.append(dict(answer=r["answer"], verified=0, score=None, source="Related", origin=q,
                                 origin_band=band, match_kind=kind, match_confidence=confidence))

    for q, confidence, kind in matches:
        add_related(q, items if db.key(q) == db.key(question) else db.get_answers(q), kind, confidence)
    for q in subsets:
        add_related(q, db.get_answers(q, 8), "Subset", 0)
    rejected = db.get_rejected_answers(question)
    cached = db.get_predictions(question)
    annotate_similarity(question, cached, items)
    diagnostic("retrieval", question=question, matches=matches, subsets=subsets,
               elapsed_ms=round((time.perf_counter()-start)*1000,1))
    ranking_start = time.perf_counter()
    result = merge_answers(question, rows, cached, rejected=rejected)
    log_ranking(question, result, "local_ranking", (time.perf_counter()-ranking_start)*1000)
    elapsed = (time.perf_counter()-start)*1000
    log.info("local elapsed_ms=%.1f candidates=%d match=%s", elapsed, len(result), matches[0][2] if matches else "none")
    # Preserve the direct match, then prefer groups with game evidence and fresh
    # examples over repeated variants of the same archive question.
    selected = []
    seen = set()
    while context and len(selected) < 8:
        def relevance(group):
            examples = group["examples"]
            return (group["match"] in {"Exact","Normalized"},
                    any(ex["source"]=="Roblox" and (ex["score_here"] or 0)>=85 for ex in examples),
                    sum(db.answer_key(ex["answer"]) not in seen for ex in examples))
        group = max(context,key=relevance)
        selected.append(group)
        seen.update(db.answer_key(ex["answer"]) for ex in group["examples"])
        context.remove(group)
    return result, selected, (time.perf_counter()-start)*1000


def solve_question(question):
    answers, _, _ = search(question)
    with INDEX.lock:
        matches = INDEX.matches(question) if question.strip() else []
    return question if answers else None, matches[0][1] if matches else 0., answers


def get_database_context(question, limit=8):
    return search(question)[1][:limit]
