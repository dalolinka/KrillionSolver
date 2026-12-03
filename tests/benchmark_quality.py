"""Replay a deliberately mixed offline AI shortlist for each question against a private archive copy."""
import argparse
import json
import sqlite3
import statistics
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import ai_engine as ai
import database as db
from candidate_ranking import merge_answers
from solver import search, warm_search


def benchmark():
    cases=json.loads(Path(__file__).with_name("quality_cases.json").read_text(encoding="utf8"))
    snapshot=Path(__file__).with_name("replay-"+uuid.uuid4().hex+".db")
    scores=[]
    try:
        with db.connect() as source, sqlite3.connect(snapshot) as dest:
            source.backup(dest)
        dest.close()
        with patch.object(db,"DB_PATH",snapshot), patch.object(ai,"client") as client:
            warm_search()
            with db.connect() as c:
                # Isolate this replay from any user's current AI cache.
                c.execute("DELETE FROM ranked_predictions")
            for case in cases:
                q=case["question"]
                initial,ctx,ms=search(q)
                raw=[case["obvious"],*case["overlooked"][:1],case["invalid"],case["overlooked"][1]]
                mock=client.return_value.chat.completions.create
                mock.return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                    content=json.dumps({"answers":raw})))])
                start=time.perf_counter()
                try:
                    generated=ai.generate_answers(q,[r["answer"] for r in initial],ctx,initial[:4],True)
                except RuntimeError as e:
                    if "no additional eligible" not in str(e):
                        raise
                    generated=[]
                final=merge_answers(q,initial,generated,rejected=db.get_rejected_answers(q))
                leader=final[0] if final else {}
                scores.append(dict(question=q,local=initial[0]["answer"] if initial else None,
                                   best=leader.get("answer"),source=leader.get("source"),
                                   reason=leader.get("rank_reason"),raw=raw,matched=[g["question"] for g in ctx],
                                   obvious=leader.get("answer")==case["obvious"],invalid=leader.get("answer")==case["invalid"],
                                   local_ms=round(ms,1),replay_ms=round((time.perf_counter()-start)*1000,1)))
    finally:
        snapshot.unlink(missing_ok=True)
    return scores


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    rows=benchmark()
    if args.output:
        args.output.write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding="utf8")
    for r in rows:
        print(ascii((r["question"],r["local"],r["best"],r["source"])))
    print("Cases",len(rows),"obvious leaders",sum(r["obvious"] for r in rows),
          "invalid controls leading",sum(r["invalid"] for r in rows),
          "median/max local ms",statistics.median(r["local_ms"] for r in rows),max(r["local_ms"] for r in rows))
