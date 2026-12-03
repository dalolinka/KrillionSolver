"""Run directly to refresh the archive, or pass an existing JSONL.GZ file."""
import argparse
import gzip
import json
import shutil
import tempfile
import urllib.request

from database import connect, init_db, key

URL = "https://raw.githubusercontent.com/Microhx/krillion-answers/main/data/krillion-answers.jsonl.gz"
UPSERT = """INSERT INTO answers(question,answer,score,verified) VALUES (?,?,?,0)
            ON CONFLICT(question,answer) DO UPDATE SET score=MAX(COALESCE(answers.score,0),excluded.score)
            WHERE answers.verified=0"""


def import_archive(stream):
    init_db()
    with connect() as c:
        batch, questions = [], set()
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            score = row.get("score")
            q, a = row.get("prompt", "").strip(), row.get("answer", "").strip()
            if score not in (85,100) or not q or not a:
                continue
            questions.add(q)
            batch.append((q,a,score))
            if len(batch) == 5000:
                c.executemany(UPSERT, batch)
                batch.clear()
        c.executemany(UPSERT, batch)
        c.executemany("INSERT OR IGNORE INTO catalog VALUES (?,?)", [(q,key(q)) for q in questions])
        return c.execute("SELECT count(*) FROM catalog").fetchone()[0], c.execute("SELECT count(*) FROM answers").fetchone()[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?")
    args = parser.parse_args()
    if args.file:
        with gzip.open(args.file, "rt", encoding="utf-8") as stream:
            counts = import_archive(stream)
    else:
        with tempfile.TemporaryFile() as tmp:
            with urllib.request.urlopen(URL, timeout=30) as response:
                shutil.copyfileobj(response, tmp)
            tmp.seek(0)
            with gzip.open(tmp, "rt", encoding="utf-8") as stream:
                counts = import_archive(stream)
    print(f"Archive ready · {counts[0]} questions · {counts[1]} answers")


if __name__ == "__main__":
    main()
