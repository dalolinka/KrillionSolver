"""Archive rows are immutable during play. Observations and predictions live separately."""
import hashlib
import json
import sqlite3
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from answer_strategy import CACHE_VERSION, model_name
from question_rules import clean_prompt

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "krillion.db"
SCORES = (0, 10, 15, 30, 60, 85, 100)


def key(text):
    return " ".join(unicodedata.normalize("NFKC", text).replace("’", "'").casefold().split()).rstrip(".?").strip()


def answer_key(text):
    text = unicodedata.normalize("NFKD", key(text))
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).replace("-", " ").split())


@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db():
    with connect() as c:
        c.execute("BEGIN IMMEDIATE")
        c.execute("""CREATE TABLE IF NOT EXISTS answers (
            id INTEGER PRIMARY KEY AUTOINCREMENT, question TEXT NOT NULL, answer TEXT NOT NULL,
            score INTEGER, verified INTEGER DEFAULT 0, UNIQUE(question, answer))""")
        c.execute("CREATE TABLE IF NOT EXISTS solver_meta (name TEXT PRIMARY KEY, value TEXT)")
        c.execute("""CREATE TABLE IF NOT EXISTS ranked_predictions (
            identity TEXT, model TEXT, strategy TEXT, answer_key TEXT, answer TEXT NOT NULL,
            PRIMARY KEY(identity, model, strategy, answer_key))""")
        c.execute("CREATE INDEX IF NOT EXISTS archive_answer_name ON answers(answer COLLATE NOCASE)")
        if c.execute("SELECT 1 FROM solver_meta WHERE name='history_v1'").fetchone():
            return
        c.execute("CREATE TABLE IF NOT EXISTS catalog (question TEXT PRIMARY KEY, identity TEXT NOT NULL)")
        c.execute("CREATE INDEX IF NOT EXISTS catalog_identity ON catalog(identity)")
        c.execute("""CREATE TABLE IF NOT EXISTS observations (
            id INTEGER PRIMARY KEY, identity TEXT NOT NULL, question TEXT NOT NULL,
            answer TEXT NOT NULL, score INTEGER NOT NULL, recorded_at TEXT, legacy_id INTEGER UNIQUE)""")
        c.execute("CREATE INDEX IF NOT EXISTS observations_identity ON observations(identity)")
        c.execute("""CREATE TABLE IF NOT EXISTS predictions (
            identity TEXT NOT NULL, answer_key TEXT NOT NULL, answer TEXT NOT NULL,
            model TEXT NOT NULL, position INTEGER NOT NULL, PRIMARY KEY(identity,answer_key))""")
        c.execute("""CREATE TABLE IF NOT EXISTS embeddings (
            model TEXT NOT NULL, question TEXT NOT NULL, vector BLOB NOT NULL, PRIMARY KEY(model,question))""")
        questions = c.execute("SELECT DISTINCT question FROM answers").fetchall()
        c.executemany("INSERT OR IGNORE INTO catalog VALUES (?,?)", [(q, key(q)) for q, in questions])
        for row in c.execute("SELECT id,question,answer,score FROM answers WHERE verified=1 AND score IS NOT NULL"):
            i, q, a, s = row
            c.execute("""INSERT OR IGNORE INTO observations(identity,question,answer,score,legacy_id)
                         VALUES (?,?,?,?,?)""", (key(q), q, a, s, i))
        c.execute("INSERT INTO solver_meta VALUES ('history_v1','1')")


def import_json():
    path = ROOT / "answers.json"
    if not path.exists():
        return
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    with connect() as c:
        c.execute("BEGIN IMMEDIATE")
        previous = c.execute("SELECT value FROM solver_meta WHERE name='seed_digest'").fetchone()
        if previous and previous[0] == digest:
            return
        for q, items in json.loads(content).items():
            c.execute("INSERT OR IGNORE INTO catalog VALUES (?,?)", (q, key(q)))
            for item in items:
                a, s, v = item["answer"], item.get("score"), bool(item.get("verified"))
                cursor = c.execute("INSERT OR IGNORE INTO answers(question,answer,score,verified) VALUES (?,?,?,?)",
                                   (q, a, s, v))
                if cursor.rowcount and v and s is not None:
                    c.execute("""INSERT INTO observations(identity,question,answer,score,legacy_id)
                                 VALUES (?,?,?,?,?)""", (key(q), q, a, s, cursor.lastrowid))
        c.execute("INSERT OR REPLACE INTO solver_meta VALUES ('seed_digest',?)", (digest,))


def get_questions():
    with connect() as c:
        return [q for q, in c.execute("SELECT question FROM catalog ORDER BY question")]


def save_score(question, answer, score):
    question, answer = question.strip(), answer.strip()
    if not question or not answer or score not in SCORES:
        raise ValueError("Choose a question, answer and valid game score.")
    with connect() as c:
        c.execute("INSERT OR IGNORE INTO catalog VALUES (?,?)", (question, key(question)))
        c.execute("""INSERT INTO observations(identity,question,answer,score,recorded_at)
                     VALUES (?,?,?,?,strftime('%Y-%m-%dT%H:%M:%fZ','now'))""", (key(question), question, answer, score))


def get_rejected_answers(question):
    with connect() as c:
        return [a for a, in c.execute("SELECT DISTINCT answer FROM observations WHERE identity=? AND score=0",
                                      (key(question),))]


def get_answers(question, limit=48):
    identity = key(question)
    with connect() as c:
        history = c.execute("SELECT answer,score FROM observations WHERE identity=? ORDER BY id", (identity,))
        records = {}
        banned = set()
        for a, s in history:
            k = answer_key(a)
            if s == 0:
                banned.add(k)
            old = records.get(k)
            count = old["count"] if old else 0
            total = old["total"] if old else 0
            records[k] = dict(answer=a, score=s, total=total+s, count=count+1, verified=1,
                              source="Roblox", average=(total+s)/(count+1))
        items = [r for k, r in records.items() if k not in banned]
        for q, in c.execute("SELECT question FROM catalog WHERE identity=?", (identity,)):
            rows = c.execute("""SELECT answer,score FROM answers WHERE question=? AND verified=0
                AND (score IS NULL OR score>0) ORDER BY score DESC, id LIMIT ?""", (q, limit+len(records)))
            items.extend(dict(answer=a, score=s, verified=0, source="Archive")
                         for a, s in rows if answer_key(a) not in records)
        return items


def previous_results(question):
    """All recorded plays for this exact question, including repeated and rejected attempts."""
    with connect() as c:
        rows = c.execute("SELECT answer,score FROM observations WHERE identity=? ORDER BY id", (key(question),))
        history = {}
        for answer, score in rows:
            history.setdefault(answer_key(answer), {"answer": answer, "scores": []})["scores"].append(score)
    return list(history.values())


def archive_witnesses(names, question):
    """Indexed lookups for AI names outside the first page of archive results."""
    witnesses = {}
    with connect() as c:
        exact = [q for q, in c.execute("SELECT question FROM catalog WHERE identity=?", (key(question),))]
        for name in names:
            witness = {}
            for q in exact:
                row = c.execute("""SELECT score FROM answers WHERE answer=? COLLATE NOCASE AND question=?
                                   AND verified=0 ORDER BY score DESC LIMIT 1""", (name,q)).fetchone()
                if row:
                    witness = {"source":"Archive","score":row[0],"origin":q}
                    break
            if not witness:
                other = c.execute("""SELECT DISTINCT question FROM answers INDEXED BY archive_answer_name
                                     WHERE answer=? COLLATE NOCASE AND (score IS NULL OR score>0) LIMIT 6""",
                                  (name,)).fetchall()
                witness = {"also_listed":tuple(q for q, in other)}
            witnesses[answer_key(name)] = witness
    return witnesses


def get_predictions(question, model=None, version=None):
    with connect() as c:
        names = [a for a, in c.execute("""SELECT answer FROM ranked_predictions
                 WHERE identity=? AND model=? AND strategy=? ORDER BY rowid""",
                 (key(clean_prompt(question)), model or model_name(), version or CACHE_VERSION))]
    evidence = archive_witnesses(names, question) if names else {}
    return [dict(dict(answer=a, score=None, verified=0, source="AI", ai_origin="cached"),
                 **evidence[answer_key(a)]) for a in names]


def cache_predictions(question, model, names, version=None):
    with connect() as c:
        c.executemany("INSERT OR IGNORE INTO ranked_predictions VALUES (?,?,?,?,?)",
                      [(key(clean_prompt(question)), model, version or CACHE_VERSION, answer_key(a), a) for a in names])
