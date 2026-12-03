import io
import json
import uuid
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from openai import APIStatusError

import ai_engine as ai
from answer_strategy import model_name
import database as db
import solver
from import_dataset import import_archive
from question_rules import answer_allowed, compatible


class IsolatedDatabase:
    def setUp(self):
        folder = Path(__file__).resolve().parent / ("run-" + uuid.uuid4().hex)
        folder.mkdir()
        self.addCleanup(folder.rmdir)
        self.addCleanup((folder / "test.db").unlink, missing_ok=True)
        for obj, attr, value in [(db,"DB_PATH",folder/"test.db"),(db,"ROOT",folder),(solver,"INDEX",solver.SearchIndex())]:
            p = patch.object(obj, attr, value)
            p.start()
            self.addCleanup(p.stop)
        with db.connect() as c:
            c.execute("""CREATE TABLE answers(id INTEGER PRIMARY KEY,question TEXT,answer TEXT,
                        score INTEGER,verified INTEGER DEFAULT 0,UNIQUE(question,answer))""")
            c.executemany("INSERT INTO answers(question,answer,score,verified) VALUES (?,?,?,?)", [
                ("Name the capital city of any country","Ngerulmud",100,0),
                ("Name an African capital city","Moroni",85,1),
                ("Name a US state capital","Salem",100,1),
                ("Name a farm animal","Alpaca",85,0),
                ("Name a farm animal","Pig",10,1),
                ("Name a farm animal","Wasp",0,1),
            ])
        db.init_db()

class SearchTests(IsolatedDatabase, unittest.TestCase):
    def test_migration_archive_and_observations(self):
        db.init_db()
        q = "Name a farm animal"
        db.save_score(q,"Alpaca",100)
        db.save_score(q,"alpaca",60)
        db.save_score(q,"Wasp",85)
        db.cache_predictions(q,model_name(),["Wasp","Pig","Alpaca","Mule"])
        rows,_,_ = solver.search(q)
        self.assertEqual({"alpaca","mule","pig"}, {db.key(r["answer"]) for r in rows})
        self.assertEqual("alpaca", db.answer_key(rows[0]["answer"]))
        learned = next(r for r in rows if db.key(r["answer"])=="alpaca")
        self.assertEqual((60,80,2), (learned["score"],learned["average"],learned["count"]))
        with db.connect() as c:
            self.assertEqual(85,c.execute("SELECT score FROM answers WHERE answer='Alpaca'").fetchone()[0])
            self.assertEqual(7,c.execute("SELECT count(*) FROM observations").fetchone()[0])

    def test_related_points_and_rejection(self):
        q = "Name a national capital city"
        rows,_,_ = solver.search(q)
        self.assertEqual(["Ngerulmud","Moroni"], [r["answer"] for r in rows])
        self.assertTrue(all(r["score"] is None and r["source"]=="Related" for r in rows))
        db.save_score(q,"Ngerulmud",0)
        db.cache_predictions(q,model_name(),["Ngerulmud"])
        self.assertEqual(["Moroni"],[r["answer"] for r in solver.search(q)[0]])
        self.assertEqual(100,solver.search("Name the capital city of any country")[0][0]["score"])

    def test_semantic_retrieval_and_embedding_cache(self):
        solver.warm_search()
        rows, context, _ = solver.search("Which animal would you typically encounter on a farm?")
        self.assertTrue(rows)
        self.assertEqual("Semantic",context[0]["match"])
        with patch.object(solver.Encoder,"encode",side_effect=AssertionError("Recomputed stored vectors")):
            solver.SearchIndex().warm()

    def test_ocr_typo_keeps_origin_and_rejects_accent_variants(self):
        rows,context,_ = solver.search("Name a farm animla")
        self.assertEqual("Fuzzy",context[0]["match"])
        self.assertTrue(all(r["score"] is None for r in rows))
        q = "Name a party item"
        db.save_score(q,"Piñata",0)
        db.cache_predictions(q,model_name(),["Pinata","Cake Server"])
        self.assertEqual(["Cake Server"],[r["answer"] for r in solver.search(q)[0]])

    def test_scopes_and_answer_constraints(self):
        for a,b in [
            ("country with the letter A in its name","country without the letter A in its name"),
            ("a country that starts with A or C","a country that starts with A or B"),
            ("a city in Austria","a city in Australia"),("a city in North America","a city in South America"),
            ("a national capital","a state capital"),("a horror movie","a horror movie franchise"),
            ("a river over 100 miles","a river under 100 miles"),("a river over 100 miles","a river over 200 miles"),
        ]:
            self.assertFalse(compatible(a,b), (a,b))
        for q,a,valid in [
            ("Name an animal whose name starts with A or C","Capybara",True),
            ("Name an animal whose name starts with A or C","Badger",False),
            ("Name a country whose name ends in the letter A","Benin",False),
            ("Name a country without the letter A in its name","Canada",False),
            ("Name a country whose second letter is O","Canada",False),
            ("Name a country with a four-letter English name","Peru",True),
            ("Name a country with a four-letter English name","Poland",False),
            ("Name an animal whose name is 7 or more letters","Ox",False),
            ("Name a sport played without a ball","Archery",True),
        ]:
            self.assertEqual(valid,answer_allowed(q,a),(q,a))

    def test_import_atomicity_and_catalog(self):
        good = json.dumps(dict(prompt="New prompt",answer="Example",score=85))
        with self.assertRaises(ValueError):
            import_archive(io.StringIO(good+"\nnot json"))
        self.assertNotIn("New prompt",db.get_questions())
        import_archive(io.StringIO(good))
        self.assertIn("New prompt",db.get_questions())


class ProviderTests(IsolatedDatabase, unittest.TestCase):
    def setUp(self):
        super().setUp()
        ai._retry_at = 0
        self.addCleanup(setattr,ai,"_retry_at",0)
        self.create = Mock()
        fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.create)))
        p = patch.object(ai,"client",return_value=fake)
        p.start()
        self.addCleanup(p.stop)

    @staticmethod
    def reply(names):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"answers":names})))])

    @staticmethod
    def error(code, delay="0"):
        req = httpx.Request("POST","https://example.test")
        return APIStatusError("test",response=httpx.Response(code,request=req,headers={"Retry-After":delay}),body={})

    def test_413_shrinks_payload_and_filters(self):
        q = "Name an animal that starts with S"
        db.save_score(q,"Snake",0)
        self.create.side_effect=[self.error(413),self.reply(["Snake","Dog","Solenodon","solenodon","S (test)"])]
        answers=ai.generate_answers(q,["x"*25+str(i) for i in range(150)], [{"question":"context","examples":[]}]*4)
        self.assertEqual(["Solenodon"],[r["answer"] for r in answers])
        bodies=[call.kwargs["messages"][1]["content"] for call in self.create.call_args_list]
        self.assertLess(len(bodies[1]),len(bodies[0]))
        self.assertLessEqual(len(bodies[0]),4000)
        self.assertLessEqual(len(bodies[1]),1150)

    def test_429_cooldown(self):
        self.create.side_effect=self.error(429,"50")
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError,"rate limit"):
                ai.generate_answers("Name a fruit",context=[])
        self.assertEqual(1,self.create.call_count)

    def test_concurrent_requests_and_expansion(self):
        def respond(**kwargs):
            time.sleep(.05)
            return self.reply(["Tapir"] if self.create.call_count==1 else ["Takin"])
        self.create.side_effect=respond
        q="Name an animal"
        with ThreadPoolExecutor(max_workers=3) as pool:
            results=list(pool.map(lambda _: ai.generate_answers(q,context=[]), range(3)))
        self.assertEqual(1,self.create.call_count)
        self.assertEqual([["Tapir"]]*3, [[r["answer"] for r in result] for result in results])
        self.assertCountEqual(["new","cached","cached"],[result[0]["ai_origin"] for result in results])
        ai.generate_answers(q,["Tapir"],[])
        db.save_score(q,"Okapi",85)
        rows = solver.search(q)[0]
        self.assertEqual("Okapi", rows[0]["answer"])
        self.assertEqual({"Alpaca","Pig","Tapir","Takin"},{r["answer"] for r in rows[1:]})
