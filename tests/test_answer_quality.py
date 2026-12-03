import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import ai_engine as ai
from answer_strategy import SYSTEM_PROMPT, classify, model_name
from candidate_ranking import merge_answers, needs_ai
import database as db
from question_rules import answer_allowed
from solver import search
from test_solver import IsolatedDatabase

CASES = json.loads(Path(__file__).with_name("quality_cases.json").read_text(encoding="utf8"))


def candidate(name, **values):
    return dict(dict(answer=name,source="AI",verified=0,score=None),**values)


class QualityTests(IsolatedDatabase,unittest.TestCase):
    def test_all_domains_and_restrictions(self):
        for case in CASES:
            q=case["question"]
            with self.subTest(q=q):
                domain,letters,_=classify(q)
                self.assertEqual(case["domain"],domain)
                self.assertEqual("starts with" in q,letters)
                for name in case["overlooked"]:
                    self.assertTrue(answer_allowed(q,name))
                if letters or "gas at room" in q:
                    self.assertFalse(answer_allowed(q,case["invalid"]))

    def test_contextual_rarity_and_stable_expansion(self):
        cases = [CASES[n] for n in (0,1,2,3,5,6,7,11)]
        for case in cases:
            q=case["question"]
            with self.subTest(q=q):
                first=merge_answers(q, [candidate(case["obvious"]),candidate(case["overlooked"][0])])
                self.assertEqual(case["overlooked"][0],first[0]["answer"])
                more=[candidate(case["obvious"].upper()),candidate(case["overlooked"][1]),candidate("Another possibility")]
                expanded=merge_answers(q,first,more)
                self.assertEqual(first[0]["answer"],expanded[0]["answer"])
                self.assertEqual(4,len(expanded))
                self.assertIsNone(expanded[0]["score"])
        other=merge_answers("Name something a magician might pull a rabbit from",[candidate("Hat")])
        self.assertNotIn("immediate",other[0]["rank_reason"])
        heldout=merge_answers("Name something in a sewing kit",[candidate("Needle"),candidate("Darning Needle")])
        self.assertEqual("Darning Needle",heldout[0]["answer"])

    def test_all_replayed_pools_learn_from_feedback(self):
        for case in CASES:
            q=case["question"]
            with self.subTest(q=q):
                names=[case["obvious"],case["invalid"],*case["overlooked"]]
                db.cache_predictions(q,model_name(),names)
                # Scripted observations exclusively in the disposable database.
                db.save_score(q,case["invalid"],0)
                db.save_score(q,case["obvious"],30)
                db.save_score(q,case["overlooked"][0],85)
                rows=search(q)[0]
                self.assertEqual(case["overlooked"][0],rows[0]["answer"])
                self.assertEqual("Roblox",rows[0]["source"])
                self.assertNotIn(case["invalid"],[r["answer"] for r in rows])
                self.assertFalse(needs_ai(rows))
                self.assertIn(case["obvious"],[r["answer"] for r in rows[1:]])

    def test_versioned_cache_preserves_legacy_and_separates_model(self):
        q = "Name something you wear on your head."
        with db.connect() as c:
            c.execute("INSERT INTO predictions VALUES (?,?,?,?,?)",(db.key(q),"hat","Hat",model_name(),0))
        db.cache_predictions(q,model_name(),["Beanie"],version="obsolete-strategy")
        db.cache_predictions(q,"another-model",["Helmet"])
        db.cache_predictions(q,model_name(),["Fascinator"])
        rows=search(q)[0]
        self.assertEqual(["Fascinator"],[r["answer"] for r in rows])
        self.assertEqual("cached",rows[0]["ai_origin"])
        self.assertEqual("Fascinator",db.get_predictions(q.replace("your","■ your"))[0]["answer"])
        with db.connect() as c:
            self.assertEqual(1,c.execute("SELECT count(*) FROM predictions").fetchone()[0])

    def test_provider_receives_real_strategy_bounded_context_and_outcomes(self):
        q=CASES[1]["question"]
        for name,points in [("Cake",10),("Pinata",30),("Confetti",0),("Party Blower",85)]:
            db.save_score(q,name,points)
        reply=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({"answers":["Cake","Confetti","Gift Tags","Balloon Pump","1. Napkin"]})))])
        with patch.object(ai,"client") as client:
            call=client.return_value.chat.completions.create
            call.return_value=reply
            rows=ai.generate_answers(q,["Party Blower"],[{"question":"Related","examples":[]}],
                                     [candidate("Party Blower")],True)
            fields=call.call_args.kwargs
            body=json.loads(fields["messages"][1]["content"])
            self.assertEqual("system",fields["messages"][0]["role"])
            self.assertEqual(SYSTEM_PROMPT,fields["messages"][0]["content"])
            self.assertEqual("explore other subcategories",body["mode"])
            self.assertEqual({"Cake","Pinata","Confetti","Party Blower"},set(body["exclude"]))
            self.assertEqual(len(body["previous_results"]),4)
            self.assertEqual("Related",body["database_context"][0]["question"])
            self.assertLessEqual(len(json.dumps(fields)),6600)
            self.assertEqual({"Gift Tags","Balloon Pump"},{r["answer"] for r in rows})
            self.assertTrue(all(r["ai_origin"]=="new" for r in rows))

    def test_name_witness_and_source_precedence(self):
        q="Name a farm animal"
        db.cache_predictions(q,model_name(),["Alpaca"])
        candidate_row=db.get_predictions(q)[0]
        self.assertEqual(("Archive",85),(candidate_row["source"],candidate_row["score"]))
        db.save_score(q,"Alpaca",10)
        row=next(r for r in search(q)[0] if r["answer"]=="Alpaca")
        self.assertEqual(("Roblox",10),(row["source"],row["score"]))

    def test_cross_domain_archive_hits_do_not_promote_unrelated_items(self):
        q = "Name something that fits in your pocket."
        candidates = [candidate("Pocketknife"),candidate("Guitar Pick"),
                      candidate("Grand Piano",also_listed=("Name something with wheels that isn't a vehicle",))]
        ordered = merge_answers(q,candidates)
        self.assertEqual("Guitar Pick",ordered[0]["answer"])
        self.assertIn("uncertain",ordered[0]["rank_reason"])
        again = merge_answers(q,ordered,[candidate("Key Fob")])
        self.assertEqual("Guitar Pick",again[0]["answer"])

    def test_dessert_and_desert_keep_scope(self):
        with db.connect() as c:
            c.execute("INSERT INTO catalog VALUES (?,?)",("Name a desert","name a desert"))
            c.execute("INSERT INTO answers(question,answer,score,verified) VALUES ('Name a desert','Atacama',85,0)")
        self.assertEqual([],search("Name a dessert")[0])

    def test_feedback_during_provider_request_wins(self):
        q = "Name something you wear on your head."
        def in_flight(**kwargs):
            db.save_score(q,"Fez",0)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=json.dumps({"answers":["Fez","Balaclava"]})))])
        with patch.object(ai,"client") as client:
            client.return_value.chat.completions.create.side_effect = in_flight
            rows = ai.generate_answers(q, context=[])
        self.assertEqual(["Balaclava"],[r["answer"] for r in rows])
