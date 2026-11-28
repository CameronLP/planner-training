"""Checks that need no GPU and no model: `python -m unittest discover tests`."""
import json
import os
import unittest

from kit import common, stages
from kit.train import batches


class Data(unittest.TestCase):
    def test_the_prompts_and_grammars_are_rebuilt_exactly(self):
        self.assertGreater(common.Parts().check(), 20)

    def test_every_row_names_tools_the_parts_know_and_no_split_shares_a_request(self):
        parts = common.Parts()
        seen = {}
        for split in ("train", "dev", "test", "regression"):
            rows = common.read_jsonl(os.path.join(common.DATA, f"{split}.jsonl"))
            for row in rows:
                # Every expected reply must score as right against itself: a row the scorer cannot read can never be passed.
                self.assertTrue(common.score_row(row["completion"], row["completion"])[0], row["completion"])
                for tool in row["tools"]:
                    self.assertIn(tool, parts.p["toolBlocks"])
                self.assertNotEqual(common.kind(row["completion"])[0], "invalid", row["completion"])
            seen[split] = {r["query"].lower().strip() for r in rows}
        self.assertFalse(seen["train"] & seen["dev"])
        self.assertFalse(seen["train"] & seen["test"])
        self.assertFalse(seen["dev"] & seen["test"])

    def test_the_held_out_tools_are_in_no_training_row(self):
        manifest = json.load(open(os.path.join(common.DATA, "manifest.json")))
        held = set(manifest["heldOutTools"])
        for split in ("train", "dev"):
            for row in common.read_jsonl(os.path.join(common.DATA, f"{split}.jsonl")):
                self.assertFalse(held & set(row["tools"]))
        test = common.read_jsonl(os.path.join(common.DATA, "test.jsonl"))
        self.assertGreaterEqual(sum(1 for r in test if r["family"] == "unseen-tool"), 60)


class Scoring(unittest.TestCase):
    T = '{"steps":[{"tool":"timer","params":{"length":"20 minutes","label":""}}]}'

    def test_the_same_plan_is_exact_however_it_is_spaced(self):
        self.assertTrue(common.score_row(self.T, '{"steps": [{"tool": "timer", "params": {"length": "20 minutes", "label": ""}}]}')[0])
        self.assertTrue(common.score_row(self.T, "```json\n" + self.T + "\n```")[0])

    def test_a_dropped_article_is_the_same_value_and_a_different_word_is_not(self):
        a = '{"steps":[{"tool":"web_search","params":{"query":"the capital of peru"}}]}'
        self.assertTrue(common.score_row(a, '{"steps":[{"tool":"web_search","params":{"query":"capital of Peru"}}]}')[0])
        self.assertFalse(common.score_row(a, '{"steps":[{"tool":"web_search","params":{"query":"capital of chile"}}]}')[0])
        self.assertTrue(common.same_value("555 0142", "5550142"))
        self.assertFalse(common.same_value("20 minutes", "25 minutes"))
        self.assertFalse(common.same_value("20 minutes", "20 hours"))

    def test_the_kinds_are_told_apart(self):
        self.assertEqual(common.score_row(self.T, '{"refuse":"no"}')[2], "expected steps, got refuse")
        self.assertEqual(common.score_row(self.T, "sure, a timer")[1], False)
        self.assertTrue(common.score_row('{"clarify":"How long?"}', '{"clarify":"For how many minutes?"}')[0])
        self.assertTrue(common.score_row('{"look":["calendar","playing"]}', '{"look":["playing","calendar"]}')[0])
        self.assertFalse(common.score_row('{"look":["calendar"]}', '{"look":["playing"]}')[0])
        self.assertFalse(common.score_row(self.T, '{"steps":[{"tool":"stopwatch","params":{"action":"start"}}]}')[0])
        self.assertTrue(common.score_row('{"steps":[{"tool":"torch","params":{"on":true}}]}', '{"steps":[{"tool":"torch","params":{"on":"true"}}]}')[0])

    def test_a_report_counts_by_family(self):
        rows = [{"family": "a", "query": "q1", "completion": self.T}, {"family": "b", "query": "q2", "completion": '{"refuse":"x"}'}]
        report = common.score(rows, [self.T, self.T])
        self.assertEqual((report["exact"], report["total"]), (1, 2))
        self.assertEqual(report["by_family"]["b"], {"total": 1, "exact": 0, "kind": 0})
        self.assertEqual(len(report["misses"]), 1)


class Training(unittest.TestCase):
    def test_batches_hold_every_row_once_within_the_token_budget(self):
        import random
        rows = [{"input_ids": [0] * n} for n in (100, 900, 120, 880, 110, 400, 3000)]
        made = batches(rows, 2000, random.Random(1))
        self.assertEqual(sorted(i for b in made for i in b), list(range(len(rows))))
        for b in made:
            self.assertTrue(len(b) == 1 or max(len(rows[i]["input_ids"]) for i in b) * len(b) <= 2000)


class Rewording(unittest.TestCase):
    ROW = {"query": "set a timer for 20 minutes", "completion": '{"steps":[{"tool":"timer","params":{"length":"20 minutes","label":""}}]}'}

    def test_a_rewording_must_keep_what_the_plan_copies(self):
        self.assertEqual(stages.kept_values(self.ROW), ["20 minutes"])
        self.assertEqual(stages.acceptable(self.ROW, "count down 20 minutes for me", set()), "count down 20 minutes for me")
        self.assertIsNone(stages.acceptable(self.ROW, "count down twenty minutes", set()))
        self.assertIsNone(stages.acceptable(self.ROW, "timer, 20 minutes, and another for 5", set()))
        self.assertIsNone(stages.acceptable(self.ROW, "count down 20 minutes for me", {"count down 20 minutes for me"}))


if __name__ == "__main__":
    unittest.main()
