"""CPU regression checks for ranking traces and deterministic SFT targets."""

import unittest
from types import SimpleNamespace

from reflective_mas_rec.llm.parsers import parse_rank_output
from reflective_mas_rec.pipeline.build_sft_data import trace_to_sft_example
from reflective_mas_rec.pipeline.run_prompt_rollout import RolloutRunner
from reflective_mas_rec.pipeline.sample_context import SampleContext
from source_conditioned.build_preserve_correct_sft import _memory, build_target_ranking


class TraceMemoryTests(unittest.TestCase):
    def test_repeated_user_windows_keep_their_own_rank_memory(self):
        runner = RolloutRunner.__new__(RolloutRunner)
        runner.is_single_llm = False
        runner.use_memory = True
        runner.use_item_memory = False
        runner.use_evidence = False
        runner.user_memory = {"u": {"window": "previous"}}
        runner.user_reflection = {}
        memories = [{"window": "early"}, {"window": "later"}]
        runner.memory_agent = SimpleNamespace(
            build_batch=lambda requests: memories, last_raw={}
        )
        runner.dataset = SimpleNamespace(get_user=lambda uid: None)
        runner.rank_agent = SimpleNamespace(
            rank_batch=lambda requests: [
                {"ranking": ["A", "B"], "parse_success": True} for _ in requests
            ]
        )
        runner._attach_collab_memory = lambda ctx: None
        runner.exploration_profile = lambda cards: {}
        contexts = [
            SampleContext(
                sample_id=f"s{i}",
                user_id="u",
                split="train",
                history_items=[],
                candidate_note_ids=["a", "b"],
                positive_note_id="a",
                candidate_ids=["A", "B"],
                positive_candidate_id="A",
                history_cards=[],
                candidates=[
                    {"candidate_id": "A", "note_id": "a"},
                    {"candidate_id": "B", "note_id": "b"},
                ],
                cid_to_note={"A": "a", "B": "b"},
            )
            for i in range(2)
        ]
        traces = runner._process_batch(contexts)
        self.assertEqual(traces[0]["rank_user_memory"], {"window": "early"})
        self.assertEqual(traces[1]["rank_user_memory"], {"window": "later"})
        for trace in traces:
            self.assertEqual(trace["user_memory_before"], {"window": "previous"})
        memories[0]["window"] = "mutated"
        self.assertEqual(traces[0]["rank_user_memory"], {"window": "early"})

    def test_sft_preserves_explicit_empty_rank_memory(self):
        trace = {
            "sample_id": "empty-memory",
            "candidate_id_map": {"A": "a", "B": "b"},
            "rank_input_candidates": [
                {"candidate_id": "A", "item_compact_info": {}},
                {"candidate_id": "B", "item_compact_info": {}},
            ],
            "positive_candidate_id": "A",
            "rank_output": {"ranking": ["B", "A"]},
            "rank_user_memory": {},
            "user_memory_after": {"future_marker": "must_not_appear"},
        }
        example = trace_to_sft_example(trace)
        self.assertNotIn("must_not_appear", example["input"])


class RankingTests(unittest.TestCase):
    def test_preserve_and_correct_targets(self):
        candidates = [
            {"candidate_id": "B", "sasrec_rank": 2},
            {"candidate_id": "A", "sasrec_rank": 1},
            {"candidate_id": "C", "sasrec_rank": 3},
        ]
        self.assertEqual(
            build_target_ranking(candidates, "A"), (["A", "B", "C"], "preserve")
        )
        self.assertEqual(
            build_target_ranking(candidates, "C"), (["C", "A", "B"], "correct")
        )

    def test_legacy_non_reflective_memory_uses_sample_memory(self):
        trace = {
            "user_memory_before": {"window": "later"},
            "user_memory_after": {"window": "current"},
        }
        self.assertEqual(_memory(trace, "rank_user_memory"), {"window": "current"})
        trace["rank_user_memory"] = {}
        self.assertEqual(_memory(trace, "rank_user_memory"), {})

    def test_invalid_ranking_uses_source_fallback(self):
        parsed = parse_rank_output(
            "invalid JSON", ["A", "B"], fallback_ranking=["B", "A"]
        )
        self.assertFalse(parsed["parse_success"])
        self.assertEqual(parsed["ranking"], ["B", "A"])


if __name__ == "__main__":
    unittest.main()
