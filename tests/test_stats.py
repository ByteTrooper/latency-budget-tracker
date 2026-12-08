import unittest

from latency_budget_tracker.stats import describe, percentile, stage_values, summarize
from latency_budget_tracker.tracker import Span, Turn


def make_turn(turn_id, **stage_ms):
    return Turn(turn_id, [Span(stage, ms, 0.0) for stage, ms in stage_ms.items()])


class PercentileTests(unittest.TestCase):
    def test_interpolation(self):
        self.assertAlmostEqual(percentile([10, 20, 30, 40], 50), 25.0)
        self.assertAlmostEqual(percentile([10, 20, 30, 40], 0), 10.0)
        self.assertAlmostEqual(percentile([10, 20, 30, 40], 100), 40.0)
        self.assertAlmostEqual(percentile([10, 20, 30, 40], 95), 38.5)

    def test_unsorted_input(self):
        self.assertAlmostEqual(percentile([40, 10, 30, 20], 50), 25.0)

    def test_single_value(self):
        self.assertAlmostEqual(percentile([7.0], 95), 7.0)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            percentile([], 50)

    def test_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            percentile([1], 101)
        with self.assertRaises(ValueError):
            percentile([1], -1)


class StageValuesTests(unittest.TestCase):
    def test_only_turns_with_the_stage(self):
        turns = [make_turn("a", asr=100.0), make_turn("b", llm=50.0), make_turn("c", asr=200.0)]
        self.assertEqual(stage_values(turns, "asr"), [100.0, 200.0])

    def test_repeated_stage_sums(self):
        turn = Turn("a", [Span("tool", 10.0, 0.0), Span("tool", 15.0, 1.0)])
        self.assertEqual(stage_values([turn], "tool"), [25.0])


class SummarizeTests(unittest.TestCase):
    def test_full_summary(self):
        turns = [
            make_turn("a", asr=100.0, llm=200.0),   # total 300, in budget
            make_turn("b", asr=400.0, llm=200.0),   # asr over, total 600 over
            make_turn("c", asr=150.0),              # total 150, in budget
        ]
        summary = summarize(turns, {"asr": 300, "llm": 500}, total_budget_ms=500)

        self.assertEqual(summary["turns"], 3)
        asr = summary["stages"]["asr"]
        self.assertEqual(asr["count"], 3)
        self.assertEqual(asr["budget_ms"], 300)
        self.assertAlmostEqual(asr["overrun_rate"], 1 / 3)
        self.assertAlmostEqual(asr["max_ms"], 400.0)

        llm = summary["stages"]["llm"]
        self.assertEqual(llm["count"], 2)  # turn c has no llm stage
        self.assertAlmostEqual(llm["overrun_rate"], 0.0)

        total = summary["total"]
        self.assertEqual(total["budget_ms"], 500)
        self.assertAlmostEqual(total["overrun_rate"], 1 / 3)
        self.assertEqual(summary["worst_turn"], {"turn_id": "b", "total_ms": 600.0})

    def test_stage_without_budget_has_no_overrun_fields(self):
        summary = summarize([make_turn("a", misc=9999.0)], {"asr": 100})
        self.assertNotIn("budget_ms", summary["stages"]["misc"])
        self.assertNotIn("overrun_rate", summary["stages"]["misc"])

    def test_no_total_budget(self):
        summary = summarize([make_turn("a", asr=100.0)], {"asr": 100})
        self.assertNotIn("budget_ms", summary["total"])
        self.assertNotIn("overrun_rate", summary["total"])

    def test_empty_turns(self):
        summary = summarize([], {"asr": 100})
        self.assertEqual(summary, {"turns": 0, "stages": {}})

    def test_describe_empty_raises(self):
        with self.assertRaises(ValueError):
            describe([])


if __name__ == "__main__":
    unittest.main()
