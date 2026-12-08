import os
import tempfile
import unittest

from latency_budget_tracker.tracker import (
    BudgetTracker,
    Span,
    Turn,
    dump_turns_jsonl,
    load_turns_jsonl,
)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


def make_tracker(**kwargs):
    clock = FakeClock()
    tracker = BudgetTracker(
        budgets={"asr": 300, "llm": 500},
        total_budget_ms=700,
        clock=clock,
        wall_clock=lambda: 0.0,
        **kwargs,
    )
    return tracker, clock


class TimingTests(unittest.TestCase):
    def test_turn_and_stage_timing(self):
        tracker, clock = make_tracker()
        with tracker.turn("t1"):
            with tracker.stage("asr"):
                clock.advance(0.2)
            with tracker.stage("llm"):
                clock.advance(0.45)
        [turn] = tracker.turns
        self.assertEqual(turn.turn_id, "t1")
        self.assertAlmostEqual(turn.stage_ms("asr"), 200.0)
        self.assertAlmostEqual(turn.total_ms, 650.0)
        self.assertEqual(turn.stages(), ["asr", "llm"])

    def test_auto_turn_id(self):
        tracker, _ = make_tracker()
        with tracker.turn() as turn:
            pass
        self.assertTrue(turn.turn_id)

    def test_stage_outside_turn_raises(self):
        tracker, _ = make_tracker()
        with self.assertRaises(RuntimeError):
            with tracker.stage("asr"):
                pass

    def test_nested_turn_raises(self):
        tracker, _ = make_tracker()
        with self.assertRaises(RuntimeError):
            with tracker.turn():
                with tracker.turn():
                    pass

    def test_failed_turn_is_still_recorded(self):
        tracker, clock = make_tracker()
        with self.assertRaises(ValueError):
            with tracker.turn("boom"):
                with tracker.stage("asr"):
                    clock.advance(0.1)
                raise ValueError("stage blew up")
        [turn] = tracker.turns
        self.assertEqual(turn.turn_id, "boom")
        self.assertAlmostEqual(turn.stage_ms("asr"), 100.0)


class CheckTests(unittest.TestCase):
    def test_stage_overrun_detected(self):
        tracker, clock = make_tracker()
        with tracker.turn("t2"):
            with tracker.stage("asr"):
                clock.advance(0.35)
        check = tracker.check_turn(tracker.turns[0])
        self.assertFalse(check.ok)
        self.assertEqual(len(check.stage_overruns), 1)
        over = check.stage_overruns[0]
        self.assertEqual(over.stage, "asr")
        self.assertAlmostEqual(over.over_ms, 50.0)
        self.assertIsNone(check.total_over_ms)

    def test_total_overrun_with_stages_in_budget(self):
        tracker, clock = make_tracker()
        with tracker.turn("t3"):
            with tracker.stage("asr"):
                clock.advance(0.3)  # 300 ms, at budget
            with tracker.stage("llm"):
                clock.advance(0.5)  # 500 ms, at budget; total 800 > 700
        check = tracker.check_turn(tracker.turns[0])
        self.assertFalse(check.ok)
        self.assertEqual(check.stage_overruns, [])
        self.assertAlmostEqual(check.total_over_ms, 100.0)

    def test_unknown_stage_never_flagged(self):
        tracker, clock = make_tracker()
        with tracker.turn("t4"):
            with tracker.stage("misc"):
                clock.advance(9.0)
        check = tracker.check_turn(tracker.turns[0])
        # stage itself is fine, but the 9000 ms total blows the total budget
        self.assertEqual(check.stage_overruns, [])
        self.assertFalse(check.ok)

    def test_check_all(self):
        tracker, clock = make_tracker()
        for _ in range(3):
            with tracker.turn():
                with tracker.stage("asr"):
                    clock.advance(0.1)
        self.assertEqual(len(tracker.check_all()), 3)
        self.assertTrue(all(c.ok for c in tracker.check_all()))


class RecordTests(unittest.TestCase):
    def test_record_on_detached_turn(self):
        tracker, _ = make_tracker()
        turn = tracker.new_turn("offline")
        tracker.record("asr", 250.0, turn=turn, source="log")
        tracker.record("llm", 400.0, turn=turn)
        self.assertEqual(tracker.turns, [turn])
        self.assertAlmostEqual(turn.total_ms, 650.0)
        self.assertEqual(turn.spans[0].meta, {"source": "log"})
        self.assertTrue(tracker.check_turn(turn).ok)

    def test_record_uses_active_turn(self):
        tracker, _ = make_tracker()
        with tracker.turn():
            tracker.record("asr", 100.0)
        self.assertAlmostEqual(tracker.turns[0].stage_ms("asr"), 100.0)

    def test_record_without_turn_raises(self):
        tracker, _ = make_tracker()
        with self.assertRaises(RuntimeError):
            tracker.record("asr", 100.0)

    def test_negative_duration_raises(self):
        tracker, _ = make_tracker()
        with self.assertRaises(ValueError):
            tracker.record("asr", -1.0, turn=tracker.new_turn())


class ValidationTests(unittest.TestCase):
    def test_empty_budgets_raise(self):
        with self.assertRaises(ValueError):
            BudgetTracker(budgets={})

    def test_nonpositive_budget_raises(self):
        with self.assertRaises(ValueError):
            BudgetTracker(budgets={"asr": 0})
        with self.assertRaises(ValueError):
            BudgetTracker(budgets={"asr": 100}, total_budget_ms=-5)


class JsonlTests(unittest.TestCase):
    def test_roundtrip(self):
        turns = [
            Turn("a", [Span("asr", 123.4, 1000.0, {"model": "x"})]),
            Turn("b", [Span("asr", 10.0, 1001.0), Span("llm", 20.0, 1002.0)]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "turns.jsonl")
            dump_turns_jsonl(turns, path)
            loaded = load_turns_jsonl(path)
        self.assertEqual([t.to_dict() for t in loaded], [t.to_dict() for t in turns])

    def test_blank_lines_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "turns.jsonl")
            with open(path, "w") as fh:
                fh.write('{"turn_id": "a", "spans": []}\n\n   \n')
            self.assertEqual(len(load_turns_jsonl(path)), 1)

    def test_bad_line_reports_lineno(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "turns.jsonl")
            with open(path, "w") as fh:
                fh.write('{"turn_id": "a", "spans": []}\nnot json\n')
            with self.assertRaises(ValueError) as ctx:
                load_turns_jsonl(path)
        self.assertIn("line 2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
