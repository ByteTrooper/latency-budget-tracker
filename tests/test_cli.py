import contextlib
import io
import json
import os
import tempfile
import unittest

from latency_budget_tracker.cli import main, render_summary
from latency_budget_tracker.tracker import dump_turns_jsonl
from latency_budget_tracker.tracker import Span, Turn


def run_cli(argv):
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class DemoTests(unittest.TestCase):
    def test_demo_runs_and_lists_stages(self):
        code, out, _ = run_cli(["demo", "--turns", "30", "--seed", "1"])
        self.assertEqual(code, 0)
        self.assertIn("turns: 30", out)
        for stage in ("asr", "llm_first_token", "tts_first_byte", "TOTAL"):
            self.assertIn(stage, out)
        self.assertIn("worst turn:", out)

    def test_demo_json_is_parseable(self):
        code, out, _ = run_cli(["demo", "--turns", "10", "--seed", "2", "--json"])
        self.assertEqual(code, 0)
        summary = json.loads(out)
        self.assertEqual(summary["turns"], 10)
        self.assertIn("asr", summary["stages"])

    def test_demo_is_deterministic(self):
        _, out1, _ = run_cli(["demo", "--turns", "10", "--seed", "3"])
        _, out2, _ = run_cli(["demo", "--turns", "10", "--seed", "3"])
        self.assertEqual(out1, out2)

    def test_demo_rejects_zero_turns(self):
        code, _, err = run_cli(["demo", "--turns", "0"])
        self.assertEqual(code, 2)
        self.assertIn("num_turns", err)


class ReportTests(unittest.TestCase):
    def write_turns(self, tmp, turns):
        path = os.path.join(tmp, "turns.jsonl")
        dump_turns_jsonl(turns, path)
        return path

    def test_report_with_budgets(self):
        with tempfile.TemporaryDirectory() as tmp:
            turns = [
                Turn("a", [Span("asr", 100.0, 0.0), Span("llm", 200.0, 0.0)]),
                Turn("b", [Span("asr", 500.0, 0.0), Span("llm", 100.0, 0.0)]),
            ]
            path = self.write_turns(tmp, turns)
            budgets_path = os.path.join(tmp, "budgets.json")
            with open(budgets_path, "w") as fh:
                json.dump({"asr": 300, "llm": 300}, fh)
            code, out, _ = run_cli(
                ["report", path, "--budgets", budgets_path, "--total-budget-ms", "500"]
            )
        self.assertEqual(code, 0)
        self.assertIn("turns: 2", out)
        self.assertIn("worst turn: b", out)

    def test_report_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_turns(tmp, [Turn("a", [Span("asr", 100.0, 0.0)])])
            code, out, _ = run_cli(["report", path, "--json"])
        self.assertEqual(code, 0)
        summary = json.loads(out)
        self.assertEqual(summary["turns"], 1)
        self.assertNotIn("overrun_rate", summary["stages"]["asr"])

    def test_report_empty_file_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "empty.jsonl")
            open(path, "w").close()
            code, _, err = run_cli(["report", path])
        self.assertEqual(code, 1)
        self.assertIn("no turns", err)

    def test_report_missing_file_fails(self):
        code, _, err = run_cli(["report", "/nonexistent/turns.jsonl"])
        self.assertEqual(code, 2)
        self.assertTrue(err)


class RenderTests(unittest.TestCase):
    def test_rows_align(self):
        summary = {
            "turns": 2,
            "stages": {
                "asr": {
                    "count": 2, "mean_ms": 100.0, "p50_ms": 100.0,
                    "p95_ms": 100.0, "max_ms": 100.0,
                    "budget_ms": 300, "overrun_rate": 0.5,
                },
                "misc": {"count": 1, "mean_ms": 5.0, "p50_ms": 5.0, "p95_ms": 5.0, "max_ms": 5.0},
            },
            "total": {
                "count": 2, "mean_ms": 105.0, "p50_ms": 105.0,
                "p95_ms": 105.0, "max_ms": 105.0,
            },
            "worst_turn": {"turn_id": "x", "total_ms": 105.0},
        }
        text = render_summary(summary)
        lines = text.splitlines()
        self.assertEqual(lines[0], "turns: 2")
        # every table row has the same width as the header
        widths = {len(line) for line in lines[1:-1]}
        self.assertEqual(len(widths), 1)
        self.assertIn("50%", lines[2])  # asr overrun rate
        self.assertIn("worst turn: x", lines[-1])


if __name__ == "__main__":
    unittest.main()
