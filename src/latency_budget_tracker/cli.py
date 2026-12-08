"""Command line: report on recorded turns, or run a synthetic demo."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .demo import simulate_turns
from .stats import summarize
from .tracker import load_turns_jsonl


def render_summary(summary: dict) -> str:
    """Render a summarize() result as an aligned text table."""
    lines = [f"turns: {summary['turns']}"]
    header = (
        f"{'stage':<18}{'count':>6}{'mean':>10}{'p50':>10}"
        f"{'p95':>10}{'max':>10}{'budget':>10}{'overrun':>9}"
    )
    lines.append(header)

    def row(label: str, r: dict) -> str:
        budget = f"{r['budget_ms']:.0f}" if "budget_ms" in r else "-"
        overrun = f"{100 * r['overrun_rate']:.0f}%" if "overrun_rate" in r else "-"
        return (
            f"{label:<18}{r['count']:>6}{r['mean_ms']:>10.1f}{r['p50_ms']:>10.1f}"
            f"{r['p95_ms']:>10.1f}{r['max_ms']:>10.1f}{budget:>10}{overrun:>9}"
        )

    for stage, report in summary["stages"].items():
        lines.append(row(stage, report))
    if "total" in summary:
        lines.append(row("TOTAL", summary["total"]))
    if "worst_turn" in summary:
        worst = summary["worst_turn"]
        lines.append(f"worst turn: {worst['turn_id']} ({worst['total_ms']:.1f} ms)")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="latency-budget-tracker",
        description="Check agent pipeline stages against latency budgets.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="simulate synthetic turns and print a budget report")
    demo.add_argument("--turns", type=int, default=200, help="number of turns to simulate")
    demo.add_argument("--seed", type=int, default=7, help="random seed")
    demo.add_argument("--json", action="store_true", help="print the summary as JSON")

    report = sub.add_parser("report", help="summarize a JSONL file of recorded turns")
    report.add_argument("path", help="JSONL file, one turn per line (see dump_turns_jsonl)")
    report.add_argument("--budgets", help="JSON file mapping stage names to budgets in ms")
    report.add_argument("--total-budget-ms", type=float, default=None)
    report.add_argument("--json", action="store_true", help="print the summary as JSON")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        try:
            tracker = simulate_turns(num_turns=args.turns, seed=args.seed)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        summary = summarize(tracker.turns, tracker.budgets, tracker.total_budget_ms)
    else:
        try:
            turns = load_turns_jsonl(args.path)
        except (OSError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if not turns:
            print("no turns in file", file=sys.stderr)
            return 1
        budgets = {}
        if args.budgets:
            try:
                with open(args.budgets, encoding="utf-8") as fh:
                    budgets = json.load(fh)
            except (OSError, json.JSONDecodeError) as exc:
                print(str(exc), file=sys.stderr)
                return 2
        summary = summarize(turns, budgets, args.total_budget_ms)

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(render_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
