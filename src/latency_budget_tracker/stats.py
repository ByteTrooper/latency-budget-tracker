"""Aggregate latency stats across turns."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

from .tracker import Turn


def percentile(values: Sequence[float], p: float) -> float:
    """p-th percentile of values, linear interpolation. p is in [0, 100]."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    if not 0 <= p <= 100:
        raise ValueError("p must be in [0, 100]")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def stage_values(turns: Sequence[Turn], stage: str) -> List[float]:
    """Total ms spent in one stage per turn, for turns that have that stage."""
    return [t.stage_ms(stage) for t in turns if stage in t.stages()]


def describe(values: Sequence[float]) -> dict:
    if not values:
        raise ValueError("describe of an empty sequence")
    return {
        "count": len(values),
        "mean_ms": sum(values) / len(values),
        "p50_ms": percentile(values, 50),
        "p95_ms": percentile(values, 95),
        "max_ms": max(values),
    }


def summarize(
    turns: Sequence[Turn],
    budgets: Dict[str, float],
    total_budget_ms: Optional[float] = None,
) -> dict:
    """Per-stage and whole-turn stats with overrun rates against budgets."""
    stages = sorted({stage for turn in turns for stage in turn.stages()})
    stage_reports: Dict[str, dict] = {}
    for stage in stages:
        values = stage_values(turns, stage)
        report = describe(values)
        budget = budgets.get(stage)
        if budget is not None:
            report["budget_ms"] = budget
            report["overrun_rate"] = sum(1 for v in values if v > budget) / len(values)
        stage_reports[stage] = report

    summary: dict = {"turns": len(turns), "stages": stage_reports}
    totals = [t.total_ms for t in turns]
    if totals:
        summary["total"] = describe(totals)
        if total_budget_ms is not None:
            summary["total"]["budget_ms"] = total_budget_ms
            summary["total"]["overrun_rate"] = sum(1 for v in totals if v > total_budget_ms) / len(totals)
        worst = max(turns, key=lambda t: t.total_ms)
        summary["worst_turn"] = {"turn_id": worst.turn_id, "total_ms": worst.total_ms}
    return summary
