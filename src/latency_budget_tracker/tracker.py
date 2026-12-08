"""Time stages of an agent turn and check them against millisecond budgets."""

from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional


@dataclass
class Span:
    """One timed stage inside a turn."""

    stage: str
    duration_ms: float
    started_at: float
    meta: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "duration_ms": self.duration_ms,
            "started_at": self.started_at,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Span":
        return cls(
            stage=data["stage"],
            duration_ms=float(data["duration_ms"]),
            started_at=float(data.get("started_at", 0.0)),
            meta=dict(data.get("meta", {})),
        )


@dataclass
class Turn:
    """All spans recorded for one conversation turn."""

    turn_id: str
    spans: List[Span] = field(default_factory=list)

    @property
    def total_ms(self) -> float:
        return sum(s.duration_ms for s in self.spans)

    def stage_ms(self, stage: str) -> float:
        return sum(s.duration_ms for s in self.spans if s.stage == stage)

    def stages(self) -> List[str]:
        seen: List[str] = []
        for span in self.spans:
            if span.stage not in seen:
                seen.append(span.stage)
        return seen

    def to_dict(self) -> dict:
        return {"turn_id": self.turn_id, "spans": [s.to_dict() for s in self.spans]}

    @classmethod
    def from_dict(cls, data: dict) -> "Turn":
        return cls(
            turn_id=data["turn_id"],
            spans=[Span.from_dict(s) for s in data["spans"]],
        )


@dataclass
class StageOverrun:
    """One stage that went over its budget."""

    stage: str
    budget_ms: float
    actual_ms: float

    @property
    def over_ms(self) -> float:
        return self.actual_ms - self.budget_ms


@dataclass
class TurnCheck:
    """Budget verdict for one turn."""

    turn_id: str
    stage_overruns: List[StageOverrun]
    total_budget_ms: Optional[float]
    total_ms: float

    @property
    def ok(self) -> bool:
        total_ok = self.total_budget_ms is None or self.total_ms <= self.total_budget_ms
        return not self.stage_overruns and total_ok

    @property
    def total_over_ms(self) -> Optional[float]:
        if self.total_budget_ms is None or self.total_ms <= self.total_budget_ms:
            return None
        return self.total_ms - self.total_budget_ms


class BudgetTracker:
    """Times stages in agent turns and checks them against budgets.

    clock: monotonic clock in seconds (injectable for tests).
    wall_clock: epoch-seconds clock used only for span timestamps.
    """

    def __init__(
        self,
        budgets: Dict[str, float],
        total_budget_ms: Optional[float] = None,
        clock: Callable[[], float] = time.perf_counter,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        if not budgets:
            raise ValueError("at least one stage budget is required")
        for stage, budget in budgets.items():
            if budget <= 0:
                raise ValueError(f"budget for {stage!r} must be positive")
        if total_budget_ms is not None and total_budget_ms <= 0:
            raise ValueError("total budget must be positive")
        self.budgets = dict(budgets)
        self.total_budget_ms = total_budget_ms
        self._clock = clock
        self._wall = wall_clock
        self.turns: List[Turn] = []
        self._active: Optional[Turn] = None

    @contextmanager
    def turn(self, turn_id: Optional[str] = None) -> Iterator[Turn]:
        """Open a turn. Stages timed inside it land on this turn."""
        if self._active is not None:
            raise RuntimeError("a turn is already active")
        turn = Turn(turn_id=turn_id or uuid.uuid4().hex[:12])
        self._active = turn
        try:
            yield turn
        finally:
            self.turns.append(turn)
            self._active = None

    @contextmanager
    def stage(self, name: str, **meta: str) -> Iterator[None]:
        """Time one stage of the active turn."""
        if self._active is None:
            raise RuntimeError("stage() must be used inside turn()")
        start = self._clock()
        started_at = self._wall()
        try:
            yield
        finally:
            duration_ms = (self._clock() - start) * 1000.0
            self._active.spans.append(
                Span(stage=name, duration_ms=duration_ms, started_at=started_at, meta=meta)
            )

    def record(self, stage: str, duration_ms: float, turn: Optional[Turn] = None, **meta: str) -> Span:
        """Record an already-measured duration (from logs) instead of timing live."""
        if duration_ms < 0:
            raise ValueError("duration must be >= 0")
        target = turn if turn is not None else self._active
        if target is None:
            raise RuntimeError("record() needs an active turn or an explicit turn")
        span = Span(stage=stage, duration_ms=float(duration_ms), started_at=self._wall(), meta=meta)
        target.spans.append(span)
        return span

    def new_turn(self, turn_id: Optional[str] = None) -> Turn:
        """Create a detached turn for record()-style offline use."""
        turn = Turn(turn_id=turn_id or uuid.uuid4().hex[:12])
        self.turns.append(turn)
        return turn

    def check_turn(self, turn: Turn) -> TurnCheck:
        """Check one turn against the stage budgets and the total budget."""
        overruns = []
        for stage in turn.stages():
            if stage not in self.budgets:
                continue
            actual = turn.stage_ms(stage)
            budget = self.budgets[stage]
            if actual > budget:
                overruns.append(StageOverrun(stage=stage, budget_ms=budget, actual_ms=actual))
        return TurnCheck(
            turn_id=turn.turn_id,
            stage_overruns=overruns,
            total_budget_ms=self.total_budget_ms,
            total_ms=turn.total_ms,
        )

    def check_all(self) -> List[TurnCheck]:
        return [self.check_turn(t) for t in self.turns]


def dump_turns_jsonl(turns: List[Turn], path: str) -> None:
    """Write turns as JSON Lines, one turn per line."""
    with open(path, "w", encoding="utf-8") as fh:
        for turn in turns:
            fh.write(json.dumps(turn.to_dict()) + "\n")


def load_turns_jsonl(path: str) -> List[Turn]:
    """Read turns written by dump_turns_jsonl."""
    turns = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                turns.append(Turn.from_dict(json.loads(line)))
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"bad turn record on line {lineno}: {exc}") from exc
    return turns
