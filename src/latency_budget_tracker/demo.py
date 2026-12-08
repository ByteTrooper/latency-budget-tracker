"""Synthetic voice-agent turns, for trying the tracker without real traffic.

The numbers are made up (Gaussian with injected spikes), not measurements of
any real ASR/LLM/TTS stack.
"""

from __future__ import annotations

import random

from .tracker import BudgetTracker

# stage -> (mean ms, stddev ms, budget ms)
_PROFILE = {
    "asr": (180.0, 60.0, 300.0),
    "llm_first_token": (420.0, 150.0, 600.0),
    "tool_call": (150.0, 200.0, 400.0),
    "tts_first_byte": (220.0, 80.0, 350.0),
}

TOTAL_BUDGET_MS = 1200.0


def simulate_turns(num_turns: int = 200, seed: int = 7) -> BudgetTracker:
    """Fill a tracker with synthetic turns and return it."""
    if num_turns <= 0:
        raise ValueError("num_turns must be positive")
    rng = random.Random(seed)
    tracker = BudgetTracker(
        budgets={stage: spec[2] for stage, spec in _PROFILE.items()},
        total_budget_ms=TOTAL_BUDGET_MS,
    )
    for i in range(num_turns):
        with tracker.turn(turn_id=f"sim-{i:04d}"):
            for stage, (mean, stddev, _budget) in _PROFILE.items():
                # tool calls only happen on some turns
                if stage == "tool_call" and rng.random() < 0.6:
                    continue
                duration = max(1.0, rng.gauss(mean, stddev))
                if rng.random() < 0.03:
                    duration *= rng.uniform(2.5, 5.0)  # synthetic spike
                tracker.record(stage, duration)
    return tracker
