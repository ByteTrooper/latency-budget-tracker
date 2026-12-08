# latency-budget-tracker

Per-stage latency budgets for voice and LLM (Large Language Model) agent
pipelines. Time each stage of a turn (ASR, LLM first token, tool calls, TTS),
check it against a millisecond budget, and get overrun reports with p50/p95
stats across turns.

Pure Python standard library. No dependencies.

## Why

A voice agent feels slow when any one stage blows its slice of the turn, and
"the LLM was slow" is usually a guess. This gives each stage its own budget so
you can say exactly which stage overran, how often, and by how much.

## Install

```bash
pip install -e .
```

Or just copy `src/latency_budget_tracker/` into your project. It has no
dependencies outside the standard library.

## Quickstart

```python
from latency_budget_tracker import BudgetTracker

tracker = BudgetTracker(
    budgets={
        "asr": 300,              # ms allowed for speech-to-text
        "llm_first_token": 600,  # ms allowed to first LLM token
        "tts_first_byte": 350,   # ms allowed to first audio byte
    },
    total_budget_ms=1200,        # whole turn
)

with tracker.turn("turn-1"):
    with tracker.stage("asr"):
        transcript = run_asr(audio)
    with tracker.stage("llm_first_token"):
        first_token = stream_llm(transcript)
    with tracker.stage("tts_first_byte"):
        first_audio = stream_tts(first_token)

check = tracker.check_turn(tracker.turns[-1])
if not check.ok:
    for over in check.stage_overruns:
        print(f"{over.stage} over by {over.over_ms:.0f} ms")
```

Already have timings from logs instead of live code? Record them directly:

```python
turn = tracker.new_turn("turn-2")
tracker.record("asr", 212.4, turn=turn)
tracker.record("llm_first_token", 480.1, turn=turn)
```

## CLI

Simulate synthetic voice-agent turns and print a budget report:

```bash
python -m latency_budget_tracker demo --turns 200 --seed 7
```

Summarize a JSONL file of recorded turns (one `Turn.to_dict()` per line):

```bash
python -m latency_budget_tracker report turns.jsonl --budgets budgets.json --total-budget-ms 1200
```

`budgets.json` is `{"asr": 300, "llm_first_token": 600, "tts_first_byte": 350}`.
`dump_turns_jsonl(turns, path)` writes the file; `load_turns_jsonl(path)` reads
it back. Add `--json` for machine-readable output.

## What the report shows

- Per stage: count, mean, p50, p95, max, budget, and overrun rate.
- Whole turn: the same for total latency, plus the single worst turn.
- `check_turn()` for one turn: which stages overran and by how much, and
  whether the total budget held. Stages without a configured budget are timed
  but never flagged.

## Limits, honestly

- The demo's latencies are synthetic (Gaussian with injected spikes). They are
  for trying the tool, not a benchmark of any real ASR/LLM/TTS stack.
- Percentiles use linear interpolation and p95 on a handful of turns is noise;
  collect a few hundred turns before trusting the tail numbers.
- One active turn per tracker. For concurrent turns, use one tracker (or
  detached turns via `new_turn`) per worker and merge the JSONL files.
- Timing overhead of the context managers is not benchmarked; it is a few
  microseconds per stage on CPython, negligible against millisecond budgets.

## Tests

```bash
pip install pytest
pytest -q
```

## License

MIT. See [LICENSE](LICENSE).
