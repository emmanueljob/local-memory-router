# Local Memory Router

A small local component that decides when a work assistant should consult memory, what to look up, and when there is enough evidence to stop. It reads Markdown through a disposable SQLite index and returns exact source lines, one clarifying question, an abstention, or a skip. The default policy runs without a model, API keys, or runtime dependencies.

## Replay the demo

From a checkout with Python 3.12+ and SQLite FTS5:

```sh
python3 -m memory_router demo
```

The launch lead checks a current owner, follows up about a historical date, asks for two facts, resolves a project ambiguity, and encounters a missing approval. Each turn shows the lookup plan, examined evidence, exact citation lines, and stop reason.

Build an index and ask your own questions against the synthetic corpus:

```sh
python3 -m memory_router index fixtures/corpus --out .local/work.sqlite
python3 -m memory_router chat --index .local/work.sqlite --as-of 2026-03-20 --trace
```

Try “Who owns Alder’s launch handoff?” followed by “Who had it on 2026-03-12?” Enter `:quit` to leave. Omit `--as-of` to use today's local calendar date. A specific historical date can also appear in the question in `YYYY-MM-DD` form.

## Run the checks

```sh
python3 -m unittest discover -s tests
python3 -m memory_router eval --index .local/work.sqlite \
  --cases fixtures/eval/holdout.jsonl --accept --measure-cold \
  --json .local/results.json
```

The evaluator compares the rules with always-retrieve over 48 labeled turns, five shuffled passes per policy. It verifies fact values, acceptable gold spans, file SHA-256, line text, the expected clarification or abstention, and hard budgets. It prints a summary and writes a per-case report with p50 and p95. See the [measured scorecard](docs/benchmark.md).

## Optional MLX experiment

Run this on Apple silicon with macOS 26 or later and a Metal-capable session. Setup downloads Python packages and approximately 940 MiB of public model data. Inference runs offline from the selected directory. The model receives recent user turns, the already resolved project, and an allowed field list. SQLite still controls evidence, chronology, and citations.

```sh
python3 -m venv .local/mlx
.local/mlx/bin/python -m pip install -r requirements-mlx.txt
HF_HOME=.local/hf-cache .local/mlx/bin/python -m examples.download_mlx_model .local/qwen3
HF_HOME=.local/hf-cache .local/mlx/bin/python -m memory_router eval \
  --index .local/work.sqlite --cases fixtures/eval/holdout.jsonl \
  --policies rules,always,mlx --mlx-model .local/qwen3 --accept \
  --json .local/mlx-results.json
```

The download command pins [Qwen3-1.7B-4bit](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/tree/3b1b1768f8f8cf8351c712464f906e86c2b8269e). The model can be selected in chat with `--policy mlx --mlx-model .local/qwen3`. Its request deadline is one second. The rules take over if the model times out or returns an invalid plan.

## Add a Markdown revision

The corpus root contains a `catalog.json` of project and fact-slot aliases. Each Markdown record supports one claim, with flat, unquoted front matter and one exact `Value:` line. Keep the stable ID unique and use an existing project and slot.

```markdown
---
id: alder-owner-april
project: alder
slot: launch_handoff_owner
status: approved
effective_from: 2026-04-01
supersedes: alder-handoff-owner-v2
review_by: 2026-04-30
---
# Launch handoff owner
Value: Kai Stone
```

Save that as `fixtures/corpus/alder/handoff-owner-april.md` in a scratch copy, rebuild the index, and ask for the owner with `--as-of 2026-04-02`. The citation should point to the new file. Run the original scorecard against a pristine copy of the shipped fixtures.

Effective intervals include the start and exclude the end. `review_by` is inclusive. An approved successor closes its approved predecessor on its effective date. A draft does not close approved evidence. Live conflicting versions cause abstention. Missing, expired, draft-only, conflicting, over-budget, and unavailable sources have distinct outcomes or reason codes.

## Embed it in an assistant

```python
from datetime import date
from pathlib import Path

from memory_router import Exchange, MemoryRouter, RouteRequest, SQLiteStore

store = SQLiteStore(Path(".local/work.sqlite"))
router = MemoryRouter(store)
result = router.route(RouteRequest(
    message="Who had it on 2026-03-12?",
    as_of=date(2026, 3, 20),
    history=(Exchange("Who owns the Alder handoff?", "Imani Chen."),),
))
packet = result.to_dict()
```

Bind a visibility-scoped store in application code. Persist the result with the host's turn snapshot when using it for an answer. The GitHub repository contains synthetic notes and scenarios. Index files, model weights, and locally authored corpora belong in local storage.

- [Router contract and harness handoff](docs/contract.md)
- [Feature-flagged harness adapter example](examples/harness_adapter.py)
- [LongMemEval](https://github.com/xiaowu0162/LongMemEval) informed the temporal, update, multi-session, and abstention scenarios.
- [MLX LM](https://github.com/ml-explore/mlx-lm) runs the optional planner.
