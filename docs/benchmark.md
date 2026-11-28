# Synthetic benchmark

Measured on Apple M5 Pro with Python 3.12.16 and SQLite 3.53.1. The 48-turn holdout ran five shuffled passes per policy against the same indexed 48-note corpus. The [machine-readable scorecard](benchmark.json) contains the suite and snapshot digests, timings by stage, acceptance checks, and every case outcome.

| Policy | Correct turns | Grounded answers | Search rounds per pass | Examined evidence tokens per pass | Warm routing p50 / p95 |
|---|---:|---:|---:|---:|---:|
| Always retrieve | 45/48 | 22/24 | 51 | 697 | 0.179 / 0.283 ms |
| Rules | 45/48 | 22/24 | 34 | 450 | 0.171 / 0.300 ms |
| Conditional MLX | 47/48 | 23/24 | 33 | 450 | 0.172 / 131.514 ms |

**Rules passed.** They used 33.3% fewer search rounds and 35.4% fewer examined evidence tokens than always-retrieve and matched its grounded-answer score. All six temporal, six ambiguity, and six abstention cases passed. The run emitted zero unsupported facts and invalid citations, with zero budget violations.

**MLX stays opt-in.** It corrected the general-advice turn and the handoff-owner paraphrase. It skipped an elliptical follow-up asking for the last day to make a decision. Two corrected turns fell short of the three-turn promotion gate. The model ran on three turns per pass, with 15 calls across the run, 4,655 prompt tokens, 285 generated tokens, and a 161.831 ms p95 on model-invoked turns. All calls returned within the deadline.

The cold CLI startup p50/p95 was 29.844/32.348 ms. The cold index-build p50/p95 was 4.886/5.171 ms. The measured MLX process and model load was 804.526 ms. These measurements cover routing and evidence validation. The CLI renders structured facts directly.

The initial rehearsal exposed an unsupported phrasing for “based only on” supplied text. That phrasing became a unit test, and the scorecard uses a fresh set of held-out questions. The disjoint 16-turn development suite provided the MLX trigger and prompt examples of errors to address. The benchmark covers typed synthetic Markdown records and follows evaluation patterns from [LongMemEval](https://github.com/xiaowu0162/LongMemEval).
