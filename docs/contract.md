# Router contract

`RouteRequest` accepts a current message (1–500 characters), a calendar date, and up to the two most recent completed user/assistant exchanges. The router budgets 1,200 characters for history and uses user turns to resolve project references. A project-only reply can resolve the previous clarification in the REPL.

`MemoryRouter(store, policy).route(request)` returns a versioned `RouteResult`. The JSON shape includes the snapshot ID, outcome, reason, stop reason, traced queries, answer facts, citations, missing slots, optional clarification, and usage. Each evidence fact identifies its project, slot, and effective date. Each citation contains the relative Markdown path, record ID, source SHA-256, exact excerpt, and inclusive 1-based line range. `skip`, `clarify`, `abstain`, and `error` emit zero answer facts or citations. A two-slot answer requires both facts.

| Area | Behavior |
|---|---|
| Scoped store | `EvidenceStore` exposes batched keyword and exact lookup against an authorized snapshot. Open a fresh `SQLiteStore` after rebuilding the index. An in-flight lookup detects a changed snapshot and fails closed. |
| Search plan | Resolve the project and at most two fact slots. Run one keyword batch. Retry only individually missing slots with an exact lookup if the keyword batch could not match. A familiar project with an unresolved field permits a bounded project-only probe for trace visibility, then abstains unless the planner resolved the slot before searching. |
| Search budget | Two rounds, two candidate excerpt reads per round, four unique excerpt reads per turn. Each admitted excerpt is at most 150 reference tokens and 600 UTF-8 bytes. Turn totals are 600 tokens and 2,400 bytes. Token units match Unicode words and individual punctuation. Budget charges count the label and exact quoted line. |
| Always-retrieve control | Makes the same lookups as rules on memory turns and forces a batch against the authorized index on turns that rules would skip or clarify. Forced results are discarded. |
| Model policy | Asks MLX only when the rules know the project but have no slot. Project, date, field names, budgets, citation checks, and all evidence reads are application-controlled. Invalid output falls back to rules. The model prompt is capped at 768 actual tokenizer tokens, with up to 128 generation tokens and a one-second request deadline. |
| Temporal meaning | Date is the effective date of the fact in the current snapshot. It supports questions such as who owned something on a prior date. The snapshot does not reconstruct what records were visible to an assistant on that prior date. |
| Scope | The PoC expects curated, typed records and a small alias dictionary. It supports one project per turn and one effective date. Writes belong to the host's editing workflow. |

## Harness integration

Start with a shadow invocation in `prepare_turn` after loading completed exchanges and before freezing the turn snapshot. Route against a synthetic fixture store bound to the trusted public/private mode. The [adapter example](../examples/harness_adapter.py) records only decision metadata and shows how to map modes to authorized snapshot files. Compare shadow decisions with existing harness behavior before enabling evidence consumption.

For an opt-in cohort, freeze `result.to_dict()` with the existing execution snapshot so retries reuse the same date and evidence. Pass only verified facts to answer generation. Render clarification and abstention directly. If later knowledge calls are exposed in that cohort, serve them from the frozen packet or enforce the remainder of the same two-round budget in the host. The prototype does not deploy or modify the harness.
