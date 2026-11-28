"""CLI for indexing, chatting, replaying the demo, and benchmarking policies."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from contextlib import ExitStack
from datetime import date
from pathlib import Path

from .corpus import build_index, iso_date
from .evaluation import (acceptance, cold_measurements, evaluate, read_jsonl,
                         system_details)
from .router import MemoryRouter
from .store import SQLiteStore
from .types import Exchange, MemoryRouterError, RouteRequest, RouteResult

FIXTURES = Path("fixtures")
MODEL_HELP = "Local MLX model snapshot directory."


def _date(value: str) -> date:
    try:
        return iso_date(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use YYYY-MM-DD") from exc


def render(result: RouteResult, trace: bool = False) -> str:
    if result.outcome == "evidence":
        lines = [f"{fact.project} · {fact.slot.replace('_', ' ')}: {fact.value} "
                 f"[{fact.citation.label}]" for fact in result.facts]
    elif result.outcome == "clarify":
        lines = [result.clarifying_question or "What should I look up?"]
    elif result.outcome == "skip":
        lines = ["Memory skipped. The host assistant can handle this turn."]
    elif result.outcome == "error":
        lines = ["Memory is unavailable." if result.reason == "store_unavailable"
                 else "Enter a question of up to 500 characters."]
    else:
        explanations = {
            "stale_record": "I found only expired records for the requested date.",
            "draft_only": "I found a draft, but no approved record for that.",
            "conflicting_records": "Approved records disagree. I can't confirm the answer.",
            "budget_exhausted": "The required source line exceeds the evidence budget.",
            "unresolved_slot": "I couldn't identify which recorded fact to look up.",
        }
        lines = [explanations.get(result.reason, "I couldn't find an approved record for that.")]
    if not trace:
        return "\n".join(lines)
    lines.append(f"  {result.outcome} · {result.reason} · stop: {result.stop_reason}")
    for i, query in enumerate(result.queries, 1):
        target = ", ".join(query.targets) or "authorized index"
        terms = ", ".join(query.terms) or "—"
        lines.append(f"  Round {i} · {query.method} · {target} · terms: {terms} "
                     f"· {query.candidates} candidates · {query.elapsed_ms:.2f} ms")
        for key, issue in query.issues.items():
            lines.append(f"    {key}: {issue}")
    if result.missing_slots:
        lines.append("  Missing: " + ", ".join(result.missing_slots))
    for citation in result.citations:
        lines.append(f"  {citation.label} · {citation.record_id}\n    {citation.excerpt}")
    usage = result.usage
    lines.append(f"  {usage.rounds} rounds · {usage.reference_tokens_emitted} evidence tokens emitted "
                 f"· {usage.reference_tokens_examined} examined · {usage.total_ms:.2f} ms")
    if usage.model_invoked:
        lines.append(f"  MLX · {usage.model_ms:.2f} ms · prompt {usage.model_prompt_tokens} "
                     f"· generated {usage.model_generation_tokens}"
                     + (f" · fallback: {usage.model_fallback}" if usage.model_fallback else ""))
    return "\n".join(lines)


def _model(args, stack):
    if args.mlx_model is None:
        raise MemoryRouterError("The mlx policy requires --mlx-model pointing at a local snapshot.")
    from .mlx_policy import MLXPlanner
    return stack.enter_context(MLXPlanner(args.mlx_model))


def _conversation(router, messages, as_of, trace):
    history = []
    for prompt in messages:
        result = router.route(RouteRequest(prompt, as_of, tuple(history[-2:])))
        if trace:
            print(f"\n> {prompt}")
        print(render(result, trace))
        if result.outcome != "error":
            history.append(Exchange(prompt, render(result)))


def _interactive():
    while True:
        try:
            question = input("memory> ")
        except (EOFError, KeyboardInterrupt):
            return
        if question.strip() in {":q", ":quit"}:
            return
        if question.strip():
            yield question


def _chat(args):
    with ExitStack() as stack:
        model = _model(args, stack) if args.policy == "mlx" else None
        _conversation(MemoryRouter(SQLiteStore(args.index), args.policy, model),
                      _interactive(), args.as_of, args.trace)
    return 0


def _demo(args):
    with tempfile.TemporaryDirectory(prefix="memory-router-demo-") as root:
        database = Path(root) / "demo.sqlite"
        snapshot, notes = build_index(args.corpus, database)
        print(f"Synthetic launch handoff · {notes} notes · {snapshot[:12]}")
        messages = (item["message"] for item in read_jsonl(args.scenario))
        _conversation(MemoryRouter(SQLiteStore(database)), messages, args.as_of, trace=True)
    return 0


def _eval(args):
    policies = tuple(dict.fromkeys(args.policies.split(",")))
    if any(policy not in {"rules", "always", "mlx"} for policy in policies):
        raise MemoryRouterError("Policy choices are rules,always,mlx.")
    if args.accept and not {"rules", "always"}.issubset(policies):
        raise MemoryRouterError("Acceptance requires both rules and always.")
    cases = read_jsonl(args.cases)
    if len({row.get("id") for row in cases}) != len(cases) or any(not row.get("id") for row in cases):
        raise MemoryRouterError("Evaluation cases need distinct nonempty IDs.")
    store = SQLiteStore(args.index)
    with ExitStack() as stack:
        model = _model(args, stack) if "mlx" in policies else None
        if model is not None:
            model.warm_up()
        reports = {policy: evaluate(MemoryRouter(store, policy, model if policy == "mlx" else None),
                                    cases, args.corpus, args.passes)
                   for policy in policies}
        info = model.info if model else None
    outcome = {
        "schema_version": 1, "hardware": system_details(), "suite": args.cases.name,
        "suite_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        "snapshot_id": store.snapshot_id, "policies": reports,
        "cold": cold_measurements(args.corpus) if args.measure_cold else None,
        "mlx": info,
    }
    if args.accept:
        outcome["acceptance"] = {"rules": acceptance(reports["rules"], reports["always"])}
        if "mlx" in reports:
            outcome["acceptance"]["mlx"] = acceptance(reports["mlx"], reports["always"], reports["rules"])
    print(f"{args.cases.name} · {len(cases)} turns × {args.passes} passes · snapshot {store.snapshot_id[:12]}")
    heading = "policy  correct  grounded  rounds/pass  evidence tokens/pass  warm p50/p95"
    print(heading)
    for policy, report in reports.items():
        median, p95 = (report["latency_ms"]["total_ms"][key] for key in ("p50", "p95"))
        rounds = report["per_pass_average"]["rounds"]
        evidence = report["per_pass_average"]["reference_tokens_examined"]
        total_grounded = sum(row["expected"] == "evidence" for row in report["cases"])
        print(f"{policy:<7} {report['correct']:>3}/{len(cases):<4} {report['grounded_correct']:>3}/{total_grounded:<5}"
              f" {rounds:>8g} {evidence:>19g}   {median:.3f}/{p95:.3f} ms")
        if policy == "rules" and not args.accept:
            print(f"  MLX experiment trigger: {report['planning_misses']} planning misses")
        for failed in (row for row in report["cases"] if not row["correct"]):
            print(f"  {failed['id']}: " + "; ".join(failed["notes"]))
        if policy in outcome.get("acceptance", {}):
            decision = outcome["acceptance"][policy]
            print(f"  {'PASS' if decision['passed'] else 'FAIL'} · "
                  f"{decision['search_round_savings']:.1%} fewer search rounds vs always")
            for check, passed in decision["gates"].items():
                if not passed:
                    print(f"    missed {check}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
        print(f"Report: {args.json}")
    return int(args.accept and not outcome["acceptance"]["rules"]["passed"])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="memory-router", description=__doc__)
    parser.add_argument("--version", action="version", version="memory-router 0.1.0")
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="Build a local read-only snapshot.")
    index.add_argument("corpus", type=Path)
    index.add_argument("--out", type=Path, required=True)
    chat = commands.add_parser("chat", help="Start a local question-and-evidence REPL.")
    chat.add_argument("--index", type=Path, required=True)
    chat.add_argument("--as-of", type=_date, default=date.today())
    chat.add_argument("--policy", choices=("rules", "always", "mlx"), default="rules")
    chat.add_argument("--mlx-model", type=Path, help=MODEL_HELP)
    chat.add_argument("--trace", action="store_true")
    demo = commands.add_parser("demo", help="Replay the bundled synthetic workplace session.")
    demo.add_argument("--corpus", type=Path, default=FIXTURES / "corpus")
    demo.add_argument("--scenario", type=Path, default=FIXTURES / "demo.jsonl")
    demo.add_argument("--as-of", type=_date, default=date(2026, 3, 20))
    evaluation = commands.add_parser("eval", help="Run exact citation, routing, and latency checks.")
    evaluation.add_argument("--index", type=Path, required=True)
    evaluation.add_argument("--corpus", type=Path, default=FIXTURES / "corpus")
    evaluation.add_argument("--cases", type=Path, required=True)
    evaluation.add_argument("--policies", default="rules,always", help="Comma-separated policy names.")
    evaluation.add_argument("--passes", type=int, default=5)
    evaluation.add_argument("--mlx-model", type=Path, help=MODEL_HELP)
    evaluation.add_argument("--accept", action="store_true", help="Apply the holdout acceptance gates.")
    evaluation.add_argument("--measure-cold", action="store_true")
    evaluation.add_argument("--json", type=Path, help="Write a detailed reproducible JSON scorecard.")
    args = parser.parse_args(argv)
    try:
        if args.command == "index":
            digest, count = build_index(args.corpus, args.out)
            print(f"Indexed {count} Markdown notes · {digest}")
            return 0
        return {"chat": _chat, "demo": _demo, "eval": _eval}[args.command](args)
    except (MemoryRouterError, OSError, KeyError, TypeError, ValueError) as exc:
        print(f"memory-router: {exc}", file=sys.stderr)
        return 2
