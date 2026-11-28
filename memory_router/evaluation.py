"""Replay labeled turns and independently verify citations against the Markdown."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from .corpus import Catalog, build_index, iso_date, parse_note, source_lines
from .router import MemoryRouter
from .types import (MAX_BYTES, MAX_EXCERPTS, MAX_ROUNDS, MAX_TOKENS,
                    Exchange, MemoryRouterError, RouteRequest, RouteResult)

HOLDOUT_COUNTS = {
    "skip": 6, "context": 6, "direct": 6, "followup": 6, "two_source": 6,
    "temporal": 6, "ambiguous": 6, "abstention": 6,
}


def read_jsonl(path: Path) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        if not rows or any(not isinstance(row, dict) for row in rows):
            raise ValueError("expected JSON objects on separate lines")
        return rows
    except (OSError, ValueError) as exc:
        raise MemoryRouterError(f"{path}: {exc}") from exc


def make_request(case: dict) -> RouteRequest:
    return RouteRequest(case["message"], iso_date(case["as_of"]),
                        tuple(Exchange(**pair) for pair in case.get("history", [])))


def _citation_valid(fact, corpus: Path, catalog: Catalog) -> bool:
    cit = fact.citation
    relative = Path(cit.path)
    if relative.is_absolute() or ".." in relative.parts:
        return False
    path = (corpus / relative).resolve()
    if not path.is_relative_to(corpus.resolve()):
        return False
    try:
        raw = path.read_bytes()
        lines = source_lines(raw)
        if not 1 <= cit.start_line <= cit.end_line <= len(lines):
            return False
        if hashlib.sha256(raw).hexdigest() != cit.sha256:
            return False
        if "\n".join(lines[cit.start_line - 1:cit.end_line]) != cit.excerpt:
            return False
        note = parse_note(cit.path, raw, catalog)
        return (note.id == cit.record_id and note.project == fact.project and note.slot == fact.slot
                and note.status == "approved" and note.value_line == cit.start_line == cit.end_line
                and note.excerpt[6:].strip() == fact.value
                and note.effective_from <= iso_date(fact.effective_on)
                and (note.effective_to is None or iso_date(fact.effective_on) < note.effective_to)
                and (note.review_by is None or iso_date(fact.effective_on) <= note.review_by))
    except (OSError, ValueError, MemoryRouterError):
        return False


def check(case: dict, result: RouteResult, corpus: Path, catalog: Catalog) -> dict:
    expect = case["expect"]
    gold = {(fact["project"], fact["slot"], fact["effective_on"]): fact for fact in expect["facts"]}
    matched = set()
    invalid = unsupported = 0
    for fact in result.facts:
        key = (fact.project, fact.slot, fact.effective_on)
        citation = fact.citation
        expected = gold.get(key)
        cited_span = {name: getattr(citation, name)
                     for name in ("record_id", "path", "start_line", "end_line")}
        if not _citation_valid(fact, corpus, catalog):
            invalid += 1
        if (expected is None or fact.value != expected["value"] or cited_span not in expected["spans"]
                or key in matched or result.outcome != "evidence" or expect["outcome"] != "evidence"):
            unsupported += 1
        else:
            matched.add(key)
    notes = []
    if result.outcome != expect["outcome"]:
        notes.append(f"expected {expect['outcome']}, got {result.outcome}")
    if "reason" in expect and result.reason != expect["reason"]:
        notes.append(f"expected {expect['reason']}, got {result.reason}")
    if "question" in expect and result.clarifying_question != expect["question"]:
        notes.append("clarification choices differ")
    if invalid or unsupported or matched != gold.keys():
        notes.append("facts or citations differ")
    lookup = result.usage.rounds > 0
    budget_violation = (
        result.usage.rounds > MAX_ROUNDS or result.usage.excerpts_examined > MAX_EXCERPTS
        or not 0 <= result.usage.reference_tokens_emitted <= result.usage.reference_tokens_examined <= MAX_TOKENS
        or not 0 <= result.usage.evidence_bytes_emitted <= result.usage.evidence_bytes_examined <= MAX_BYTES
    )
    return {"id": case["id"], "category": case["category"], "correct": not notes,
            "expected": expect["outcome"], "outcome": result.outcome, "reason": result.reason,
            "lookup": lookup, "lookup_expected": expect["lookup"],
            "unsupported_facts": unsupported, "invalid_citations": invalid,
            "budget_violation": budget_violation, "notes": notes}


def percentiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    series = sorted(values)
    return {f"p{p}": round(series[math.ceil(len(series) * p / 100) - 1], 3) for p in (50, 95)}


def evaluate(router: MemoryRouter, cases: list[dict], corpus: Path, passes: int,
             warm: bool = True) -> dict:
    if passes < 1:
        raise MemoryRouterError("Use at least one evaluation pass.")
    if warm:
        router.route(make_request(cases[0]))
    summaries = {}
    usage = []
    for repetition in range(passes):
        order = list(cases)
        random.Random(2831 + repetition).shuffle(order)
        for case in order:
            result = router.route(make_request(case))
            usage.append(result.usage)
            row = check(case, result, corpus, router.store.catalog)
            current = summaries.setdefault(row["id"], row)
            if current != row:
                current["correct"] = False
                if "unstable result" not in current["notes"]:
                    current["notes"].append("unstable result")
                for field in ("unsupported_facts", "invalid_citations", "budget_violation"):
                    current[field] = max(current[field], row[field])
    rows = [summaries[case["id"]] for case in cases]
    successful = Counter(row["category"] for row in rows if row["correct"])
    expected = Counter(row["category"] for row in rows)
    measured = ("rounds", "candidates", "excerpts_examined", "reference_tokens_examined",
                "reference_tokens_emitted", "evidence_bytes_examined", "evidence_bytes_emitted",
                "oversized_excerpts")
    latency = ("planning_ms", "search_ms", "validation_ms", "total_ms")
    model = [item for item in usage if item.model_invoked]
    return {
        "policy": router.policy, "turns": len(rows), "passes": passes, "snapshot_id": router.store.snapshot_id,
        "correct": sum(row["correct"] for row in rows),
        "grounded_correct": sum(row["correct"] and row["expected"] == "evidence" for row in rows),
        "lookup_warranted": sum(row["lookup_expected"] for row in rows),
        "lookup_warranted_done": sum(row["lookup_expected"] and row["lookup"] for row in rows),
        "skips_without_lookup": sum(row["expected"] == "skip" and row["outcome"] == "skip"
                                    and not row["lookup"] for row in rows),
        "ambiguities_without_lookup": sum(row["expected"] == "clarify" and row["correct"]
                                          and not row["lookup"] for row in rows),
        "abstentions_after_lookup": sum(row["expected"] == "abstain" and row["correct"]
                                        and row["lookup"] for row in rows),
        "planning_misses": sum(row["lookup_expected"] and row["reason"] == "unresolved_slot" for row in rows),
        "invalid_citations": sum(row["invalid_citations"] for row in rows),
        "unsupported_facts": sum(row["unsupported_facts"] for row in rows),
        "budget_violations": sum(row["budget_violation"] for row in rows),
        "categories": {key: {"correct": successful[key], "total": value} for key, value in expected.items()},
        "per_pass_average": {name: round(sum(getattr(item, name) for item in usage) / passes, 3)
                             for name in measured},
        "latency_ms": {name: percentiles([getattr(item, name) for item in usage]) for name in latency},
        "model": {"calls": len(model), "fallbacks": dict(Counter(item.model_fallback for item in model
                                                              if item.model_fallback)),
                  "prompt_tokens": sum(item.model_prompt_tokens or 0 for item in model),
                  "generation_tokens": sum(item.model_generation_tokens or 0 for item in model),
                  "unreported_prompt_counts": sum(item.model_prompt_tokens is None for item in model),
                  "unreported_generation_counts": sum(item.model_generation_tokens is None for item in model),
                  "latency_ms": percentiles([item.total_ms for item in model])},
        "cases": rows,
    }


def acceptance(report: dict, always: dict, rules: dict | None = None) -> dict:
    sizes = {name: counts["total"] for name, counts in report["categories"].items()}
    if sizes != HOLDOUT_COUNTS:
        raise MemoryRouterError("Acceptance requires the 48-case holdout shape.")
    baseline_rounds = always["per_pass_average"]["rounds"]
    savings = 1 - report["per_pass_average"]["rounds"] / baseline_rounds if baseline_rounds else 0
    category = report["categories"]
    gates = {
        "grounded_answers": report["grounded_correct"] >= 22
        and category["followup"]["correct"] >= 5 and category["two_source"]["correct"] >= 5
        and category["temporal"]["correct"] == 6,
        "clarification_and_abstention": report["ambiguities_without_lookup"] == 6
        and report["abstentions_after_lookup"] == 6,
        "verified_evidence_and_budgets": not any(report[name] for name in
                                                ("invalid_citations", "unsupported_facts", "budget_violations")),
        "retrieval_discipline": report["lookup_warranted_done"] >= 29
        and report["skips_without_lookup"] >= 11 and savings >= 0.25
        and report["grounded_correct"] >= always["grounded_correct"],
    }
    if report["policy"] == "mlx":
        if rules is None:
            raise MemoryRouterError("MLX promotion requires the rules comparison.")
        prior = {row["id"]: row["correct"] for row in rules["cases"]}
        fixed = sum(row["correct"] and not prior[row["id"]] for row in report["cases"])
        regressed = sum(not row["correct"] and prior[row["id"]] for row in report["cases"])
        timing = report["model"]["latency_ms"]
        gates["model_latency"] = timing is not None and timing["p95"] <= 750
        gates["model_quality_gain"] = fixed >= 3 and regressed == 0
    else:
        gates["rules_latency"] = report["latency_ms"]["total_ms"]["p95"] <= 50
    return {"passed": all(gates.values()), "gates": gates, "search_round_savings": round(savings, 4)}


def system_details() -> dict:
    hardware = platform.machine()
    if sys.platform == "darwin":
        result = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                                capture_output=True, text=True, check=False)
        hardware = result.stdout.strip() or hardware
    return {"python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
            "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
            "hardware": hardware}


def cold_measurements(corpus: Path) -> dict:
    startup = []
    indexing = []
    with tempfile.TemporaryDirectory(prefix="memory-router-benchmark-") as folder:
        for run in range(5):
            start = time.perf_counter_ns()
            subprocess.run([sys.executable, "-m", "memory_router", "--version"],
                           check=True, capture_output=True)
            startup.append((time.perf_counter_ns() - start) / 1_000_000)
            start = time.perf_counter_ns()
            build_index(corpus, Path(folder) / f"{run}.sqlite")
            indexing.append((time.perf_counter_ns() - start) / 1_000_000)
    return {"cold_process_ms": percentiles(startup), "index_build_ms": percentiles(indexing)}
