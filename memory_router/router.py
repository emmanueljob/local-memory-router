"""Coordinate read-only policies, verify their evidence, and enforce stopping."""

from __future__ import annotations

import re
import time
from typing import Protocol

from .planner import Plan, plan_rules
from .store import EvidenceStore
from .types import (EvidenceBudget, Exchange, Fact, Lookup, MemoryRouterError, RouteRequest,
                    RouteResult, SearchTrace, Usage, reference_tokens)

TERMINAL_ISSUES = ("conflicting_records", "budget_exhausted", "stale_record", "draft_only", "not_found")
SAFE_TERM = re.compile(r"[^\W_]{2,40}", re.UNICODE)


class ModelPlanner(Protocol):
    def plan(self, *, message: str, history: tuple[Exchange, ...], project: str,
             slots: dict[str, tuple[str, ...]], usage: Usage) -> dict | None: ...


def _target(key: Lookup) -> str:
    return f"{key.project}/{key.slot}@{key.at.isoformat()}"


def _model_plan(plan: Plan, suggestion: dict, store: EvidenceStore) -> Plan:
    if (not isinstance(suggestion, dict) or set(suggestion) != {"action", "project", "slots", "terms"}
            or suggestion["action"] not in ("lookup", "skip") or suggestion["project"] != plan.project):
        raise ValueError("invalid model action or project")
    slots = suggestion["slots"]
    terms = suggestion["terms"]
    if suggestion["action"] == "skip" and slots == [] and terms == []:
        return Plan("skip", "model_skip", terms=plan.terms)
    if (suggestion["action"] != "lookup" or not isinstance(slots, list) or not 1 <= len(slots) <= 2
            or any(not isinstance(slot, str) or slot not in store.catalog.slots for slot in slots)
            or len(set(slots)) != len(slots)):
        raise ValueError("invalid model slots")
    if (not isinstance(terms, list) or len(terms) > 12
            or any(not isinstance(term, str) or SAFE_TERM.fullmatch(term) is None for term in terms)):
        raise ValueError("invalid model query terms")
    assert plan.project is not None and plan.at is not None
    return Plan("lookup", "model_lookup", tuple(Lookup(plan.project, slot, plan.at) for slot in slots),
                tuple(dict.fromkeys(word.casefold() for word in terms)) or plan.terms)


class MemoryRouter:
    def __init__(self, store: EvidenceStore, policy: str = "rules", model: ModelPlanner | None = None):
        if policy not in {"rules", "always", "mlx"} or (policy == "mlx" and model is None):
            raise ValueError("Use rules, always, or mlx with a model planner.")
        self.store = store
        self.policy = policy
        self.model = model

    def route(self, request: RouteRequest) -> RouteResult:
        start = time.perf_counter_ns()
        usage = Usage()
        budget = EvidenceBudget(usage)
        trace = []
        facts = {}
        issues = {}
        plan = None
        try:
            history = request.bounded_history()
            plan = plan_rules(request, history, self.store.catalog)
            if self.model is not None and self.policy == "mlx" and plan.reason == "unresolved_slot":
                assert plan.project is not None
                model_start = time.perf_counter_ns()
                try:
                    usage.model_invoked = True
                    suggestion = self.model.plan(message=request.message, history=history,
                                                 project=plan.project, slots=self.store.catalog.slots, usage=usage)
                    if suggestion is not None:
                        plan = _model_plan(plan, suggestion, self.store)
                    elif usage.model_fallback is None:
                        usage.model_fallback = "model_declined"
                except (ValueError, MemoryRouterError):
                    usage.model_fallback = "invalid_model_output"
                finally:
                    usage.model_ms = (time.perf_counter_ns() - model_start) / 1_000_000
            usage.planning_ms = (time.perf_counter_ns() - start) / 1_000_000

            if plan.action in {"lookup", "probe"} or self.policy == "always":
                self._batch("keyword", plan, plan.lookups, request, budget, trace, facts, issues)

            if plan.action != "lookup":
                outcome = "abstain" if plan.action == "probe" else plan.action
                return self._result(outcome, plan.reason, plan.reason, plan.question,
                                    (), (), trace, usage, start)

            pending = tuple(key for key in plan.lookups if key not in facts
                            and issues.get(key) in {None, "keyword_miss"})
            if pending and not any(issue in TERMINAL_ISSUES for issue in issues.values()):
                self._batch("exact", plan, pending, request, budget, trace, facts, issues)
            missing = tuple(key for key in plan.lookups if key not in facts)
            if missing:
                reason = next((reason for reason in TERMINAL_ISSUES
                               if any(issues.get(key) == reason for key in missing)), "not_found")
                return self._result("abstain", reason, reason, None, (), missing,
                                    trace, usage, start)
            return self._result("evidence", plan.reason, "coverage_complete", None,
                                tuple(facts[key] for key in plan.lookups), (), trace, usage, start)
        except MemoryRouterError:
            reason = "invalid_request" if plan is None else "store_unavailable"
            # The error code is stable, and renderer output stays safe for caller-facing use.
            return self._result("error", reason, reason, None, (), (), trace, usage, start)

    def _batch(self, method, plan, targets, request, budget, trace, facts, issues):
        usage = budget.usage
        start = time.perf_counter_ns()
        validation_before = usage.validation_ms
        usage.rounds += 1
        terms = plan.terms if method == "keyword" else ()
        if method == "keyword":
            batch = self.store.keyword(lookups=targets, terms=terms, as_of=plan.at or request.as_of, budget=budget,
                                       project=plan.project if plan.action == "probe" else None)
        else:
            batch = self.store.exact(lookups=targets, budget=budget)
        search_elapsed = (time.perf_counter_ns() - start) / 1_000_000
        search_elapsed = max(0.0, search_elapsed - usage.validation_ms + validation_before)
        usage.search_ms += search_elapsed
        usage.candidates += batch.candidates

        validation_start = time.perf_counter_ns()
        try:
            if len(batch.hits) > 2:
                raise MemoryRouterError("The store exceeded the per-round excerpt limit.")
            if any(not budget.admitted(fact.citation) for fact in batch.hits):
                raise MemoryRouterError("The store returned evidence outside the turn budget.")
            if targets:
                for fact in batch.hits:
                    self._accept(fact, targets, facts)
                for key in targets:
                    issues.pop(key, None)
                issues.update(batch.issues)
        finally:
            usage.validation_ms += (time.perf_counter_ns() - validation_start) / 1_000_000
        scope = tuple(map(_target, targets))
        if plan.action == "probe":
            scope = (f"{plan.project}/*@{plan.at.isoformat()}",)
        trace.append(SearchTrace(method, terms, scope, batch.candidates,
                                 tuple(fact.citation.record_id for fact in batch.hits) if targets else (),
                                 {_target(key): issue for key, issue in batch.issues.items()}, search_elapsed))

    @staticmethod
    def _accept(fact: Fact, targets, facts):
        citation = fact.citation
        key = next((key for key in targets if (key.project, key.slot, key.at.isoformat())
                    == (fact.project, fact.slot, fact.effective_on)), None)
        if (key is None or key in facts or not citation.excerpt.startswith("Value:")
                or citation.excerpt[6:].strip() != fact.value or not fact.value
                or citation.start_line != citation.end_line or citation.start_line < 1
                or re.fullmatch(r"[0-9a-f]{64}", citation.sha256) is None):
            raise MemoryRouterError("The store returned a fact without matching evidence.")
        facts[key] = fact

    def _result(self, outcome, reason, stop, question, facts, missing, trace, usage, start):
        usage.reference_tokens_emitted = sum(reference_tokens(fact.citation.evidence) for fact in facts)
        usage.evidence_bytes_emitted = sum(len(fact.citation.evidence.encode("utf-8")) for fact in facts)
        usage.total_ms = (time.perf_counter_ns() - start) / 1_000_000
        return RouteResult(self.store.snapshot_id, outcome, reason, stop, tuple(trace), tuple(facts),
                           tuple(key.slot for key in missing), question, usage)
