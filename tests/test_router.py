import hashlib
import json
import shutil
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path

from examples.harness_adapter import prepare_shadow
from memory_router import (Exchange, MemoryRouter, MemoryRouterError, RouteRequest,
                           SQLiteStore, build_index)
from memory_router.corpus import Catalog
from memory_router.evaluation import check, make_request, read_jsonl
from memory_router.types import Batch, Citation, Fact

CORPUS = Path("fixtures/corpus")
TODAY = date(2026, 3, 20)


class FakeModel:
    def __init__(self, response):
        self.response = response
        self.calls = 0

    def plan(self, **_):
        self.calls += 1
        return self.response


class RecordingStore:
    catalog = Catalog({"alder": ("Alder",)}, {"release_status": ("release status",)})
    snapshot_id = "synthetic-fake"

    def __init__(self):
        self.calls = []
        self.fact = None

    def keyword(self, **payload):
        self.calls.append(("keyword", payload))
        return Batch(hits=(self.fact,) if self.fact else ())

    def exact(self, **payload):
        self.calls.append(("exact", payload))
        return Batch()


class RouterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.db = cls.root / "fixture.sqlite"
        cls.snapshot, cls.count = build_index(CORPUS, cls.db)
        cls.store = SQLiteStore(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def route(self, question, *, at=TODAY, history=(), policy="rules", model=None, store=None):
        return MemoryRouter(store or self.store, policy, model).route(RouteRequest(question, at, history))

    def custom_corpus(self, name):
        directory = self.root / name
        shutil.copytree(CORPUS, directory)
        return directory, self.root / f"{name}.sqlite"

    def test_fixture_manifest_and_exact_source(self):
        result = self.route("Who owns the Alder launch handoff?")
        cit = result.facts[0].citation
        raw = (CORPUS / cit.path).read_bytes()
        self.assertEqual(self.count, 48)
        self.assertEqual(result.snapshot_id, self.snapshot)
        self.assertEqual(cit.sha256, hashlib.sha256(raw).hexdigest())
        self.assertEqual(cit.label, "alder/handoff-owner-v2.md#L11")
        self.assertEqual(cit.excerpt, "Value: Imani Chen")
        self.assertEqual(result.usage.rounds, 1)

    def test_carry_context_and_only_retry_missing_slots(self):
        history = (Exchange("Who owns the Alder launch handoff?", "Imani Chen"),)
        result = self.route("Who owns it now, and when is the decision due?", history=history)
        self.assertEqual({fact.value for fact in result.facts}, {"Imani Chen", "2026-03-27"})
        self.assertEqual([step.method for step in result.queries], ["keyword", "exact"])
        self.assertEqual(result.queries[1].targets, ("alder/launch_handoff_owner@2026-03-20",))
        historical = self.route("Who had it on 2026-03-12?", history=history)
        self.assertEqual(historical.facts[0].value, "Niko Vale")

    def test_ambiguity_is_a_turn_with_zero_reads(self):
        context = Exchange("Compare Alder and Tern.")
        check_question = "Who owns that handoff?"
        result = self.route(check_question, history=(context,))
        self.assertEqual(result.outcome, "clarify")
        self.assertEqual(result.clarifying_question, "Do you mean Alder or Tern?")
        self.assertEqual(result.usage.rounds, 0)
        answered = self.route("Tern", history=(context, Exchange(check_question, result.clarifying_question)))
        self.assertEqual(answered.reason, "clarified_project")
        self.assertEqual(answered.facts[0].value, "Rafi Hill")

    def test_specific_alias_and_explicit_topic_override(self):
        result = self.route("Who is the handoff lead for Alder North?",
                            history=(Exchange("Who owns the Tern handoff?", "Mismatched prior text."),))
        self.assertEqual(result.facts[0].value, "Sami Noor")

    def test_revision_and_review_boundaries(self):
        question = "Who owns the Alder handoff?"
        self.assertEqual(self.route(question, at=date(2026, 3, 15)).facts[0].value, "Niko Vale")
        self.assertEqual(self.route(question, at=date(2026, 3, 16)).facts[0].value, "Imani Chen")
        self.assertEqual(self.route(question, at=date(2026, 3, 31)).facts[0].value, "Imani Chen")
        expired = self.route(question, at=date(2026, 4, 1))
        self.assertEqual((expired.outcome, expired.reason, expired.citations), ("abstain", "stale_record", ()))

    def test_missing_conflict_draft_omit_answer_facts(self):
        scenarios = {
            "Who approved the Tern handoff?": "not_found",
            "Who approved the Alder handoff?": "draft_only",
            "What's Beacon release status and release contact?": "conflicting_records",
        }
        for question, reason in scenarios.items():
            with self.subTest(reason=reason):
                answer = self.route(question)
                self.assertEqual((answer.outcome, answer.reason, answer.facts), ("abstain", reason, ()))
                self.assertEqual(answer.usage.rounds, 1)
        self.assertEqual(answer.usage.reference_tokens_emitted, 0)

    def test_draft_successor_leaves_approved_predecessor_live(self):
        corpus, path = self.custom_corpus("draft-revision")
        latest = corpus / "alder/handoff-owner-v2.md"
        latest.write_text(latest.read_text().replace("status: approved", "status: draft"))
        build_index(corpus, path)
        answer = self.route("Who owns the Alder handoff?", store=SQLiteStore(path))
        self.assertEqual(answer.facts[0].value, "Niko Vale")

    def test_wrong_supersession_fails_and_retains_last_snapshot(self):
        corpus, path = self.custom_corpus("bad-revision")
        original, _ = build_index(corpus, path)
        latest = corpus / "alder/handoff-owner-v2.md"
        latest.write_text(latest.read_text().replace("alder-handoff-owner-v1", "tern-handoff-owner-v1"))
        with self.assertRaisesRegex(MemoryRouterError, "invalid supersedes link"):
            build_index(corpus, path)
        self.assertEqual(SQLiteStore(path).snapshot_id, original)

    def test_model_free_hard_budget(self):
        corpus, path = self.custom_corpus("oversize")
        note = corpus / "alder/handoff-owner-v2.md"
        note.write_text(note.read_text().replace("Imani Chen", "🪴" * 175))
        build_index(corpus, path)
        result = self.route("Who owns the Alder handoff?", store=SQLiteStore(path))
        self.assertEqual((result.outcome, result.reason), ("abstain", "budget_exhausted"))
        self.assertEqual(result.usage.excerpts_examined, 1)
        self.assertEqual(result.usage.oversized_excerpts, 1)
        self.assertEqual(result.usage.reference_tokens_emitted, 0)
        self.assertEqual(result.usage.evidence_bytes_emitted, 0)

    def test_store_failure_is_not_missing_evidence(self):
        corpus, path = self.custom_corpus("corrupt")
        build_index(corpus, path)
        with sqlite3.connect(path) as db:
            db.execute("UPDATE sources SET content=? WHERE id=?", (b"changed", "alder-handoff-owner-v2"))
        result = self.route("Who owns the Alder handoff?", store=SQLiteStore(path))
        self.assertEqual((result.outcome, result.reason), ("error", "store_unavailable"))
        self.assertEqual(result.facts, ())

    def test_changed_snapshot_is_detected(self):
        corpus, path = self.custom_corpus("rebuild")
        build_index(corpus, path)
        first = SQLiteStore(path)
        note = corpus / "alder/handoff-owner-v2.md"
        note.write_text(note.read_text().replace("Imani Chen", "Ari Sand"))
        second, _ = build_index(corpus, path)
        self.assertNotEqual(first.snapshot_id, second)
        question = "Who owns the Alder handoff?"
        self.assertEqual(self.route(question, store=first).outcome, "error")
        self.assertEqual(self.route(question, store=SQLiteStore(path)).facts[0].value, "Ari Sand")

    def test_skip_vs_always_and_supplied_context_regression(self):
        store = RecordingStore()
        request = "Who speaks first, based only on the table above?"
        self.assertEqual(self.route(request, store=store).outcome, "skip")
        self.assertEqual(store.calls, [])
        forced = self.route(request, store=store, policy="always")
        self.assertEqual(forced.outcome, "skip")
        self.assertEqual(len(store.calls), 1)
        self.assertEqual(forced.citations, ())

    def test_model_filtering_preserves_authorized_targets(self):
        invalid = FakeModel({"action": "lookup", "project": "tern",
                             "slots": ["launch_handoff_owner"], "terms": ["handoff"]})
        question = "Who takes the baton for Alder?"
        result = self.route(question, policy="mlx", model=invalid)
        self.assertEqual(result.outcome, "abstain")
        self.assertEqual(result.usage.model_fallback, "invalid_model_output")
        valid = FakeModel({"action": "lookup", "project": "alder",
                           "slots": ["launch_handoff_owner"], "terms": ["handoff"]})
        accepted = self.route(question, policy="mlx", model=valid)
        self.assertEqual(accepted.facts[0].project, "alder")
        self.assertEqual(accepted.facts[0].value, "Imani Chen")
        self.assertEqual(valid.calls, 1)

    def test_unadmitted_results_are_rejected(self):
        store = RecordingStore()
        cite = Citation("alder/bad.md", "not-checked", "0" * 64, 1, 1, "Value: Something")
        store.fact = Fact("alder", "release_status", TODAY.isoformat(), "Something", cite)
        result = self.route("What is Alder's launch status?", store=store)
        self.assertEqual(result.outcome, "error")
        self.assertEqual(result.citations, ())

    def test_gold_rejects_wrong_revision_even_with_an_exact_quote(self):
        case = next(case for case in read_jsonl(Path("fixtures/eval/holdout.jsonl")) if case["id"] == "direct-01")
        correct = MemoryRouter(self.store).route(make_request(case))
        old = self.route("Who owns the Alder handoff?", at=date(2026, 3, 12)).facts[0]
        wrong = replace(correct, facts=(replace(old, effective_on=TODAY.isoformat()),))
        self.assertTrue(check(case, correct, CORPUS, self.store.catalog)["correct"])
        self.assertEqual(check(case, wrong, CORPUS, self.store.catalog)["unsupported_facts"], 1)

    def test_invalid_and_bounded_requests(self):
        self.assertEqual(self.route("z" * 501).reason, "invalid_request")
        request = RouteRequest("Who owns it?", TODAY, (
            Exchange("Discard this old exchange.", "Old reply"),
            Exchange("Who owns the Alder handoff?", "x" * 2000),
        ))
        self.assertEqual(len(request.bounded_history()), 1)
        self.assertEqual(len(request.bounded_history()[0].user + request.bounded_history()[0].assistant), 1200)

    def test_shadow_adapter_calls_only_the_trusted_scope(self):
        calls = []

        def load(mode):
            calls.append(mode)
            return self.store

        kwargs = dict(store_for_mode=load, trusted_mode="public", prompt="Who owns the Alder handoff?",
                      completed=(), as_of=TODAY)
        self.assertIsNone(prepare_shadow(enabled=False, **kwargs))
        trace = prepare_shadow(enabled=True, **kwargs)
        self.assertEqual(calls, ["public"])
        self.assertEqual(trace["stop_reason"], "coverage_complete")
        self.assertNotIn("Imani", json.dumps(trace))
