import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from scrutineer import evaluate, metrics, privacyqa, ragtruth
from scrutineer.claude import CallError, Claude
from scrutineer.documents import Document, InputError

from .fakes import claim, claims_json, cite, handoff, message, text, usage

SETTINGS = evaluate.Settings(model="claude-opus-5-5", effort="medium", workers=4)


class RoutingCaller:
    """Answers each request by looking at it, so parallel calls get the right reply in any order."""

    fallbacks = True

    def __init__(self, route):
        self.route = route
        self.requests = []
        self.lock = threading.Lock()

    def __call__(self, request):
        with self.lock:
            self.requests.append(request)
        reply = self.route(request)
        if isinstance(reply, BaseException):
            raise reply
        return reply


def question_of(request):
    return request["messages"][0]["content"][-1]["text"].split("\n", 1)[1]


def draft_of(request):
    return next(b["source"]["data"] for b in request["messages"][0]["content"] if b.get("title", "").startswith("Draft"))


def privacy_data():
    p1 = Document.from_sentences("Privacy policy: one", ["We collect email.", "We share data with partners.", "Delete in settings."],
                                 ["1", "2", "10"])
    p2 = Document.from_sentences("Privacy policy: two", ["We never sell data."], ["1"])
    questions = (
        privacyqa.Question("P1", "Q1", "Do you share my data?", (frozenset({"2"}), frozenset({"2"}), frozenset())),
        privacyqa.Question("P1", "Q2", "Do you track location?", (frozenset(), frozenset(), frozenset({"1"}))),
        privacyqa.Question("P1", "Q3", "How do I delete my account?", (frozenset({"10"}),) * 3),
        privacyqa.Question("P2", "Q4", "Do you sell data?", (frozenset({"1"}), frozenset({"1"}), frozenset())),
    )
    return privacyqa.Dataset("test", {"P1": p1, "P2": p2}, questions, ("a note",))


def privacy_route(request):
    q = question_of(request)
    if q.startswith("Do you share"):
        return message([text("Yes, with partners", cite(0, 1, 2))])
    if q.startswith("Do you track"):
        return message([handoff("not_covered")], stop_reason="tool_use")
    if q.startswith("How do I delete"):
        return message([text("In settings", cite(0, 2, 3))])
    return message([text("We never sell it.")])  # uncited: rests on nothing


class PrivacyQARunTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.out = Path(self.dir.name) / "run"

    def tearDown(self):
        self.dir.cleanup()

    def test_full_run(self):
        caller = RoutingCaller(privacy_route)
        report = evaluate.evaluate_privacyqa(Claude(caller), privacy_data(), self.out, SETTINGS)
        self.assertTrue(report["complete"])
        self.assertEqual((report["items"], report["scored"]), (4, 4))
        records = {r["query_id"]: r for r in map(json.loads, (self.out / "results.jsonl").read_text().splitlines())}
        self.assertEqual(records["Q1"]["predicted"], ["2"])
        self.assertEqual(records["Q2"]["predicted"], [])
        self.assertEqual(records["Q3"]["predicted"], ["10"])
        self.assertEqual(records["Q4"]["status"], "uncited")
        expected = metrics.macro_prf([
            metrics.score_against_experts(frozenset({"2"}), privacy_data().questions[0].references),
            metrics.score_against_experts(frozenset(), privacy_data().questions[1].references),
            metrics.score_against_experts(frozenset({"10"}), privacy_data().questions[2].references),
            metrics.score_against_experts(frozenset(), privacy_data().questions[3].references),
        ]).as_percent()
        self.assertEqual({k: report["scores"][k] for k in expected}, expected)
        self.assertEqual(report["statuses"], {"answered": 2, "handed_off": 1, "uncited": 1})
        self.assertEqual(report["handoff_reasons"], {"not_covered": 1})
        self.assertEqual(report["prompt"], evaluate.ANSWER_PROMPT)
        self.assertIn("anthropic_sdk_version", report)
        self.assertEqual(report["data_notes"], ["a note"])
        self.assertEqual(report["cost"]["calls"], 4)
        self.assertGreater(report["cost"]["spent_this_run_usd"], 0)
        markdown = (self.out / "report.md").read_text()
        self.assertIn("| **Scrutineer** |", markdown)
        self.assertIn("Paper: Human | 68.8 | 69.0 | 68.9", markdown)
        self.assertEqual(json.loads((self.out / "report.json").read_text())["scored"], 4)

    def test_each_policy_warms_the_cache_before_its_other_questions(self):
        caller = RoutingCaller(privacy_route)
        evaluate.evaluate_privacyqa(Claude(caller), privacy_data(), self.out, SETTINGS)
        order = [question_of(r) for r in caller.requests]
        self.assertEqual(order[0], "Do you share my data?")  # P1's first question ran alone
        self.assertEqual(set(order[1:3]), {"Do you track location?", "How do I delete my account?"})
        self.assertEqual(order[3], "Do you sell data?")

    def test_budget_stops_the_run_and_marks_it_incomplete(self):
        def expensive(request):
            return message([text("Yes", cite(0, 1, 2))], usage=usage(0, 100_000))  # $2.00 each

        report = evaluate.evaluate_privacyqa(Claude(RoutingCaller(expensive), budget=1.0), privacy_data(), self.out, SETTINGS)
        self.assertFalse(report["complete"])
        self.assertEqual(report["scored"], 1)
        self.assertEqual(report["not_run"], 3)
        self.assertIn("budget", report["stopped_early"])
        markdown = (self.out / "report.md").read_text()
        self.assertIn("INCOMPLETE", markdown)
        self.assertIn("| Scrutineer, 1 of 4 items (incomplete) |", markdown)
        self.assertNotIn("**Scrutineer**", markdown)
        self.assertIn("(1 call, 0 from saved responses)", markdown)

    def test_one_failed_call_is_recorded_and_the_run_goes_on(self):
        def flaky(request):
            if question_of(request).startswith("Do you track"):
                return CallError("API error 500", fatal=False, status=500)
            return privacy_route(request)

        report = evaluate.evaluate_privacyqa(Claude(RoutingCaller(flaky)), privacy_data(), self.out, SETTINGS)
        self.assertEqual((report["scored"], report["errors"], report["complete"]), (3, 1, False))
        records = [json.loads(line) for line in (self.out / "results.jsonl").read_text().splitlines()]
        self.assertTrue(any(r.get("error", "").startswith("api:") for r in records))

    def test_an_error_that_would_repeat_stops_the_run(self):
        def no_auth(request):
            return CallError("bad credentials", fatal=True, status=401)

        report = evaluate.evaluate_privacyqa(Claude(RoutingCaller(no_auth)), privacy_data(), self.out, SETTINGS)
        self.assertEqual(report["scored"], 0)
        self.assertEqual(report["stopped_early"], "bad credentials")
        self.assertNotIn("scores", report)

    def test_ctrl_c_writes_a_partial_report(self):
        def interrupted(request):
            return KeyboardInterrupt() if question_of(request).startswith("Do you share") else privacy_route(request)

        report = evaluate.evaluate_privacyqa(Claude(RoutingCaller(interrupted)), privacy_data(), self.out, SETTINGS)
        self.assertEqual(report["stopped_early"], evaluate.INTERRUPTED)
        self.assertEqual((report["scored"], report["not_run"], report["complete"]), (0, 4, False))
        self.assertIn("Interrupted (Ctrl-C)", (self.out / "report.md").read_text())

    def test_bad_input_becomes_an_error_record(self):
        data = privacy_data()
        data = privacyqa.Dataset("test", data.policies, data.questions + (
            privacyqa.Question("P2", "Q5", "\u200b", (frozenset(),)),), ())
        report = evaluate.evaluate_privacyqa(Claude(RoutingCaller(privacy_route)), data, self.out, SETTINGS)
        self.assertEqual(report["errors"], 1)
        records = [json.loads(line) for line in (self.out / "results.jsonl").read_text().splitlines()]
        self.assertIn("input: The question is empty.", [r.get("error") for r in records])

    def test_sample(self):
        caller = RoutingCaller(privacy_route)
        report = evaluate.evaluate_privacyqa(Claude(caller), privacy_data(), self.out,
                                             evaluate.Settings("claude-opus-5-5", "medium", sample=2, seed=1))
        self.assertEqual(report["items"], 2)
        self.assertEqual(report["from_labels"]["questions"], 2)


def rag_items():
    passages = (Document.from_text("Passage 1", "Boil eggs for 9 minutes."), Document.from_text("Passage 2", "Cool them in ice water."))
    return (
        ragtruth.Item("r1", "s1", "QA", "gen-a", "test", "good", "how long to boil eggs", passages,
                      "Boil them for 9 minutes.", (), 0),
        ragtruth.Item("r2", "s1", "QA", "gen-b", "test", "good", "how long to boil eggs", passages,
                      "  Boil them for\u200b 20 minutes.", ((17, 27),), 1),
        ragtruth.Item("r3", "s1", "QA", "gen-a", "test", "good", "how long to boil eggs", passages,
                      "Cool them in ice water.", ((0, 4),), 1),
    )


def rag_route(request):
    draft = draft_of(request)
    if "20 minutes" in draft:
        return message([claims_json(claim("Boil them for 20 minutes.", "contradicted", ["D1:S1"], problem="20 minutes"))])
    if draft.startswith("Cool"):
        return message([claims_json(claim("Cool them in ice water.", "supported", ["D2:S1"]))])
    return message([claims_json(claim("Boil them for 9 minutes.", "supported", ["D1:S1"]))])


class RAGTruthRunTest(unittest.TestCase):
    def test_full_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            data = ragtruth.Dataset(rag_items(), ())
            report = evaluate.evaluate_ragtruth(Claude(RoutingCaller(rag_route)), data, out, SETTINGS)
            records = {r["id"]: r for r in map(json.loads, (out / "results.jsonl").read_text().splitlines())}
            self.assertTrue(report["complete"])
            # r2's flagged words map back past the leading spaces and the removed zero-width space
            self.assertEqual(records["r2"]["spans"], [[17, 27]])
            self.assertEqual(rag_items()[1].response[17:27], "20 minutes")
            self.assertEqual(report["response_level"]["confusion"], {"tp": 1, "fp": 0, "fn": 1, "tn": 1})
            self.assertEqual(report["response_level"]["f1"], round(100 * 2 / 3, 1))
            self.assertEqual(report["span_level"], {"precision": 100.0, "recall": round(100 * 10 / 14, 1),
                                                    "f1": round(100 * metrics._f1(1.0, 10 / 14), 1)})
            self.assertEqual(report["by_response_model"]["gen-b"]["responses"], 1)
            self.assertEqual(report["gold_hallucinated"], 2)
            self.assertEqual(report["claims"], {"supported": 2, "contradicted": 1})
            self.assertIn("| **Scrutineer** |", (out / "report.md").read_text())


class HelperTest(unittest.TestCase):
    def test_to_original(self):
        original = "  Hello\u200b world"
        convert = evaluate.to_original("Hello world", original)
        self.assertEqual(evaluate.map_span((6, 11), convert), (9, 14))
        self.assertEqual(original[9:14], "world")
        simple = evaluate.to_original("Hi there", "\n Hi there \n")
        self.assertEqual(evaluate.map_span((3, 8), simple), (5, 10))
        self.assertEqual(evaluate.map_span((4, 4), simple), (6, 6))

    def test_sample_items(self):
        items = list(range(10))
        picked = evaluate.sample_items(items, 4, seed=7)
        self.assertEqual(picked, sorted(picked))
        self.assertEqual(picked, evaluate.sample_items(items, 4, seed=7))
        self.assertEqual(len(picked), 4)
        self.assertEqual(evaluate.sample_items(items, None, 0), items)
        self.assertEqual(evaluate.sample_items(items, 50, 0), items)
        with self.assertRaises(InputError):
            evaluate.sample_items(items, 0, 0)

    def test_ctrl_c_starts_nothing_new_and_drops_late_results(self):
        release, worked, seen = threading.Event(), [], []

        def work(item):
            worked.append(item)
            if item == "a2":
                raise KeyboardInterrupt
            if item in ("a3", "a4"):
                release.wait(5)  # still in flight when the run returns
            return {"id": item}

        stopped = evaluate.run_groups([["a1", "a2", "a3", "a4"], ["b1"]], work, workers=1, on_result=seen.append)
        self.assertEqual(stopped, evaluate.INTERRUPTED)
        release.set()
        time.sleep(0.2)  # let a call that was in flight finish
        self.assertEqual(seen, [{"id": "a1"}])
        self.assertNotIn("b1", worked)
        self.assertNotIn("a4", worked)  # queued, so cancelled: with one worker, a3 is the most that can be in flight

    def test_group_by_keeps_first_seen_order(self):
        self.assertEqual(evaluate.group_by(["b1", "a1", "b2", "a2"], lambda s: s[0]), [["b1", "b2"], ["a1", "a2"]])

    def test_fingerprints(self):
        self.assertRegex(evaluate.ANSWER_PROMPT, r"^[0-9a-f]{12}$")
        self.assertNotEqual(evaluate.ANSWER_PROMPT, evaluate.CHECK_PROMPT)
        self.assertEqual(evaluate.fingerprint({"a": 1, "b": 2}), evaluate.fingerprint({"b": 2, "a": 1}))

    def test_label_baselines(self):
        base = evaluate.label_baselines(privacy_data().questions)
        self.assertEqual(base["questions"], 4)
        self.assertEqual(base["experts_per_question"], {3: 4})
        self.assertEqual(base["unanswerable_percent"], {"majority": 25.0, "all": 0.0, "any": 75.0})
        self.assertEqual(base["one_expert_found_no_answer"], 2)


if __name__ == "__main__":
    unittest.main()
