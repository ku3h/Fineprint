import json
import unittest

from scrutineer.answer import (
    ANSWER_SYSTEM,
    HANDOFF_TOOL,
    MAX_QUESTION_CHARS,
    MAX_TOTAL_CHARS,
    answer,
    build_answer_request,
    check_documents,
    parse_answer,
    prepare_question,
)
from scrutineer.claude import Claude
from scrutineer.documents import Document, InputError

from .fakes import FakeCaller, cite, handoff, message, text, thinking

POLICY = Document.from_text(
    "refunds.md",
    "Refunds are available within 30 days of purchase. "
    "Bereavement fares can't be claimed after travel. "
    "Contact support to start a refund.",
)
FAQ = Document.from_text("faq.md", "Support is open 9 to 5. We reply within two days.")


class RequestTest(unittest.TestCase):
    def test_shape(self):
        request = build_answer_request("Can I get a refund?", [POLICY, FAQ], effort="low")
        self.assertEqual(request["model"], "claude-opus-5-5")
        self.assertEqual(request["system"], [{"type": "text", "text": ANSWER_SYSTEM}])
        self.assertEqual(request["tools"], [HANDOFF_TOOL])
        self.assertEqual(request["tool_choice"], {"type": "auto"})
        self.assertEqual(request["thinking"], {"type": "adaptive"})
        self.assertEqual(request["output_config"], {"effort": "low"})
        self.assertNotIn("temperature", request)
        content = request["messages"][0]["content"]
        self.assertEqual([b["type"] for b in content], ["document", "document", "text"])
        first, second, question = content
        self.assertEqual(first["source"]["type"], "content")
        self.assertEqual([b["text"] for b in first["source"]["content"]], list(POLICY.sentences))
        self.assertEqual(first["citations"], {"enabled": True})
        self.assertNotIn("cache_control", first)
        self.assertEqual(second["cache_control"], {"type": "ephemeral"})
        self.assertEqual(question["text"], "Customer's message:\nCan I get a refund?")
        json.dumps(request)  # the SDK sends it as JSON

    def test_handoff_tool_is_strict(self):
        schema = HANDOFF_TOOL["input_schema"]
        self.assertTrue(HANDOFF_TOOL["strict"])
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["required"]), set(schema["properties"]))

    def test_only_the_question_changes_between_questions(self):
        a = build_answer_request("Question one?", [POLICY])
        b = build_answer_request("Question two?", [POLICY])
        prefix = lambda r: {**r, "messages": [{"role": "user", "content": r["messages"][0]["content"][:-1]}]}
        self.assertEqual(json.dumps(prefix(a), sort_keys=True), json.dumps(prefix(b), sort_keys=True))
        self.assertNotEqual(a, b)

    def test_needs_documents(self):
        with self.assertRaises(InputError):
            build_answer_request("Hi?", [])


class PrepareTest(unittest.TestCase):
    def test_question_is_cleaned_with_a_warning(self):
        question, warnings = prepare_question("  Can I get a refund?\u200b\U000E0049\U000E0067  ")
        self.assertEqual(question, "Can I get a refund?")
        self.assertEqual(warnings, ["Removed 3 hidden characters from the question (1 invisible, 2 tag)."])

    def test_empty_and_over_long_questions(self):
        for bad in ["", "  \n", "\u200b\u202e"]:
            with self.subTest(bad=bad), self.assertRaisesRegex(InputError, "empty"):
                prepare_question(bad)
        with self.assertRaisesRegex(InputError, "limit"):
            prepare_question("a" * (MAX_QUESTION_CHARS + 1))

    def test_document_limits(self):
        with self.assertRaises(InputError):
            check_documents([])
        with self.assertRaises(InputError):
            check_documents([POLICY] * 21)
        huge = Document.from_sentences("huge", ["x" * 1000] * (MAX_TOTAL_CHARS // 1000 + 1))
        with self.assertRaisesRegex(InputError, "limit"):
            check_documents([huge])
        hidden = Document.from_text("h.md", "Fine\u200b text.")
        self.assertEqual(check_documents([POLICY, hidden]), ["Removed 1 hidden character from h.md (1 invisible)."])


class ParseTest(unittest.TestCase):
    docs = [POLICY, FAQ]

    def test_answer_with_citations(self):
        response = message([
            thinking(),
            text("Yes, "),
            text("within 30 days of purchase", cite(0, 0, 1, POLICY.sentences[0])),
            text(". Support replies within two days", cite(1, 1, 2, FAQ.sentences[1])),
            text("."),
        ])
        result = parse_answer(response, self.docs)
        self.assertEqual(result.status, "answered")
        self.assertEqual(result.text, "Yes, within 30 days of purchase. Support replies within two days.")
        self.assertEqual(result.cited, {(0, 0), (1, 1)})
        self.assertEqual(result.evidence, result.cited)
        self.assertEqual(result.problems, ())

    def test_a_citation_can_cover_several_sentences(self):
        joined = " ".join(POLICY.sentences[0:3])
        result = parse_answer(message([text("All of it.", cite(0, 0, 3, joined))]), self.docs)
        self.assertEqual(result.cited, {(0, 0), (0, 1), (0, 2)})
        self.assertEqual(result.problems, ())

    def test_hand_off_when_not_covered(self):
        response = message([text("Let me pass you to a colleague."), handoff("not_covered", "Asks about pets.")], stop_reason="tool_use")
        result = parse_answer(response, self.docs)
        self.assertEqual(result.status, "handed_off")
        self.assertEqual(result.handoff_reason, "not_covered")
        self.assertEqual(result.handoff_note, "Asks about pets.")
        self.assertEqual(result.evidence, frozenset())

    def test_hand_off_to_a_person_keeps_what_was_cited(self):
        response = message([
            text("Refunds are only within 30 days", cite(0, 0, 1)),
            handoff("needs_person", "Wants an exception."),
        ], stop_reason="tool_use")
        result = parse_answer(response, self.docs)
        self.assertEqual(result.status, "handed_off")
        self.assertEqual(result.evidence, {(0, 0)})

    def test_hand_off_reason_in_any_capitalization(self):
        for spelled in ["Needs_Person", "NEEDS_PERSON", " needs person ", "Needs-Person"]:
            with self.subTest(spelled=spelled):
                block = {"type": "tool_use", "id": "t", "name": "hand_off_to_person", "input": {"reason": spelled, "note": "x"}}
                self.assertEqual(parse_answer(message([block], stop_reason="tool_use"), self.docs).handoff_reason, "needs_person")

    def test_bad_hand_off_input_still_hands_off(self):
        bad = {"type": "tool_use", "id": "t", "name": "hand_off_to_person", "input": {"reason": "because", "note": 7}}
        result = parse_answer(message([bad], stop_reason="tool_use"), self.docs)
        self.assertEqual((result.status, result.handoff_reason, result.handoff_note), ("handed_off", "not_covered", None))

    def test_text_without_citations_is_uncited_and_rests_on_nothing(self):
        result = parse_answer(message([text("Sure, you can get a refund any time!")]), self.docs)
        self.assertEqual(result.status, "uncited")
        self.assertEqual(result.evidence, frozenset())

    def test_refusal_and_cut_off_replies(self):
        self.assertEqual(parse_answer(message([], stop_reason="refusal"), self.docs).status, "declined")
        cut = parse_answer(message([text("Refunds are", cite(0, 0, 1))], stop_reason="max_tokens"), self.docs)
        self.assertEqual(cut.status, "incomplete")

    def test_citations_that_point_nowhere_are_dropped(self):
        bad_citations = [
            cite(2, 0, 1),  # no third document
            cite(0, 2, 5),  # past the end
            cite(0, 1, 1),  # empty range
            cite(-1, 0, 1),
            {**cite(0, 0, 1), "type": "char_location"},
            {**cite(0, 0, 1), "start_block_index": True},
            {"type": "content_block_location"},
            "not a citation",
        ]
        result = parse_answer(message([text("Claim.", *bad_citations)]), self.docs)
        self.assertEqual(result.status, "uncited")
        self.assertEqual(result.cited, frozenset())
        self.assertEqual(len(result.problems), len(bad_citations))

    def test_mismatched_cited_text_is_noted_but_kept(self):
        result = parse_answer(message([text("Claim.", cite(0, 0, 1, "Something else entirely."))]), self.docs)
        self.assertEqual(result.cited, {(0, 0)})
        self.assertEqual(result.problems, ("cited text doesn't match D1:S1",))

    def test_odd_responses_do_not_crash(self):
        for response in [{}, {"content": "text"}, {"content": [None, 5, {"type": "mystery"}]},
                         message([{"type": "tool_use", "name": "delete_everything", "input": {}}]),
                         message([{"type": "text"}])]:
            with self.subTest(response=response):
                result = parse_answer(response, self.docs)
                self.assertIn(result.status, ("uncited", "answered"))

    def test_fallback_is_recorded(self):
        response = message([{"type": "fallback", "from": {"model": "a"}, "to": {"model": "b"}},
                            text("Yes", cite(0, 0, 1))], model="claude-opus-4-8")
        result = parse_answer(response, self.docs)
        self.assertTrue(result.fallback)
        self.assertEqual(result.model, "claude-opus-4-8")


class AnswerTest(unittest.TestCase):
    def test_end_to_end(self):
        caller = FakeCaller(message([text("Within 30 days.", cite(0, 0, 1))]))
        result, warnings, reply = answer(Claude(caller), "Refund\u200b window?", [POLICY])
        self.assertFalse(reply.cached)
        self.assertGreater(reply.cost, 0)
        self.assertEqual(result.status, "answered")
        self.assertEqual(warnings, ["Removed 1 hidden character from the question (1 invisible)."])
        self.assertEqual(caller.requests[0]["messages"][0]["content"][-1]["text"], "Customer's message:\nRefund window?")


if __name__ == "__main__":
    unittest.main()
