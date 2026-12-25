import json
import tempfile
import unittest
from pathlib import Path

from scrutineer import privacyqa, ragtruth
from scrutineer.documents import InputError

TEST_HEADER = ["Folder", "DocID", "QueryID", "SentID", "Split", "Query", "Segment",
               "Ann1", "Ann2", "Ann3", "Ann4", "Ann5", "Ann6", "Any_Relevant"]
R, I, N = "Relevant", "Irrelevant", "None"


def test_rows():
    p1 = ("policies/com.example.app", "P1")
    q1, q2 = ("Q1", "Do you share my data?"), ("Q2", "Can I delete my account?")
    sentences = [("1", "We collect your email."), ("2", 'We share data with "partners".'), ("10", "You can delete your account.")]
    rows = []
    for sid, text in sentences:
        share = R if sid == "2" else I
        rows.append([*p1, *q1[:1], sid, "test", q1[1], text, share, share, I, N, N, N, "True" if sid == "2" else "False"])
        delete = R if sid == "10" else I
        rows.append([*p1, *q2[:1], sid, "test", q2[1], text, delete, delete, delete, N, N, N, "True" if sid == "10" else "False"])
    rows.append(["policies/org.other/", "P2", "Q3", "1", "test", "Do you sell data?", "We don't sell data.", I, I, I, N, N, N, "False"])
    return rows


def tsv(rows, header=TEST_HEADER):
    return "\n".join("\t".join(r) for r in [header, *rows]) + "\n"


class PrivacyQATest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "policy_test_data.csv"

    def tearDown(self):
        self.dir.cleanup()

    def load(self, text, **kwargs):
        self.path.write_text(text, encoding="utf-8")
        return privacyqa.load(self.path, **kwargs)

    def test_rebuilds_policies_and_expert_sets(self):
        data = self.load(tsv(test_rows()))
        self.assertEqual(data.split, "test")
        p1 = data.policies["P1"]
        self.assertEqual(p1.title, "Privacy policy: com.example.app")
        self.assertEqual(p1.ids, ("1", "2", "10"))  # natural order, not 1, 10, 2
        self.assertEqual(p1.sentences[1], 'We share data with "partners".')  # quotes kept as is
        self.assertEqual(data.policies["P2"].title, "Privacy policy: org.other")
        by_id = {q.query_id: q for q in data.questions}
        self.assertEqual(by_id["Q1"].references, (frozenset({"2"}), frozenset({"2"}), frozenset()))
        self.assertEqual(by_id["Q2"].references, (frozenset({"10"}),) * 3)
        self.assertEqual(by_id["Q3"].references, (frozenset(),) * 3)
        self.assertEqual([q.query_id for q in data.questions], ["Q1", "Q2", "Q3"])
        self.assertEqual(data.notes, ())

    def test_bom_and_windows_line_endings(self):
        self.path.write_bytes(b"\xef\xbb\xbf" + tsv(test_rows()).replace("\n", "\r\n").encode())
        self.assertEqual(len(privacyqa.load(self.path).questions), 3)

    def test_train_format(self):
        header = ["Folder", "DocID", "QueryID", "SentID", "Split", "Query", "Segment", "Label"]
        rows = [["f/a", "D", "Q", "1", "train", "Do you track me?", "We use cookies.", "Relevant"],
                ["f/a", "D", "Q", "2", "train", "Do you track me?", "We are a company.", "Irrelevant"]]
        data = self.load(tsv(rows, header))
        self.assertEqual(data.split, "train")
        self.assertEqual(data.questions[0].references, (frozenset({"1"}),))

    def test_bad_rows_stop_the_load_with_line_numbers(self):
        rows = test_rows()
        rows.insert(2, rows[2][:-3])  # a row cut short, on line 4
        with self.assertRaisesRegex(InputError, r"1 row\(s\) has 11 columns instead of 14 \(line 4\)"):
            self.load(tsv(rows))
        data = self.load(tsv(rows), skip_bad_rows=True)
        self.assertEqual(data.skipped_rows, 1)
        self.assertIn("line 4", data.notes[0])

    def test_rows_that_disagree(self):
        cases = {
            "unknown label": lambda rows: rows[0].__setitem__(7, "Maybe"),
            "changed sentence": lambda rows: rows[2].__setitem__(6, "Different text."),
            "changed question": lambda rows: rows[2].__setitem__(5, "Something else?"),
            "bad Any_Relevant": lambda rows: rows[0].__setitem__(13, "perhaps"),
            "missing id": lambda rows: rows[0].__setitem__(3, " "),
            "conflicting repeat": lambda rows: rows.append(rows[0][:7] + [R, I, I, N, N, N, "True"]),
        }
        for name, change in cases.items():
            with self.subTest(name):
                rows = test_rows()
                change(rows)
                with self.assertRaises(InputError):
                    self.load(tsv(rows))

    def test_each_question_has_its_own_copy_of_the_sentence_ids(self):
        # As in the real files: SentID "<QueryID>_<n>", and the same policy text under every question
        header = ["Folder", "DocID", "QueryID", "SentID", "Split", "Query", "Segment", "Label"]
        policy = ["We collect your email.", "We share data with partners.", "You can delete your account."]
        rows = []
        for qid, question, answer in (("Acme _1_0", "Do you share my data?", 1), ("Acme _1_1", "Can I delete it?", 2)):
            for n, segment in enumerate(policy):
                rows.append(["f/acme", "Acme _1", qid, f"{qid}_{n}", "train", question, segment, R if n == answer else I])
        data = self.load(tsv(rows, header))
        self.assertEqual(data.policies["Acme _1"].ids, ("0", "1", "2"))  # built once, not once per question
        self.assertEqual([q.references for q in data.questions], [(frozenset({"1"}),), (frozenset({"2"}),)])
        self.assertEqual(data.notes, ())
        rows[4][6] = "We sell data to partners."  # the second question's copy of sentence 1 says something else
        with self.assertRaisesRegex(InputError, r"different text for a SentID seen before \(line 6\)"):
            self.load(tsv(rows, header))

    def test_sentence_key(self):
        self.assertEqual(privacyqa.sentence_key("Q1", "Q1_3"), "3")
        self.assertEqual(privacyqa.sentence_key("Q1", "Q10_3"), "Q10_3")  # another question's prefix
        self.assertEqual(privacyqa.sentence_key("Q1", "3"), "3")
        for odd in ("Q1_", "Q1_3a", "Q1_\u00b2", "Q1_\u0663"):  # nothing, letters, superscript and Arabic digits
            self.assertEqual(privacyqa.sentence_key("Q1", odd), odd)

    def test_identical_repeats_are_ignored(self):
        rows = test_rows()
        rows.append(list(rows[0]))
        self.assertEqual(len(self.load(tsv(rows)).questions), 3)

    def test_notes_for_questions_that_cannot_be_scored_fully(self):
        rows = test_rows()
        rows.append(["f/x", "P3", "Q9", "1", "test", "Anything?", "Text.", N, N, N, N, N, N, "False"])  # no usable labels
        rows[0][13] = "True"  # Any_Relevant says sentence 1 is relevant, but no expert marked it
        rows.append(["f/y", "P4", "Q8", "1", "test", "Hidden?", "\u200b\u200b", R, R, I, N, N, N, "True"])  # empty sentence
        rows.append(["f/y", "P4", "Q8", "2", "test", "Hidden?", "Visible.", I, I, I, N, N, N, "False"])
        data = self.load(tsv(rows))
        notes = " ".join(data.notes)
        self.assertIn("1 question(s) had no usable labels", notes)
        self.assertIn("Any_Relevant doesn't match", notes)
        self.assertIn("Policy P4: 1 empty sentence(s) left out", notes)
        self.assertIn("evidence in an empty sentence", notes)
        self.assertNotIn("P3", data.policies.keys() - {"P1", "P2", "P3", "P4"})

    def test_files_that_are_not_privacyqa(self):
        with self.assertRaisesRegex(InputError, "empty"):
            self.load("")
        with self.assertRaisesRegex(InputError, "isn't a PrivacyQA file"):
            self.load("a\tb\n1\t2\n")
        with self.assertRaisesRegex(InputError, "neither a Label column"):
            self.load(tsv([], TEST_HEADER[:7]))
        with self.assertRaisesRegex(InputError, "no questions"):
            self.load(tsv([]))
        with self.assertRaisesRegex(InputError, "doesn't exist"):
            privacyqa.load(Path(self.dir.name) / "missing.csv")
        with self.assertRaisesRegex(InputError, "folder"):
            privacyqa.load(self.dir.name)
        self.path.write_bytes(tsv(test_rows()).encode("utf-8").replace(b"partners", b"partn\xe9rs"))
        with self.assertRaisesRegex(InputError, "UTF-8"):
            privacyqa.load(self.path)

    def test_natural_key(self):
        self.assertEqual(sorted(["S10", "S2", "S1", "T1"], key=privacyqa.natural_key), ["S1", "S2", "S10", "T1"])
        self.assertEqual(sorted(["10", "9", "a", "1a"], key=privacyqa.natural_key), ["1a", "9", "10", "a"])


def jsonl(records):
    return "".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in records)


SOURCES = [
    {"source_id": "s1", "task_type": "QA", "source": "MARCO", "prompt": "...",
     "source_info": {"question": "how long to boil eggs",
                     "passages": "passage 1:Boil eggs for 9 minutes.\n\npassage 2:Cool them in ice water."}},
    {"source_id": "s2", "task_type": "Summary", "source_info": "The council approved the budget on Monday. It takes effect in May."},
    {"source_id": 3, "task_type": "Data2txt",
     "source_info": {"name": "Cafe", "hours": {"Monday": "9-5"}, "attributes": {"wifi": True, "parking": None}, "tags": ["coffee", "tea"]}},
]


def response(id_, source_id, text, labels=(), split="test"):
    return {"id": id_, "source_id": source_id, "model": "gen-model", "temperature": 0.7, "labels": list(labels),
            "split": split, "quality": "good", "response": text}


RESPONSES = [
    response("r1", "s1", "Boil them for 9 minutes."),
    response("r2", "s1", "Boil them for 20 minutes.", [{"start": 14, "end": 24, "text": "20 minutes", "label_type": "Evident Conflict"}]),
    response("r3", "s2", "The budget was approved."),
    response(4, "3", "Cafe has wifi.", split="train"),
    response("r5", "s1", "Boil eggs.", split="train"),
]


class RAGTruthTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.responses = Path(self.dir.name) / "response.jsonl"
        self.sources = Path(self.dir.name) / "source_info.jsonl"

    def tearDown(self):
        self.dir.cleanup()

    def load(self, responses=RESPONSES, sources=SOURCES, **kwargs):
        self.responses.write_text(jsonl(responses), encoding="utf-8")
        self.sources.write_text(jsonl(sources), encoding="utf-8")
        return ragtruth.load(self.responses, self.sources, **kwargs)

    def test_qa_test_split_by_default(self):
        data = self.load()
        self.assertEqual([i.id for i in data.items], ["r1", "r2"])
        first, second = data.items
        self.assertEqual(first.question, "how long to boil eggs")
        self.assertEqual([d.title for d in first.documents], ["Passage 1", "Passage 2"])
        self.assertEqual(first.documents[1].sentences, ("Cool them in ice water.",))
        self.assertFalse(first.hallucinated)
        self.assertTrue(second.hallucinated)
        self.assertEqual(second.labels, ((14, 24),))
        self.assertIs(first.documents, second.documents)  # built once per source
        self.assertEqual(data.notes, ())

    def test_other_tasks(self):
        data = self.load(task=None, split=None)
        by_id = {i.id: i for i in data.items}
        self.assertEqual(len(by_id), 5)
        self.assertIsNone(by_id["r3"].question)
        self.assertEqual(by_id["r3"].documents[0].sentences,
                         ("The council approved the budget on Monday.", "It takes effect in May."))
        self.assertEqual(by_id["4"].documents[0].sentences,
                         ("name: Cafe", "hours > Monday: 9-5", "attributes > wifi: true", "attributes > parking: null",
                          "tags: coffee, tea"))
        self.assertEqual([i.id for i in self.load(task="Summary", split=None).items], ["r3"])

    def test_label_spans_outside_the_response(self):
        labels = [{"start": -5, "end": 4}, {"start": 10, "end": 999}, {"start": 5, "end": 2}, {"start": "a", "end": 3},
                  "junk", {"start": True, "end": 3}]
        data = self.load([response("r1", "s1", "Boil them for 9 minutes.", labels)])
        item = data.items[0]
        self.assertEqual(item.labels, ((0, 4), (10, 24)))
        self.assertEqual(item.label_count, 6)
        self.assertTrue(item.hallucinated)
        self.assertIn("6 label span(s)", data.notes[0])

    def test_label_text_that_does_not_match(self):
        data = self.load([response("r1", "s1", "Boil them for 9 minutes.", [{"start": 0, "end": 4, "text": "Fry"}])])
        self.assertIn("doesn't match", data.notes[0])

    def test_bad_lines_stop_the_load_unless_skipped(self):
        bad = [RESPONSES[0], "{not json", "[1, 2]", response("r1", "s1", "again"), response("r9", "nope", "x"),
               {"id": "r8", "source_id": "s1"}]
        with self.assertRaises(InputError) as caught:
            self.load(bad)
        message = str(caught.exception)
        for expected in ["isn't valid JSON", "isn't a JSON object", "repeats an id", "source_id that source_info.jsonl doesn't have",
                         "is missing id, source_id, response or labels"]:
            self.assertIn(expected, message)
        data = self.load(bad, skip_bad=True)
        self.assertEqual([i.id for i in data.items], ["r1"])
        self.assertEqual(len(data.notes), 5)

    def test_bad_sources(self):
        sources = [*SOURCES, {"source_id": "s1", "task_type": "QA"}, {"source_id": "s9", "task_type": "Poetry"},
                   {"source_id": "s4", "task_type": "QA", "source_info": {"question": "q", "passages": 7}}]
        responses = [*RESPONSES, response("r6", "s4", "text")]
        with self.assertRaises(InputError) as caught:
            self.load(responses, sources)
        self.assertIn("repeats a source_id", str(caught.exception))
        self.assertIn("unknown task_type", str(caught.exception))
        self.assertIn("can't use", str(caught.exception))
        self.assertEqual([i.id for i in self.load(responses, sources, skip_bad=True).items], ["r1", "r2"])

    def test_nothing_to_load(self):
        with self.assertRaisesRegex(InputError, "Unknown task"):
            self.load(task="Poetry")
        with self.assertRaisesRegex(InputError, "No responses match"):
            self.load(split="validation")
        with self.assertRaisesRegex(InputError, "doesn't exist"):
            ragtruth.load(Path(self.dir.name) / "nope.jsonl", self.sources)

    def test_split_passages(self):
        self.assertEqual(ragtruth.split_passages("just text"), [("Passages", "just text")])
        self.assertEqual(ragtruth.split_passages("  "), [])
        self.assertEqual(
            ragtruth.split_passages("Intro\npassage 1: one\n\nPASSAGE 10 :ten\n\npassage 3:   \n"),
            [("Passages", "Intro"), ("Passage 1", "one"), ("Passage 10", "ten")],
        )
        # "passage" inside a sentence isn't a header
        self.assertEqual(ragtruth.split_passages("passage 1:The passage 2: was long."),
                         [("Passage 1", "The passage 2: was long.")])


if __name__ == "__main__":
    unittest.main()
