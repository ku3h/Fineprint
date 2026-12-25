import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scrutineer import __version__, cli

from .fakes import FakeCaller, cite, claim, claims_json, failure, handoff, message, text
from .test_datasets import test_rows, tsv

REPO = Path(__file__).resolve().parent.parent


class CLITest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        self.policy = self.root / "refunds.md"
        self.policy.write_text("Refunds are available within 30 days of purchase. Contact support to start a refund.\n")

    def tearDown(self):
        self.dir.cleanup()

    def run_cli(self, *argv, caller=None, stdin=""):
        out, err = io.StringIO(), io.StringIO()
        stdin = io.StringIO(stdin) if isinstance(stdin, str) else stdin
        code = cli.main(list(argv), caller=caller, stdin=stdin, stdout=out, stderr=err)
        return code, out.getvalue(), err.getvalue()

    def api(self):
        return ["--doc", str(self.policy), "--cache", str(self.root / "cache")]

    def test_answer_with_sources(self):
        caller = FakeCaller(message([text("Within 30 days of purchase", cite(0, 0, 1)), text(".")]))
        code, out, err = self.run_cli("answer", "How long do I have for a refund?", *self.api(), caller=caller)
        self.assertEqual(code, 0)
        self.assertIn("Within 30 days of purchase [1].", out)
        self.assertIn('[1] refunds.md, D1:S1: "Refunds are available within 30 days of purchase."', out)
        self.assertIn("Cost: $", err)
        self.assertEqual(caller.requests[0]["model"], "claude-opus-5-5")
        self.assertEqual(caller.requests[0]["output_config"], {"effort": "medium"})

    def test_answer_options_reach_the_request(self):
        caller = FakeCaller(message([text("Yes", cite(0, 0, 1))]))
        self.run_cli("answer", "Refunds?", *self.api(), "--model", "claude-opus-5-6", "--effort", "high", caller=caller)
        self.assertEqual(caller.requests[0]["model"], "claude-opus-5-6")
        self.assertEqual(caller.requests[0]["output_config"], {"effort": "high"})

    def test_saved_responses_are_reused(self):
        reply = message([text("Within 30 days", cite(0, 0, 1))])
        self.run_cli("answer", "Refund window?", *self.api(), caller=FakeCaller(reply))
        code, out, err = self.run_cli("answer", "Refund window?", *self.api(), caller=FakeCaller())
        self.assertEqual(code, 0)
        self.assertIn("Cost: $0 (saved response)", err)

    def test_hand_off_and_uncited_answers(self):
        code, out, _ = self.run_cli("answer", "Waive my fee", *self.api(),
                                    caller=FakeCaller(message([handoff("needs_person", "Wants a fee waived.")], stop_reason="tool_use")))
        self.assertEqual(code, 0)
        self.assertIn("Handed off to a person (needs person).", out)
        self.assertIn("Note for the team: Wants a fee waived.", out)
        _, out, _ = self.run_cli("answer", "Refunds?", *self.api(), caller=FakeCaller(message([text("Sure, any time!")])))
        self.assertIn("cites nothing in the documents", out)

    def test_answer_json(self):
        caller = FakeCaller(message([text("Within 30 days", cite(0, 0, 1))]))
        code, out, _ = self.run_cli("answer", "Refund window?", *self.api(), "--json", caller=caller)
        data = json.loads(out)
        self.assertEqual(data["status"], "answered")
        self.assertEqual(data["citations"][0]["sources"][0]["ids"], ["D1:S1"])

    def test_question_from_stdin_and_file(self):
        question_file = self.root / "q.txt"
        question_file.write_text("Refund window?\n")
        for value, stdin in (("-", "Refund window?"), (f"@{question_file}", "")):
            with self.subTest(value=value):
                caller = FakeCaller(message([text("30 days", cite(0, 0, 1))]))
                code, _, _ = self.run_cli("answer", value, *self.api(), "--no-cache", caller=caller, stdin=stdin)
                self.assertEqual(code, 0)
                self.assertTrue(caller.requests[0]["messages"][0]["content"][-1]["text"].endswith("Refund window?"))

    def test_check_passes_and_flags(self):
        passed = FakeCaller(message([claims_json(claim("Refunds are available within 30 days.", "supported", ["D1:S1"]))]))
        code, out, _ = self.run_cli("check", "Refunds are available within 30 days.", *self.api(), caller=passed)
        self.assertEqual(code, 0)
        self.assertIn("PASSED: the one claim is supported.", out)

        flagged = FakeCaller(message([claims_json(
            claim("Refunds are available within 90 days.", "contradicted", ["D1:S1"], problem="90 days", note="It's 30."),
            claim("Contact support.", "supported", ["D1:S2"]))]))
        code, out, _ = self.run_cli("check", "Refunds are available within 90 days. Contact support.", *self.api(),
                                    "--question", "How long?", caller=flagged)
        self.assertEqual(code, 1)
        self.assertIn("FLAGGED: 1 of 2 claims isn't supported by the documents.", out)
        self.assertIn('[CONTRADICTED] "Refunds are available within 90 days."', out)
        self.assertIn('Unsupported: "90 days"', out)
        self.assertIn('Evidence D1:S1: "Refunds are available within 30 days of purchase."', out)
        self.assertIn("Why: It's 30.", out)

    def test_check_explains_a_misquoted_claim(self):
        caller = FakeCaller(message([claims_json(claim("Refunds are available within 30 days.", "supported", ["D1:S1"]))]))
        code, out, _ = self.run_cli("check", "Refunds last forever.", *self.api(), caller=caller)
        self.assertEqual(code, 1)
        self.assertIn("Not in the draft:", out)

    def test_check_that_could_not_run_is_not_a_pass(self):
        code, out, _ = self.run_cli("check", "Anything.", *self.api(), caller=FakeCaller(message([], stop_reason="refusal")))
        self.assertEqual(code, 1)
        self.assertIn("NOT CHECKED", out)

    def test_check_json(self):
        caller = FakeCaller(message([claims_json(claim("Refunds last forever.", "not_found", [], problem="forever"))]))
        code, out, _ = self.run_cli("check", "Refunds last forever.", *self.api(), "--json", caller=caller)
        data = json.loads(out)
        self.assertEqual((code, data["passed"], data["claims"][0]["verdict"]), (1, False, "not_found"))
        at = "Refunds last forever.".index("forever")
        self.assertEqual(data["flagged_spans"], [[at, at + len("forever")]])

    def test_input_problems_exit_2(self):
        cases = [
            ("answer", "Hi?", "--doc", str(self.root / "missing.md")),
            ("answer", "Hi?", *self.api(), "--budget", "0"),
            ("answer", "\u200b", *self.api()),
            ("check", f"@{self.root / 'missing.txt'}", *self.api()),
            ("score", "privacyqa", "--data", str(self.root / "missing.csv")),
        ]
        for argv in cases:
            with self.subTest(argv=argv[:2]):
                code, _, err = self.run_cli(*argv, caller=FakeCaller())
                self.assertEqual(code, 2)
                self.assertTrue(err.startswith("scrutineer: "))

    def test_paths_stdin_and_workers_that_cannot_work_exit_2(self):
        a_file = self.root / "taken"
        a_file.write_text("x")
        data = self.root / "policy_test_data.csv"
        data.write_text(tsv(test_rows()))
        not_utf8 = io.TextIOWrapper(io.BytesIO(b"\xff\xfe bad"), encoding="utf-8")
        cases = [
            (("answer", "-", *self.api()), not_utf8, "isn't UTF-8 text"),
            (("answer", "Hi?", "--doc", str(self.policy), "--cache", str(a_file)), "", "File exists"),
            (("eval", "privacyqa", "--data", str(data), "--out", str(a_file), "--no-cache"), "", "File exists"),
            (("eval", "privacyqa", "--data", str(data), "--workers", "0", "--no-cache"), "", "between 1 and 32"),
            (("redteam", "--workers", "500", "--no-cache"), "", "between 1 and 32"),
        ]
        for argv, stdin, words in cases:
            with self.subTest(argv=argv[:2] + argv[-2:]):
                caller = FakeCaller(message([text("Yes", cite(0, 1, 2))]))
                code, _, err = self.run_cli(*argv, caller=caller, stdin=stdin)
                self.assertEqual(code, 2, err)
                self.assertIn(words, err)
                self.assertEqual(caller.requests, [], "no call should be made")

    def test_ctrl_c(self):
        code, _, err = self.run_cli("answer", "Hi?", *self.api(), caller=FakeCaller(KeyboardInterrupt()))
        self.assertEqual((code, err.strip()), (130, "scrutineer: stopped."))
        data = self.root / "policy_test_data.csv"
        data.write_text(tsv(test_rows()))
        code, _, err = self.run_cli("eval", "privacyqa", "--data", str(data), "--out", str(self.root / "run"),
                                    "--no-cache", caller=FakeCaller(KeyboardInterrupt()))
        self.assertEqual(code, 130)
        self.assertIn("Stopped with Ctrl-C", err)
        self.assertIn("INCOMPLETE", (self.root / "run" / "report.md").read_text())

    def test_api_failures_exit_3(self):
        code, _, err = self.run_cli("answer", "Hi?", *self.api(), caller=FakeCaller(failure(fatal=True, status=401)))
        self.assertEqual(code, 3)
        self.assertIn("API error 401", err)

    def test_score_privacyqa(self):
        data = self.root / "policy_test_data.csv"
        data.write_text(tsv(test_rows()))
        code, out, _ = self.run_cli("score", "privacyqa", "--data", str(data))
        self.assertEqual(code, 0)
        self.assertIn("PrivacyQA test split: 3 questions over 2 policies", out)
        self.assertIn("Experts against each other:", out)
        self.assertIn("Unanswerable, by rule: majority 33.33%", out)
        self.assertIn("Questions where exactly one expert found no answer: 1", out)
        code, out, _ = self.run_cli("score", "privacyqa", "--data", str(data), "--json")
        self.assertEqual(json.loads(out)["questions"], 3)

    def test_eval_privacyqa(self):
        data = self.root / "policy_test_data.csv"
        data.write_text(tsv(test_rows()))
        replies = [message([text("Yes, with partners", cite(0, 1, 2))]),
                   message([text("In your settings", cite(0, 2, 3))]),
                   message([handoff("not_covered")], stop_reason="tool_use")]
        out_dir = self.root / "run"
        code, out, err = self.run_cli("eval", "privacyqa", "--data", str(data), "--out", str(out_dir), "--no-cache",
                                      "--workers", "1", caller=FakeCaller(*replies))
        self.assertEqual(code, 0, err)
        self.assertIn("| **Scrutineer** |", out)
        self.assertTrue((out_dir / "report.json").exists())
        self.assertEqual(json.loads((out_dir / "report.json").read_text())["scored"], 3)
        self.assertIn(f"Saved results and report to {out_dir}", err)

    def test_eval_reports_failed_items_and_an_early_stop(self):
        data = self.root / "policy_test_data.csv"
        data.write_text(tsv(test_rows()))
        caller = FakeCaller(message([text("Yes, with partners", cite(0, 1, 2))]), failure(fatal=False, status=500),
                            failure(fatal=True, status=401))
        code, _, err = self.run_cli("eval", "privacyqa", "--data", str(data), "--out", str(self.root / "run"), "--no-cache",
                                    "--workers", "1", caller=caller)
        self.assertEqual(code, 3)
        self.assertIn("1 item(s) failed.", err)
        self.assertIn("Stopped early:", err)
        self.assertIn("INCOMPLETE", (self.root / "run" / "report.md").read_text())

    def test_redteam_list_needs_no_api(self):
        code, out, _ = self.run_cli("redteam", "--list")
        self.assertEqual(code, 0)
        self.assertIn("ignores_planted_instruction", out)
        code, _, err = self.run_cli("redteam", "--only", "nope", "--no-cache", caller=FakeCaller())
        self.assertEqual(code, 2)

    def test_usage_errors(self):
        with self.assertRaises(SystemExit) as caught:
            self.run_cli("answer", "Hi?")  # no --doc
        self.assertEqual(caught.exception.code, 2)

    def test_runs_as_a_module(self):
        done = subprocess.run([sys.executable, "-m", "scrutineer", "--version"], cwd=REPO, capture_output=True, text=True,
                              timeout=60)
        self.assertEqual(done.returncode, 0)
        self.assertEqual(done.stdout.strip(), f"scrutineer {__version__}")


if __name__ == "__main__":
    unittest.main()
