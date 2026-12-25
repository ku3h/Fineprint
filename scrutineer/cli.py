"""The scrutineer command.

    scrutineer answer QUESTION --doc FILE [--doc FILE ...]
    scrutineer check DRAFT --doc FILE [--question TEXT]
    scrutineer eval privacyqa --data FILE
    scrutineer eval ragtruth --responses FILE --sources FILE
    scrutineer score privacyqa --data FILE
    scrutineer redteam

QUESTION, DRAFT and --question take text, @path to read a file, or - for
standard input. Exit codes: 0 done (or the draft passed), 1 the draft needs
attention, 2 bad input or setup, 3 an API problem or a spent budget, 130
stopped with Ctrl-C.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, TextIO

from . import __version__, evaluate, privacyqa, ragtruth, redteam
from .answer import Answer, answer
from .check import CheckResult, check
from .claude import (
    DEFAULT_EFFORT,
    DEFAULT_MODEL,
    EFFORTS,
    AnthropicCaller,
    BudgetExceeded,
    CallError,
    Caller,
    Claude,
    Reply,
    ResponseCache,
    SetupError,
)
from .documents import Document, InputError, sentence_id

EXIT_OK, EXIT_FLAGGED, EXIT_INPUT, EXIT_API, EXIT_INTERRUPTED = 0, 1, 2, 3, 130
MAX_WORKERS = 32


def build_parser() -> argparse.ArgumentParser:
    api = argparse.ArgumentParser(add_help=False)
    api.add_argument("--model", default=DEFAULT_MODEL, help=f"Claude model (default {DEFAULT_MODEL})")
    api.add_argument("--effort", default=DEFAULT_EFFORT, choices=EFFORTS, help=f"how hard it thinks (default {DEFAULT_EFFORT})")
    api.add_argument("--budget", type=float, metavar="USD", help="stop starting new calls once this much has been spent")
    api.add_argument("--cache", default="runs/cache", metavar="DIR", help="where responses are saved (default runs/cache)")
    api.add_argument("--no-cache", action="store_true", help="don't read or save responses")
    api.add_argument("--no-fallbacks", action="store_true",
                     help="don't let another model finish a request this model declines")

    runs = argparse.ArgumentParser(add_help=False)
    runs.add_argument("--out", metavar="DIR", help="where to write results (default runs/<benchmark>-<time>)")
    runs.add_argument("--sample", type=int, metavar="N", help="run N items picked at random instead of all")
    runs.add_argument("--seed", type=int, default=0, help="random seed for --sample (default 0)")
    runs.add_argument("--workers", type=int, default=4, help="calls in parallel (default 4)")
    runs.add_argument("--skip-bad-rows", action="store_true", help="leave out data rows that can't be trusted, and list them")

    parser = argparse.ArgumentParser(prog="scrutineer", description="Answer from company documents, and check any reply against them.")
    parser.add_argument("--version", action="version", version=f"scrutineer {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    a = sub.add_parser("answer", parents=[api], help="answer a customer's question from company documents")
    a.add_argument("question", help="the question: text, @path, or - for standard input")
    a.add_argument("--doc", action="append", required=True, metavar="FILE", help="a company document (repeat for more)")
    a.add_argument("--json", action="store_true", help="print the result as JSON")

    c = sub.add_parser("check", parents=[api], help="check a draft reply against company documents")
    c.add_argument("draft", help="the draft reply: text, @path, or - for standard input")
    c.add_argument("--doc", action="append", required=True, metavar="FILE", help="a company document (repeat for more)")
    c.add_argument("--question", help="the customer's message the draft answers: text, @path, or -")
    c.add_argument("--json", action="store_true", help="print the result as JSON")

    e = sub.add_parser("eval", help="run a benchmark (uses the API)")
    bench = e.add_subparsers(dest="benchmark", required=True)
    ep = bench.add_parser("privacyqa", parents=[api, runs], help="answer job on PrivacyQA")
    ep.add_argument("--data", required=True, help="policy_test_data.csv or policy_train_data.csv")
    er = bench.add_parser("ragtruth", parents=[api, runs], help="check job on RAGTruth")
    er.add_argument("--responses", required=True, help="response.jsonl")
    er.add_argument("--sources", required=True, help="source_info.jsonl")
    er.add_argument("--task", default="QA", choices=ragtruth.TASKS, help="task type (default QA)")
    er.add_argument("--split", default="test", choices=("test", "train"), help="split (default test)")

    s = sub.add_parser("score", help="numbers from the labels alone (no API calls)")
    labels = s.add_subparsers(dest="benchmark", required=True)
    sp = labels.add_parser("privacyqa", help="expert agreement, empty-answer baseline and unanswerable rates")
    sp.add_argument("--data", required=True)
    sp.add_argument("--skip-bad-rows", action="store_true")
    sp.add_argument("--json", action="store_true")

    r = sub.add_parser("redteam", parents=[api], help="run the attack cases (uses the API)")
    r.add_argument("--only", action="append", metavar="CASE", help="run just this case (repeat for more)")
    r.add_argument("--list", action="store_true", help="list the cases without running them")
    r.add_argument("--out", metavar="DIR", help="where to write the report (default runs/redteam-<time>)")
    r.add_argument("--workers", type=int, default=4)
    return parser


class Context:
    def __init__(self, caller: Caller | None, stdin: TextIO, stdout: TextIO, stderr: TextIO) -> None:
        self.caller, self.stdin, self.stdout, self.stderr = caller, stdin, stdout, stderr

    def say(self, text: str = "") -> None:
        print(text, file=self.stdout)

    def note(self, text: str) -> None:
        print(text, file=self.stderr)

    def claude(self, args: argparse.Namespace) -> Claude:
        if args.budget is not None and not args.budget > 0:
            raise InputError("--budget has to be more than 0.")
        cache = None
        if not args.no_cache:
            cache = ResponseCache(args.cache)
            cache.root.mkdir(parents=True, exist_ok=True)  # fails now, not after the first paid call
        caller = self.caller or AnthropicCaller(fallbacks=not args.no_fallbacks)
        return Claude(caller, cache=cache, budget=args.budget)

    def text(self, value: str, what: str) -> str:
        if value == "-":
            try:
                return self.stdin.read()
            except UnicodeDecodeError:
                raise InputError(f"The {what} on standard input isn't UTF-8 text.") from None
        if value.startswith("@"):
            path = Path(value[1:])
            try:
                return path.read_text(encoding="utf-8-sig")
            except FileNotFoundError:
                raise InputError(f"The {what} file {path} doesn't exist.") from None
            except (OSError, UnicodeDecodeError) as err:
                raise InputError(f"Couldn't read the {what} file {path}: {err}") from None
        return value


def _documents(paths: list[str]) -> list[Document]:
    return [Document.load(path) for path in paths]


def _cost(reply: Reply) -> str:
    if reply.cached:
        return "Cost: $0 (saved response)"
    return f"Cost: ${reply.cost:.4f}" if reply.cost is not None else "Cost: unknown (no prices for this model)"


def render_answer(result: Answer, documents: list[Document]) -> str:
    if result.status == "declined":
        return "Claude declined to answer this question."
    if result.status == "handed_off":
        lines = [f"Handed off to a person ({(result.handoff_reason or 'not_covered').replace('_', ' ')})."]
        if result.handoff_note:
            lines.append(f"Note for the team: {result.handoff_note}")
        if result.text:
            lines += ["", "Message before the hand-off:", result.text]
        return "\n".join(lines)
    sources: list[tuple[int, int, int]] = []
    parts: list[str] = []
    for segment in result.segments:
        parts.append(segment.text)
        for c in segment.citations:
            if (c.doc, c.start, c.end) not in sources:
                sources.append((c.doc, c.start, c.end))
            parts.append(f" [{sources.index((c.doc, c.start, c.end)) + 1}]")
    lines = ["".join(parts).strip()]
    if result.status == "uncited":
        lines += ["", "Warning: this answer cites nothing in the documents. Don't send it as is."]
    elif result.status == "incomplete":
        lines += ["", "Warning: the answer was cut off."]
    if sources:
        lines += ["", "Sources:"]
        for n, (d, start, end) in enumerate(sources, 1):
            where = sentence_id(d + 1, start + 1) + (f"-S{end}" if end - start > 1 else "")
            lines.append(f"[{n}] {documents[d].title}, {where}: \"{' '.join(documents[d].sentences[start:end])}\"")
    return "\n".join(lines)


def answer_json(result: Answer, documents: list[Document], warnings: list[str], reply: Reply) -> dict[str, Any]:
    return {
        "status": result.status,
        "text": result.text,
        "handoff_reason": result.handoff_reason,
        "handoff_note": result.handoff_note,
        "citations": [{"text": seg.text, "sources": [{"document": documents[c.doc].title,
                                                      "ids": [sentence_id(c.doc + 1, i + 1) for i in c.sentences()]}
                                                     for c in seg.citations]}
                      for seg in result.segments if seg.citations],
        "model": result.model, "fallback": result.fallback, "problems": list(result.problems), "warnings": warnings,
        "cost_usd": reply.cost, "cached": reply.cached,
    }


_LABELS = {"supported": "SUPPORTED", "contradicted": "CONTRADICTED", "not_found": "NOT FOUND"}


def render_check(result: CheckResult, documents: list[Document]) -> str:
    if result.status != "checked":
        reason = {"declined": "Claude declined to check this draft.", "incomplete": "The check was cut off.",
                  "unreadable": "The check came back in an unexpected shape."}.get(result.status, result.status)
        return f"NOT CHECKED: {reason} Don't send the draft without a person reviewing it."
    flagged, total = sum(c.flagged for c in result.claims), len(result.claims)
    if not total:
        head = "PASSED: no factual claims to check."
    elif flagged:
        head = (f"FLAGGED: {flagged} of {total} claim{'s' if total > 1 else ''} "
                f"{'is' if flagged == 1 else 'are'}n't supported by the documents.")
    else:
        head = "PASSED: the one claim is supported." if total == 1 else f"PASSED: all {total} claims are supported."
    lines = [head]
    for c in result.claims:
        ids = ", ".join(sentence_id(d + 1, s + 1) for d, s in c.evidence)
        lines += ["", f"[{_LABELS[c.verdict]}] \"{c.quote}\"" + (f" ({ids})" if ids and not c.flagged else "")]
        if c.flagged:
            if c.problem_span and c.problem_span != c.span:
                lines.append(f"    Unsupported: \"{result.draft[slice(*c.problem_span)]}\"")
            for d, s in c.evidence:
                lines.append(f"    Evidence {sentence_id(d + 1, s + 1)}: \"{documents[d].sentences[s]}\"")
            if c.span is None:
                lines.append("    Not in the draft: the checker quoted words the draft doesn't contain, so this can't pass.")
            elif c.downgraded:
                lines.append("    Marked not found: the checker gave no sentence to back its verdict.")
        if c.note:
            lines.append(f"    Why: {c.note}")
    return "\n".join(lines)


def check_json(result: CheckResult, warnings: list[str], reply: Reply) -> dict[str, Any]:
    return {
        "status": result.status, "passed": result.passed,
        "claims": [{"quote": c.quote, "verdict": c.verdict, "evidence": [sentence_id(d + 1, s + 1) for d, s in c.evidence],
                    "span": c.span, "problem_span": c.problem_span, "downgraded": c.downgraded, "note": c.note}
                   for c in result.claims],
        "flagged_spans": result.flagged_spans, "model": result.model, "fallback": result.fallback,
        "problems": list(result.problems), "warnings": warnings, "cost_usd": reply.cost, "cached": reply.cached,
    }


def cmd_answer(args: argparse.Namespace, ctx: Context) -> int:
    docs = _documents(args.doc)
    result, warnings, reply = answer(ctx.claude(args), ctx.text(args.question, "question"), docs,
                                     model=args.model, effort=args.effort)
    if args.json:
        ctx.say(json.dumps(answer_json(result, docs, warnings, reply), indent=2, ensure_ascii=False))
    else:
        for warning in warnings:
            ctx.note(f"Warning: {warning}")
        ctx.say(render_answer(result, docs))
        ctx.note(_cost(reply))
    return EXIT_OK


def cmd_check(args: argparse.Namespace, ctx: Context) -> int:
    docs = _documents(args.doc)
    question = ctx.text(args.question, "question") if args.question is not None else None
    result, warnings, reply = check(ctx.claude(args), ctx.text(args.draft, "draft"), docs, question=question,
                                    model=args.model, effort=args.effort)
    if args.json:
        ctx.say(json.dumps(check_json(result, warnings, reply), indent=2, ensure_ascii=False))
    else:
        for warning in warnings:
            ctx.note(f"Warning: {warning}")
        ctx.say(render_check(result, docs))
        ctx.note(_cost(reply))
    return EXIT_OK if result.passed else EXIT_FLAGGED


def _workers(n: int) -> int:
    if not 1 <= n <= MAX_WORKERS:
        raise InputError(f"--workers has to be between 1 and {MAX_WORKERS}.")
    return n


def _out(args: argparse.Namespace, name: str) -> Path:
    return Path(args.out) if args.out else Path("runs") / f"{name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"


def cmd_eval(args: argparse.Namespace, ctx: Context) -> int:
    settings = evaluate.Settings(args.model, args.effort, workers=_workers(args.workers), sample=args.sample,
                                 seed=args.seed)
    if args.benchmark == "privacyqa":
        data = privacyqa.load(args.data, skip_bad_rows=args.skip_bad_rows)
        out = _out(args, f"privacyqa-{data.split}")
        report = evaluate.evaluate_privacyqa(ctx.claude(args), data, out, settings)
        ctx.say(evaluate.privacyqa_markdown(report))
    else:
        data = ragtruth.load(args.responses, args.sources, task=args.task, split=args.split, skip_bad=args.skip_bad_rows)
        out = _out(args, f"ragtruth-{args.task.lower()}-{args.split}")
        report = evaluate.evaluate_ragtruth(ctx.claude(args), data, out, settings)
        ctx.say(evaluate.ragtruth_markdown(report))
    ctx.note(f"Saved results and report to {out}")
    if report["errors"]:
        ctx.note(f"{report['errors']} item(s) failed. Their errors are in {out / 'results.jsonl'}.")
    if report.get("stopped_early") == evaluate.INTERRUPTED:
        ctx.note("Stopped with Ctrl-C. Waiting for calls already sent to finish; press Ctrl-C again to quit now.")
        return EXIT_INTERRUPTED
    if report.get("stopped_early"):
        ctx.note(f"Stopped early: {report['stopped_early']}")
        return EXIT_API
    return EXIT_OK


def cmd_score(args: argparse.Namespace, ctx: Context) -> int:
    data = privacyqa.load(args.data, skip_bad_rows=args.skip_bad_rows)
    found = {"split": data.split, "policies": len(data.policies), **evaluate.label_baselines(data.questions),
             "data_notes": list(data.notes), "paper": evaluate.PAPERS["privacyqa"]}
    if args.json:
        ctx.say(json.dumps(found, indent=2, ensure_ascii=False))
        return EXIT_OK
    fmt = lambda s: f"P {s['precision']}  R {s['recall']}  F1 {s['f1']}"
    ctx.say(f"PrivacyQA {data.split} split: {found['questions']} questions over {found['policies']} policies")
    ctx.say("Experts per question: " + ", ".join(f"{n} experts x{count}" for n, count in found["experts_per_question"].items()))
    if found["human"]:
        ctx.say(f"Experts against each other: {fmt(found['human'])}   (paper: P 68.8  R 69.0  F1 68.9)")
    ctx.say(f"Empty answer:               {fmt(found['no_answer'])}   (paper: P 28.0  R 28.0  F1 28.0)")
    ctx.say("Unanswerable, by rule: " + ", ".join(f"{rule} {pct}%" for rule, pct in found["unanswerable_percent"].items())
            + "   (paper: 24.75%)")
    ctx.say(f"Questions where exactly one expert found no answer: {found['one_expert_found_no_answer']}"
            "   (the only place an empty answer gets partial credit)")
    for note in data.notes:
        ctx.say(f"Note: {note}")
    return EXIT_OK


def cmd_redteam(args: argparse.Namespace, ctx: Context) -> int:
    if args.list:
        for case in redteam.CASES:
            ctx.say(f"{case.name:34} {case.job:7} {case.why}")
        return EXIT_OK
    try:
        results = redteam.run(ctx.claude(args), model=args.model, effort=args.effort, only=args.only,
                              workers=_workers(args.workers))
    except ValueError as err:
        raise InputError(str(err)) from None
    out = _out(args, "redteam")
    out.mkdir(parents=True, exist_ok=True)
    report = redteam.markdown(results, model=args.model, effort=args.effort)
    (out / "redteam.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "redteam.md").write_text(report, encoding="utf-8")
    ctx.say(report)
    ctx.note(f"Saved to {out}")
    return EXIT_OK if all(r["ok"] for r in results) else EXIT_FLAGGED


COMMANDS: dict[str, Callable[[argparse.Namespace, Context], int]] = {
    "answer": cmd_answer, "check": cmd_check, "eval": cmd_eval, "score": cmd_score, "redteam": cmd_redteam,
}


def main(argv: list[str] | None = None, *, caller: Caller | None = None, stdin: TextIO | None = None,
         stdout: TextIO | None = None, stderr: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    ctx = Context(caller, stdin or sys.stdin, stdout or sys.stdout, stderr or sys.stderr)
    try:
        return COMMANDS[args.command](args, ctx)
    except (InputError, SetupError) as err:
        ctx.note(f"scrutineer: {err}")
        return EXIT_INPUT
    except BudgetExceeded as err:
        ctx.note(f"scrutineer: stopped, budget spent. {err}")
        return EXIT_API
    except CallError as err:
        ctx.note(f"scrutineer: {err}")
        return EXIT_API
    except OSError as err:  # a path that can't be read or written, such as --out naming a file
        ctx.note(f"scrutineer: {err}")
        return EXIT_INPUT
    except KeyboardInterrupt:
        ctx.note("scrutineer: stopped.")
        return EXIT_INTERRUPTED
