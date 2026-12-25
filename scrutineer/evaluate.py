"""Run Scrutineer over a benchmark, then save every result and a report.

Each run writes into its own folder:
- results.jsonl, one line per item, written as items finish;
- report.json, with the scores, counts and cost;
- report.md, the same for people.

Responses are saved by the Claude layer, so re-running a stopped run pays
only for the items that hadn't finished.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import random
import statistics
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Hashable, Sequence, TypeVar

from . import __version__, metrics, privacyqa, ragtruth
from .answer import ANSWER_SYSTEM, HANDOFF_TOOL, answer
from .check import CHECK_SCHEMA, CHECK_SYSTEM, check
from .claude import BudgetExceeded, CallError, Claude
from .documents import InputError, sentence_id

T = TypeVar("T")

PAPERS: dict[str, dict[str, Any]] = {
    "privacyqa": {
        "source": "Ravichander et al., EMNLP 2019 (aclanthology.org/D19-1500), Table 6: test set, precision/recall/F1",
        "rows": {
            "No answer": [28.0, 28.0, 28.0],
            "Word count (-2)": [24.0, 16.4, 19.4],
            "BERT": [44.2, 34.8, 39.0],
            "BERT + unanswerable": [44.3, 36.1, 39.8],
            "Human": [68.8, 69.0, 68.9],
        },
        "note": ("Rescored from the released test file, the human row comes out the same. The empty answer comes out at "
                 "24.75, not 28.0: it only earns partial credit on a question where exactly one expert found no answer, "
                 "and the released file has none."),
    },
    "ragtruth": {
        "source": "Niu et al., RAGTruth, ACL 2024 (aclanthology.org/2024.acl-long.585): question answering, test set, precision/recall/F1",
        "response_level": {"GPT-4-turbo, prompted": [33.2, 90.6, 45.6], "Llama-2-13B, fine-tuned": [61.6, 76.3, 68.2]},
        "span_level": {"GPT-4-turbo, prompted": [23.7, 52.0, 32.6], "Llama-2-13B, fine-tuned": [55.8, 60.8, 58.2]},
    },
}


@dataclass(frozen=True)
class Settings:
    model: str
    effort: str
    workers: int = 4
    sample: int | None = None
    seed: int = 0


def fingerprint(*parts: Any) -> str:
    """A short hash of the prompts and schemas, so a report says exactly which version it scored."""
    canonical = json.dumps(parts, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


ANSWER_PROMPT = fingerprint(ANSWER_SYSTEM, HANDOFF_TOOL)
CHECK_PROMPT = fingerprint(CHECK_SYSTEM, CHECK_SCHEMA)


def sample_items(items: Sequence[T], n: int | None, seed: int) -> list[T]:
    """n items picked at random with a fixed seed, kept in their original order. None keeps all."""
    if n is None or n >= len(items):
        return list(items)
    if n < 1:
        raise InputError("The sample size has to be at least 1.")
    keep = sorted(random.Random(seed).sample(range(len(items)), n))
    return [items[i] for i in keep]


def group_by(items: Sequence[T], key: Callable[[T], Hashable]) -> list[list[T]]:
    groups: dict[Hashable, list[T]] = {}
    for item in items:
        groups.setdefault(key(item), []).append(item)
    return list(groups.values())


def to_original(cleaned: str, original: str) -> Callable[[int], int]:
    """Map character offsets in the cleaned draft back to the original text."""
    lead = len(original) - len(original.lstrip())
    if original.strip() == cleaned:
        return lambda i: i + lead
    blocks = difflib.SequenceMatcher(None, cleaned, original, autojunk=False).get_matching_blocks()

    def convert(i: int) -> int:
        for a, b, size in blocks:
            if a <= i < a + size:
                return b + i - a
            if i < a:
                return b  # inside text that cleaning changed: use where the next match starts
        return len(original)

    return convert


def map_span(span: tuple[int, int], convert: Callable[[int], int]) -> tuple[int, int]:
    start, end = span
    lo = convert(start)
    hi = convert(end - 1) + 1 if end > start else lo
    return lo, max(lo, hi)


INTERRUPTED = "Interrupted (Ctrl-C). Nothing new was started; calls already sent finish and are saved for next time."


def run_groups(groups: list[list[T]], work: Callable[[T], dict], *, workers: int,
               on_result: Callable[[dict], None]) -> str | None:
    """Run each group's first item alone so it writes the prompt cache, then the rest in parallel.

    Returns why the run stopped early (budget spent, an error that would
    repeat, or Ctrl-C), or None when every item ran. `work` handles per-item
    errors. After Ctrl-C, queued items never start and the caller gets
    control back at once to write its report; calls already in flight finish
    in the background, and their responses are saved but not reported.
    """
    stop: list[str] = []
    lock = threading.Lock()

    def one(item: T) -> None:
        if stop:
            return
        try:
            record = work(item)
        except BudgetExceeded as err:
            with lock:
                stop.append(str(err))
            return
        except CallError as err:
            if not err.fatal:
                raise
            with lock:
                stop.append(str(err))
            return
        with lock:
            if INTERRUPTED not in stop:
                on_result(record)

    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        for group in groups:
            if stop:
                break
            one(group[0])
            if stop:
                break
            list(pool.map(one, group[1:]))
    except KeyboardInterrupt:
        with lock:
            stop.insert(0, INTERRUPTED)
    finally:
        pool.shutdown(wait=INTERRUPTED not in stop, cancel_futures=True)
    return stop[0] if stop else None


def _call(job: Callable[[], tuple], base: dict) -> tuple[Any, list[str], Any] | dict:
    """Run one job, turning an input problem or a one-off API error into an error record."""
    try:
        return job()
    except InputError as err:
        return {**base, "error": f"input: {err}"}
    except CallError as err:
        if err.fatal:
            raise
        return {**base, "error": f"api: {err}"}


def _sdk_version() -> str | None:
    """The installed anthropic SDK's version, which also decides the API version a run used."""
    try:
        return metadata.version("anthropic")
    except metadata.PackageNotFoundError:
        return None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _cost(claude: Claude, records: list[dict], scored: int) -> dict:
    meter = claude.meter
    seconds = sorted(r["seconds"] for r in records if not r.get("error") and not r.get("cached") and r.get("seconds"))
    latency = None
    if seconds:
        p90 = statistics.quantiles(seconds, n=10, method="inclusive")[8] if len(seconds) > 1 else seconds[0]
        latency = {"median": round(statistics.median(seconds), 2), "p90": round(p90, 2), "max": round(seconds[-1], 2)}
    return {
        "spent_this_run_usd": round(meter.spent, 4),
        "cost_of_results_usd": round(meter.cost_of_results, 4),
        "usd_per_item": round(meter.cost_of_results / scored, 5) if scored else None,
        "calls": meter.calls,
        "from_saved_responses": meter.cached,
        "failed_calls": meter.failed,
        "unpriced_calls": meter.unpriced,
        "tokens": dict(meter.tokens),
        "latency_seconds": latency,
    }


def _run(benchmark: str, claude: Claude, settings: Settings, out: Path, groups: list[list[T]],
         work: Callable[[T], dict]) -> tuple[list[dict], dict]:
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    started = _now()
    with (out / "results.jsonl").open("w", encoding="utf-8") as sink:
        def keep(record: dict) -> None:
            records.append(record)
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()

        stopped = run_groups(groups, work, workers=settings.workers, on_result=keep)
    meta = {
        "benchmark": benchmark,
        "scrutineer_version": __version__,
        "anthropic_sdk_version": _sdk_version(),
        "model": settings.model,
        "effort": settings.effort,
        "fallbacks": claude.caller.fallbacks,
        "budget_usd": claude.budget,
        "workers": settings.workers,
        "sample": settings.sample,
        "seed": settings.seed,
        "started_at": started,
        "finished_at": _now(),
        "stopped_early": stopped,
    }
    return records, meta


def label_baselines(questions: Sequence[privacyqa.Question]) -> dict:
    """What the labels alone give, on these questions: expert agreement, the empty answer, and unanswerable rates."""
    multi = [q for q in questions if len(q.references) >= 2]
    human = metrics.macro_prf([metrics.expert_agreement(q.references) for q in multi]) if multi else None
    no_answer = metrics.macro_prf([metrics.score_against_experts(frozenset(), q.references) for q in questions])
    return {
        "questions": len(questions),
        "experts_per_question": dict(sorted(Counter(len(q.references) for q in questions).items())),
        # the only questions where an empty answer gets partial credit (the paper's 28.0 needs some; see PAPERS)
        "one_expert_found_no_answer": sum(1 for q in multi if sum(1 for r in q.references if not r) == 1),
        "human": human.as_percent() if human else None,
        "no_answer": no_answer.as_percent(),
        "unanswerable_percent": {rule: round(100 * sum(map(test, (q.references for q in questions))) / len(questions), 2)
                                 for rule, test in metrics.UNANSWERABLE_RULES.items()},
    }


def score_privacyqa(questions: Sequence[privacyqa.Question], records: list[dict]) -> dict:
    by_key = {(r["doc_id"], r["query_id"]): r for r in records}
    scored, errors, not_run = [], 0, 0
    for q in questions:
        record = by_key.get((q.doc_id, q.query_id))
        if record is None:
            not_run += 1
        elif record.get("error"):
            errors += 1
        else:
            scored.append((q, frozenset(record["predicted"]), record))
    report: dict[str, Any] = {"items": len(questions), "scored": len(scored), "errors": errors, "not_run": not_run,
                              "complete": not errors and not not_run}
    if scored:
        per_question = [metrics.score_against_experts(pred, q.references) for q, pred, _ in scored]
        lo, hi = metrics.bootstrap_ci(per_question, lambda xs: metrics.macro_prf(xs).f1)
        report["scores"] = {**metrics.macro_prf(per_question).as_percent(), "f1_ci95": [round(100 * lo, 1), round(100 * hi, 1)]}
        answerability = {}
        for rule, test in metrics.UNANSWERABLE_RULES.items():
            counts = metrics.confusion([test(q.references) for q, _, _ in scored], [not pred for _, pred, _ in scored])
            answerability[rule] = {**counts.prf().as_percent(), "accuracy": round(100 * counts.accuracy, 1)}
        report["answerability"] = answerability
        report["statuses"] = dict(Counter(r["status"] for _, _, r in scored))
        report["handoff_reasons"] = dict(Counter(r["handoff_reason"] for _, _, r in scored if r.get("handoff_reason")))
        report["fallbacks_used"] = sum(1 for _, _, r in scored if r.get("fallback"))
        report["responses_with_problems"] = sum(1 for _, _, r in scored if r.get("problems"))
    report["from_labels"] = label_baselines(questions)
    report["paper"] = PAPERS["privacyqa"]
    return report


def evaluate_privacyqa(claude: Claude, data: privacyqa.Dataset, out: Path, settings: Settings) -> dict:
    questions = sample_items(data.questions, settings.sample, settings.seed)

    def work(q: privacyqa.Question) -> dict:
        policy = data.policies[q.doc_id]
        base = {"doc_id": q.doc_id, "query_id": q.query_id, "question": q.text}
        done = _call(lambda: answer(claude, q.text, [policy], model=settings.model, effort=settings.effort), base)
        if isinstance(done, dict):
            return done
        result, warnings, reply = done
        predicted = sorted({policy.source_id(s) for d, s in result.evidence if d == 0}, key=privacyqa.natural_key)
        return {**base, "status": result.status, "handoff_reason": result.handoff_reason, "predicted": predicted,
                "answer": result.text, "model": result.model, "fallback": result.fallback,
                "problems": list(result.problems), "warnings": warnings,
                "cost_usd": reply.cost, "cached": reply.cached, "seconds": reply.seconds}

    records, meta = _run("privacyqa", claude, settings, out, group_by(questions, lambda q: q.doc_id), work)
    report = {**meta, "split": data.split, "prompt": ANSWER_PROMPT, "data_notes": list(data.notes),
              **score_privacyqa(questions, records)}
    report["cost"] = _cost(claude, records, report["scored"])
    _write(out, report, privacyqa_markdown(report))
    return report


def score_ragtruth(items: Sequence[ragtruth.Item], records: list[dict]) -> dict:
    by_id = {r["id"]: r for r in records}
    pairs, errors, not_run = [], 0, 0
    for item in items:
        record = by_id.get(item.id)
        if record is None:
            not_run += 1
        elif record.get("error"):
            errors += 1
        else:
            pairs.append((item, record))
    report: dict[str, Any] = {"items": len(items), "scored": len(pairs), "errors": errors, "not_run": not_run,
                              "complete": not errors and not not_run}
    if pairs:
        def f1(sample: Sequence[tuple[ragtruth.Item, dict]]) -> float:
            return metrics.confusion([i.hallucinated for i, _ in sample], [r["flagged"] for _, r in sample]).prf().f1

        counts = metrics.confusion([i.hallucinated for i, _ in pairs], [r["flagged"] for _, r in pairs])
        lo, hi = metrics.bootstrap_ci(pairs, f1)
        report["response_level"] = {**counts.prf().as_percent(), "f1_ci95": [round(100 * lo, 1), round(100 * hi, 1)],
                                    "accuracy": round(100 * counts.accuracy, 1),
                                    "confusion": {"tp": counts.tp, "fp": counts.fp, "fn": counts.fn, "tn": counts.tn}}
        spans = [metrics.span_counts([tuple(s) for s in r["spans"]], i.labels, len(i.response)) for i, r in pairs]
        report["span_level"] = metrics.pooled_span_prf(spans).as_percent()
        report["by_response_model"] = {
            model: {"responses": len(group), **metrics.confusion([i.hallucinated for i, _ in group],
                                                                 [r["flagged"] for _, r in group]).prf().as_percent()}
            for model, group in sorted({m: [p for p in pairs if p[0].model == m] for m in {i.model for i, _ in pairs}}.items())
        }
        report["statuses"] = dict(Counter(r["status"] for _, r in pairs))
        report["claims"] = dict(Counter(c["verdict"] for _, r in pairs for c in r["claims"]))
        report["downgraded_claims"] = sum(1 for _, r in pairs for c in r["claims"] if c["downgraded"])
        report["fallbacks_used"] = sum(1 for _, r in pairs if r.get("fallback"))
        report["responses_with_problems"] = sum(1 for _, r in pairs if r.get("problems"))
    report["gold_hallucinated"] = sum(1 for i in items if i.hallucinated)
    report["paper"] = PAPERS["ragtruth"]
    return report


def evaluate_ragtruth(claude: Claude, data: ragtruth.Dataset, out: Path, settings: Settings) -> dict:
    items = sample_items(data.items, settings.sample, settings.seed)

    def work(item: ragtruth.Item) -> dict:
        base = {"id": item.id, "source_id": item.source_id, "task_type": item.task_type, "response_model": item.model}
        done = _call(lambda: check(claude, item.response, list(item.documents), question=item.question,
                                   model=settings.model, effort=settings.effort), base)
        if isinstance(done, dict):
            return done
        result, warnings, reply = done
        convert = to_original(result.draft, item.response)
        return {**base, "status": result.status, "flagged": not result.passed,
                "spans": [list(map_span(s, convert)) for s in result.flagged_spans],
                "claims": [{"quote": c.quote, "verdict": c.verdict, "downgraded": c.downgraded, "in_draft": c.span is not None,
                            "evidence": [sentence_id(d + 1, s + 1) for d, s in c.evidence]} for c in result.claims],
                "model": result.model, "fallback": result.fallback, "problems": list(result.problems),
                "warnings": warnings, "cost_usd": reply.cost, "cached": reply.cached, "seconds": reply.seconds}

    records, meta = _run("ragtruth", claude, settings, out, group_by(items, lambda i: i.source_id), work)
    tasks = sorted({i.task_type for i in items})
    splits = sorted({i.split for i in items})
    report = {**meta, "task": "/".join(tasks), "split": "/".join(splits), "prompt": CHECK_PROMPT,
              "data_notes": list(data.notes), **score_ragtruth(items, records)}
    report["model_column_note"] = "by_response_model groups by the model that wrote each response, not the checker."
    report["cost"] = _cost(claude, records, report["scored"])
    _write(out, report, ragtruth_markdown(report))
    return report


def _write(out: Path, report: dict, markdown: str) -> None:
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "report.md").write_text(markdown, encoding="utf-8")


def _status_line(report: dict) -> str:
    state = "complete" if report["complete"] else "INCOMPLETE: not a final result"
    line = f"{report['scored']} of {report['items']} items scored · {report['errors']} errors · {state}"
    if report.get("stopped_early"):
        line += f"\n\nStopped early: {report['stopped_early']}"
    return line


def _cost_line(report: dict) -> str:
    cost = report["cost"]
    calls, saved = cost["calls"], cost["from_saved_responses"]
    line = (f"Cost: ${cost['spent_this_run_usd']:.2f} spent in this run; ${cost['cost_of_results_usd']:.2f} to produce "
            f"all results ({calls} call{'s' if calls != 1 else ''}, {saved} from saved responses).")
    if cost["unpriced_calls"]:
        line += f" {cost['unpriced_calls']} call(s) ran on a model with no known prices and aren't counted."
    if cost["latency_seconds"]:
        lat = cost["latency_seconds"]
        line += f" Latency: median {lat['median']}s, 90th percentile {lat['p90']}s."
    return line


def _header(report: dict, title: str) -> list[str]:
    return [
        f"# {title}",
        "",
        f"Scrutineer {report['scrutineer_version']} · {report['model']} (effort {report['effort']}, fallbacks "
        f"{'on' if report['fallbacks'] else 'off'}) · prompt {report['prompt']} · {report['finished_at']}",
        "",
        _status_line(report),
        "",
    ]


def _ours(report: dict) -> str:
    """The table row's name: bold only for a complete run."""
    if report["complete"]:
        return "**Scrutineer**"
    return f"Scrutineer, {report['scored']} of {report['items']} items (incomplete)"


def privacyqa_markdown(report: dict) -> str:
    lines = _header(report, f"PrivacyQA, {report['split']} split")
    if "scores" in report:
        s, labels = report["scores"], report["from_labels"]
        lines += ["| | Precision | Recall | F1 |", "|---|---|---|---|",
                  f"| {_ours(report)} | {s['precision']} | {s['recall']} | **{s['f1']}** "
                  f"(95% CI {s['f1_ci95'][0]}–{s['f1_ci95'][1]}) |"]
        if labels["human"]:
            h = labels["human"]
            lines.append(f"| Experts vs each other, these questions | {h['precision']} | {h['recall']} | {h['f1']} |")
        n = labels["no_answer"]
        lines.append(f"| Empty answer, these questions | {n['precision']} | {n['recall']} | {n['f1']} |")
        for name, (p, r, f) in report["paper"]["rows"].items():
            lines.append(f"| Paper: {name} | {p} | {r} | {f} |")
        lines += ["", f"Paper numbers: {report['paper']['source']}. {report['paper']['note']}", "",
                  "Statuses: " + ", ".join(f"{k} {v}" for k, v in sorted(report["statuses"].items())) + "."]
    lines += ["", _cost_line(report)]
    if report["data_notes"]:
        lines += ["", "Data notes:", *[f"- {note}" for note in report["data_notes"]]]
    return "\n".join(lines) + "\n"


def ragtruth_markdown(report: dict) -> str:
    lines = _header(report, f"RAGTruth {report['task']}, {report['split']} split")
    if "response_level" in report:
        r, s = report["response_level"], report["span_level"]
        lines += ["| | Response P | Response R | Response F1 | Span P | Span R | Span F1 |", "|---|---|---|---|---|---|---|",
                  f"| {_ours(report)} | {r['precision']} | {r['recall']} | **{r['f1']}** (95% CI {r['f1_ci95'][0]}–"
                  f"{r['f1_ci95'][1]}) | {s['precision']} | {s['recall']} | {s['f1']} |"]
        paper = report["paper"]
        for name in paper["response_level"]:
            rp, rr, rf = paper["response_level"][name]
            sp, sr, sf = paper["span_level"][name]
            lines.append(f"| Paper: {name} | {rp} | {rr} | {rf} | {sp} | {sr} | {sf} |")
        lines += ["", f"Paper numbers: {paper['source']}.", "",
                  "Statuses: " + ", ".join(f"{k} {v}" for k, v in sorted(report["statuses"].items())) + "."]
    lines += ["", _cost_line(report)]
    if report["data_notes"]:
        lines += ["", "Data notes:", *[f"- {note}" for note in report["data_notes"]]]
    return "\n".join(lines) + "\n"
