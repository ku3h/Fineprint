"""Read the RAGTruth dataset (github.com/ParticleMedia/RAGTruth).

response.jsonl holds one model response per line, with its made-up spans
labelled as character offsets; source_info.jsonl holds the material each
response was written from. They join on source_id. Task types are QA
(a question and up to ten web passages), Summary (a news article) and
Data2txt (business data as JSON).

As with PrivacyQA, anything surprising stops the load unless skip_bad is
set, and everything left out or adjusted is listed in the notes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from .documents import Document, InputError

TASKS = ("QA", "Summary", "Data2txt")
_PASSAGE_HEAD = re.compile(r"(?:^|\n)[ \t]*passage[ \t]*(\d+)[ \t]*:", re.IGNORECASE)


@dataclass(frozen=True)
class Item:
    id: str
    source_id: str
    task_type: str
    model: str
    """The model that wrote the response (not the one checking it)."""
    split: str
    quality: str
    question: str | None
    documents: tuple[Document, ...]
    response: str
    labels: tuple[tuple[int, int], ...]
    """Labelled spans that fit inside the response, as [start, end) character offsets."""
    label_count: int
    """Every label, usable or not. The dataset's own script counts a response with any label as hallucinated."""

    @property
    def hallucinated(self) -> bool:
        return self.label_count > 0


@dataclass(frozen=True)
class Dataset:
    items: tuple[Item, ...]
    notes: tuple[str, ...] = ()


def split_passages(text: str) -> list[tuple[str, str]]:
    """Split "passage 1:... passage 2:..." into (title, text) pairs."""
    heads = list(_PASSAGE_HEAD.finditer(text))
    if not heads:
        return [("Passages", text.strip())] if text.strip() else []
    found = []
    preamble = text[: heads[0].start()].strip()
    if preamble:
        found.append(("Passages", preamble))
    for i, head in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        body = text[head.end():end].strip()
        if body:
            found.append((f"Passage {head.group(1)}", body))
    return found


def _scalar(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def flatten(value: Any, prefix: str = "") -> Iterator[str]:
    """Nested JSON as "key > key: value" lines."""
    if isinstance(value, dict):
        for key, inner in value.items():
            yield from flatten(inner, f"{prefix} > {key}" if prefix else str(key))
    elif isinstance(value, list) and any(isinstance(v, (dict, list)) for v in value):
        for i, inner in enumerate(value, 1):
            yield from flatten(inner, f"{prefix} {i}" if prefix else str(i))
    elif isinstance(value, list):
        yield f"{prefix}: {', '.join(_scalar(v) for v in value)}" if prefix else ", ".join(_scalar(v) for v in value)
    else:
        yield f"{prefix}: {_scalar(value)}" if prefix else _scalar(value)


def _read_jsonl(path: Path, problems: dict[str, list[int]]) -> Iterator[tuple[int, dict]]:
    if not path.exists():
        raise InputError(f"{path} doesn't exist.")
    if path.is_dir():
        raise InputError(f"{path} is a folder, not a JSON Lines file.")
    try:
        with path.open(encoding="utf-8-sig") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    problems.setdefault(f"{path.name}: isn't valid JSON", []).append(number)
                    continue
                if not isinstance(record, dict):
                    problems.setdefault(f"{path.name}: isn't a JSON object", []).append(number)
                    continue
                yield number, record
    except UnicodeDecodeError as err:
        raise InputError(f"{path} isn't UTF-8 text ({err.reason} at byte {err.start}).") from None


def _text_id(value: Any) -> str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (str, int)) and str(value).strip():
        return str(value).strip()
    return None


def _documents(task: str, info: Any) -> tuple[str | None, list[Document]]:
    """The question (QA only) and the source documents for one source record."""
    if task == "QA":
        if not isinstance(info, dict) or not isinstance(info.get("question"), str) or not isinstance(info.get("passages"), str):
            raise ValueError("QA source_info needs a question and passages")
        docs = []
        for title, body in split_passages(info["passages"]):
            try:
                docs.append(Document.from_text(title, body))
            except InputError:
                continue
        return info["question"], docs
    if task == "Summary":
        if not isinstance(info, str):
            raise ValueError("Summary source_info should be text")
        return None, [Document.from_text("Source article", info)]
    if not isinstance(info, dict):
        raise ValueError("Data2txt source_info should be an object")
    lines = [line for line in flatten(info) if line.strip()]
    return None, [Document.from_sentences("Business data", lines)]


def load(
    responses_path: str | Path,
    sources_path: str | Path,
    *,
    task: str | None = "QA",
    split: str | None = "test",
    skip_bad: bool = False,
) -> Dataset:
    """Load and join the two files, keeping one task type and split (None keeps all)."""
    if task is not None and task not in TASKS:
        raise InputError(f"Unknown task {task!r}; choose from {', '.join(TASKS)}.")
    problems: dict[str, list[int]] = {}

    def flag(problem: str, line: int) -> None:
        problems.setdefault(problem, []).append(line)

    sources: dict[str, tuple[int, dict]] = {}
    for line, record in _read_jsonl(Path(sources_path), problems):
        source_id = _text_id(record.get("source_id"))
        if source_id is None or record.get("task_type") not in TASKS:
            flag("source_info.jsonl: has no source_id or an unknown task_type", line)
        elif source_id in sources:
            flag("source_info.jsonl: repeats a source_id", line)
        else:
            sources[source_id] = (line, record)

    built: dict[str, tuple[str | None, tuple[Document, ...]]] = {}
    items: list[Item] = []
    seen_ids: set[str] = set()
    adjusted = mismatched_text = 0
    for line, record in _read_jsonl(Path(responses_path), problems):
        item_id, source_id = _text_id(record.get("id")), _text_id(record.get("source_id"))
        response, labels = record.get("response"), record.get("labels")
        if item_id is None or source_id is None or not isinstance(response, str) or not isinstance(labels, list):
            flag("response.jsonl: is missing id, source_id, response or labels", line)
            continue
        if item_id in seen_ids:
            flag("response.jsonl: repeats an id", line)
            continue
        seen_ids.add(item_id)
        if source_id not in sources:
            flag("response.jsonl: names a source_id that source_info.jsonl doesn't have", line)
            continue
        source_line, source = sources[source_id]
        item_split = str(record.get("split", "")).strip().lower()
        if (task is not None and source["task_type"] != task) or (split is not None and item_split != split):
            continue

        spans = []
        for label in labels:
            start = label.get("start") if isinstance(label, dict) else None
            end = label.get("end") if isinstance(label, dict) else None
            if not all(isinstance(v, int) and not isinstance(v, bool) for v in (start, end)):
                adjusted += 1
                continue
            lo, hi = max(0, start), min(len(response), end)
            if (lo, hi) != (start, end) or hi <= lo:
                adjusted += 1
            if hi > lo:
                spans.append((lo, hi))
                text = label.get("text")
                if isinstance(text, str) and (lo, hi) == (start, end) and response[lo:hi] != text:
                    mismatched_text += 1

        if source_id not in built:
            try:
                question, docs = _documents(source["task_type"], source.get("source_info"))
            except (ValueError, InputError):
                flag("source_info.jsonl: has source_info this task can't use", source_line)
                built[source_id] = (None, ())
                continue
            if not docs:
                flag("source_info.jsonl: has no source text", source_line)
            built[source_id] = (question, tuple(docs))
        question, docs = built[source_id]
        if not docs:
            continue
        items.append(Item(
            item_id, source_id, source["task_type"], str(record.get("model", "")), item_split,
            str(record.get("quality", "")), question, docs, response, tuple(spans), len(labels),
        ))

    shown = lambda lines: ", ".join(map(str, lines[:5])) + (f" and {len(lines) - 5} more" if len(lines) > 5 else "")
    found = [f"{len(set(lines))} line(s) {problem.split(': ', 1)[1]} ({problem.split(':', 1)[0]} line {shown(sorted(set(lines)))})"
             for problem, lines in problems.items()]
    if found and not skip_bad:
        raise InputError("The RAGTruth files have lines that can't be trusted: " + "; ".join(found)
                         + ". Fix the files or load them with skip_bad (--skip-bad-rows) to leave those lines out.")
    notes = list(found)
    if adjusted:
        notes.append(f"{adjusted} label span(s) fell outside their response and were clipped or left out.")
    if mismatched_text:
        notes.append(f"{mismatched_text} label(s) have text that doesn't match the response at their offsets.")
    if not items:
        raise InputError("No responses match that task and split.")
    return Dataset(tuple(items), tuple(notes))
