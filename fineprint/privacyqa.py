"""Read the PrivacyQA dataset (github.com/AbhilashaRavichander/PrivacyQA_EMNLP).

The files are tab-separated despite the .csv name, one row per (question,
policy sentence). Columns: Folder, DocID, QueryID, SentID, Split, Query,
Segment, then Label (train) or Ann1 to Ann6 and Any_Relevant (test). Labels
are Relevant, Irrelevant or None, and None means "don't count this". Each
question's rows cover its policy's sentences, so the policies are rebuilt
from the rows, in sentence order.

The real files give every question its own copy of the SentIDs
("<QueryID>_<n>"), though the policy text is the same for each question. So a
sentence is keyed by its n, and each policy is built once, not once per
question. A different text for the same sentence of a policy stops the load.

Anything surprising stops the load with the line numbers involved, unless
skip_bad_rows is set, in which case bad rows are left out and listed in the
notes. Either way nothing is dropped silently.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from .documents import Document, InputError

BASE_COLUMNS = ("Folder", "DocID", "QueryID", "SentID", "Split", "Query", "Segment")
ANNOTATORS = tuple(f"Ann{i}" for i in range(1, 7))
_LABELS = {"relevant": True, "irrelevant": False, "none": None}
_TRUE = {"true", "1", "yes", "relevant"}
_FALSE = {"false", "0", "no", "irrelevant", ""}
_SHOWN = 5
_NUMBER = re.compile(r"[0-9]+")


def natural_key(text: str) -> tuple:
    """Sort key that puts "S2" before "S10"."""
    parts = re.split(r"(\d+)", text)
    return tuple(int(p) if i % 2 else p for i, p in enumerate(parts))


def sentence_key(query_id: str, sent_id: str) -> str:
    """A sentence's ID across its whole policy: n for a SentID of the form "<QueryID>_<n>", otherwise the SentID."""
    prefix = query_id + "_"
    rest = sent_id[len(prefix):]
    return rest if sent_id.startswith(prefix) and _NUMBER.fullmatch(rest) else sent_id


@dataclass(frozen=True)
class Question:
    doc_id: str
    query_id: str
    text: str
    references: tuple[frozenset[str], ...]
    """One evidence set per expert: the sentences they marked relevant (see sentence_key). Empty means they found no answer."""


@dataclass(frozen=True)
class Dataset:
    split: str
    policies: dict[str, Document]
    questions: tuple[Question, ...]
    notes: tuple[str, ...] = ()
    skipped_rows: int = 0


@dataclass
class _Draft:
    text: str
    first_line: int
    relevant: list[set[str]]
    labelled: list[bool]
    any_relevant: set[str] = field(default_factory=set)
    covered: set[str] = field(default_factory=set)


def _lines(numbers: list[int]) -> str:
    shown = ", ".join(str(n) for n in numbers[:_SHOWN])
    return shown + (f" and {len(numbers) - _SHOWN} more" if len(numbers) > _SHOWN else "")


def load(path: str | Path, *, skip_bad_rows: bool = False) -> Dataset:
    path = Path(path)
    if not path.exists():
        raise InputError(f"{path} doesn't exist.")
    if path.is_dir():
        raise InputError(f"{path} is a folder, not a PrivacyQA file.")
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return _read(path, csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE), skip_bad_rows)
    except UnicodeDecodeError as err:
        raise InputError(f"{path} isn't UTF-8 text ({err.reason} at byte {err.start}).") from None


def _read(path: Path, reader, skip_bad_rows: bool) -> Dataset:
    header = next(reader, None)
    if header is None:
        raise InputError(f"{path} is empty.")
    header = [h.strip() for h in header]
    missing = [c for c in BASE_COLUMNS if c not in header]
    if missing:
        raise InputError(f"{path} isn't a PrivacyQA file: it has no {', '.join(missing)} column.")
    col = {name: i for i, name in enumerate(header)}
    if all(a in col for a in ANNOTATORS):
        label_columns = ANNOTATORS
    elif "Label" in col:
        label_columns = ("Label",)
    else:
        raise InputError(f"{path} has neither a Label column (train) nor Ann1 to Ann6 (test).")
    has_any = "Any_Relevant" in col and label_columns == ANNOTATORS

    bad: dict[str, list[int]] = {}
    segments: dict[str, dict[str, str]] = {}
    folders: dict[str, str] = {}
    drafts: dict[tuple[str, str], _Draft] = {}
    seen_rows: dict[tuple[str, str, str], tuple] = {}
    splits: set[str] = set()

    def flag(problem: str, line: int) -> None:
        bad.setdefault(problem, []).append(line)

    for row in reader:
        line = reader.line_num
        if not row or (len(row) == 1 and not row[0].strip()):
            continue
        if len(row) != len(header):
            flag(f"has {len(row)} columns instead of {len(header)}", line)
            continue
        doc_id, query_id, sent_id = (row[col[c]].strip() for c in ("DocID", "QueryID", "SentID"))
        query, segment = row[col["Query"]].strip(), row[col["Segment"]]
        if not doc_id or not query_id or not sent_id:
            flag("is missing a DocID, QueryID or SentID", line)
            continue
        sent_id = sentence_key(query_id, sent_id)
        labels = [row[col[c]].strip().lower() for c in label_columns]
        if any(v not in _LABELS for v in labels):
            flag("has a label that isn't Relevant, Irrelevant or None", line)
            continue
        any_value = row[col["Any_Relevant"]].strip().lower() if has_any else ""
        if has_any and any_value not in _TRUE | _FALSE:
            flag("has an Any_Relevant value that isn't true or false", line)
            continue

        known = segments.setdefault(doc_id, {})
        if sent_id in known and " ".join(known[sent_id].split()) != " ".join(segment.split()):
            flag("gives a different text for a SentID seen before", line)
            continue
        key = (doc_id, query_id, sent_id)
        if key in seen_rows:
            if seen_rows[key] != tuple(labels):
                flag("repeats a (DocID, QueryID, SentID) row with different labels", line)
            continue
        draft = drafts.get((doc_id, query_id))
        if draft is None:
            draft = drafts[(doc_id, query_id)] = _Draft(query, line, [set() for _ in labels], [False] * len(labels))
        elif draft.text != query:
            flag(f"gives a different question text for QueryID {query_id} than line {draft.first_line}", line)
            continue

        seen_rows[key] = tuple(labels)
        draft.covered.add(sent_id)
        known[sent_id] = segment
        folders.setdefault(doc_id, row[col["Folder"]].strip())
        splits.add(row[col["Split"]].strip().lower())
        for k, value in enumerate(labels):
            if _LABELS[value] is not None:
                draft.labelled[k] = True
            if _LABELS[value]:
                draft.relevant[k].add(sent_id)
        if any_value in _TRUE:
            draft.any_relevant.add(sent_id)

    skipped = sum(len(lines) for lines in bad.values())
    problems = [f"{len(lines)} row(s) {problem} (line {_lines(lines)})" for problem, lines in bad.items()]
    if problems and not skip_bad_rows:
        raise InputError(f"{path} has rows that can't be trusted: " + "; ".join(problems)
                         + ". Fix the file or load it with skip_bad_rows (--skip-bad-rows) to leave them out.")
    notes = list(problems)

    policies: dict[str, Document] = {}
    for doc_id in sorted(segments, key=natural_key):
        ids = sorted(segments[doc_id], key=natural_key)
        name = Path(folders.get(doc_id, "").rstrip("/\\")).name or doc_id
        try:
            doc = Document.from_sentences(f"Privacy policy: {name}", [segments[doc_id][i] for i in ids], ids)
        except InputError:
            notes.append(f"Policy {doc_id} has no text and was left out with its questions.")
            continue
        if len(doc.ids) < len(ids):
            notes.append(f"Policy {doc_id}: {len(ids) - len(doc.ids)} empty sentence(s) left out.")
        policies[doc_id] = doc

    questions = []
    no_labels, mismatched_any, partial, uncitable = [], 0, 0, 0
    for (doc_id, query_id), draft in sorted(drafts.items(), key=lambda kv: (natural_key(kv[0][0]), natural_key(kv[0][1]))):
        if doc_id not in policies:
            continue
        references = tuple(frozenset(rel) for rel, labelled in zip(draft.relevant, draft.labelled) if labelled)
        if not references:
            no_labels.append(draft.first_line)
            continue
        if has_any and set().union(*references) != draft.any_relevant:
            mismatched_any += 1
        if draft.covered != set(segments[doc_id]):
            partial += 1
        if set().union(*references) - set(policies[doc_id].ids):
            uncitable += 1
        questions.append(Question(doc_id, query_id, draft.text, references))

    if no_labels:
        notes.append(f"{len(no_labels)} question(s) had no usable labels and were left out (first rows: line {_lines(no_labels)}).")
    if mismatched_any:
        notes.append(f"{mismatched_any} question(s): Any_Relevant doesn't match the experts' labels.")
    if partial:
        notes.append(f"{partial} question(s) have rows for only part of their policy.")
    if uncitable:
        notes.append(f"{uncitable} question(s) have expert evidence in an empty sentence, which can't be cited.")
    if not questions:
        raise InputError(f"{path} has no questions that can be scored.")
    split = splits.pop() if len(splits) == 1 else "mixed"
    return Dataset(split, policies, tuple(questions), tuple(notes), skipped)
