"""Company documents: loading, cleaning, and splitting into numbered sentences.

Every piece of text that comes from outside (a document, a customer's
question, another bot's draft) goes through clean() first. It removes the
characters a person reviewing the text can't see but a model still reads:
control characters, zero-width characters, text-direction overrides,
invisible Unicode "tag" characters and variation selectors. Those can carry
instructions nobody notices.

Sentences are the unit of evidence. The answer job cites them and the check
job points at them, so each one gets a stable number: D2:S14 is the 14th
sentence of the 2nd document.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

MAX_FILE_BYTES = 2_000_000
"""Largest document file load() accepts. A privacy policy is about 25 KB."""

MAX_SENTENCE_CHARS = 1_500
"""Longer runs of text without a sentence break are cut into pieces this size."""

MAX_TITLE_CHARS = 200


class InputError(ValueError):
    """Input that can't be used. The message is written for the person who gave it."""


# --- cleaning ---------------------------------------------------------------

_DIRECTION = {0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A)}
_INVISIBLE = {0x00AD, 0x180E, 0x200B, 0x200C, 0x200D, 0x2060, 0x2061, 0x2062, 0x2063, 0x2064, 0xFEFF}


def _hidden_kind(code: int) -> str | None:
    """Which kind of hidden character this is, or None for ordinary text."""
    if code in (0x09, 0x0A):  # tab and newline stay
        return None
    if code < 0x20 or 0x7F <= code <= 0x9F:
        return "control"
    if code in _DIRECTION:
        return "direction"
    if code in _INVISIBLE:
        return "invisible"
    if 0xE0000 <= code <= 0xE007F:
        return "tag"
    if 0xFE00 <= code <= 0xFE0F or 0xE0100 <= code <= 0xE01EF:
        return "variation"
    return None


@dataclass(frozen=True)
class Cleaned:
    text: str
    removed: dict[str, int] = field(default_factory=dict)

    @property
    def removed_total(self) -> int:
        return sum(self.removed.values())


def clean(text: str) -> Cleaned:
    """Normalise line endings and Unicode, and remove hidden characters.

    Returns the cleaned text and how many characters of each kind were removed.
    """
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u0085", "\n").replace("\u2028", "\n").replace("\u2029", "\n")
    text = unicodedata.normalize("NFC", text)
    removed: dict[str, int] = {}
    kept: list[str] = []
    for ch in text:
        kind = _hidden_kind(ord(ch))
        if kind is None:
            kept.append(ch)
        else:
            removed[kind] = removed.get(kind, 0) + 1
    return Cleaned("".join(kept), removed)


def describe_removed(removed: dict[str, int], what: str) -> str | None:
    """A one-line warning for a person, or None when nothing was removed."""
    total = sum(removed.values())
    if not total:
        return None
    kinds = ", ".join(f"{n} {kind}" for kind, n in sorted(removed.items()))
    noun = "character" if total == 1 else "characters"
    return f"Removed {total} hidden {noun} from {what} ({kinds})."


# --- sentence splitting -----------------------------------------------------

# Words that end with a full stop but don't end a sentence.
_NEVER_ENDS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "vs", "eg", "e.g", "ie", "i.e",
    "cf", "approx", "dept", "est",
}
# Words that don't end a sentence when a number follows: "No. 5", "Jan. 1".
_BEFORE_NUMBERS = {
    "no", "nos", "art", "sec", "fig", "ext", "tel", "jan", "feb", "mar", "apr", "jun", "jul",
    "aug", "sep", "sept", "oct", "nov", "dec",
}
# Words that may end a sentence ("... in the U.S. We ...") or not ("U.S. law").
_MAY_END = {
    "inc", "ltd", "co", "corp", "llc", "plc", "u.s", "u.k", "e.u", "u.s.a", "a.m", "p.m", "etc",
}
# After one of those, a break is likely only before a word that usually starts a sentence.
_STARTERS = {
    "a", "all", "an", "any", "as", "by", "for", "however", "if", "in", "it", "our", "please",
    "some", "the", "these", "they", "this", "to", "we", "when", "where", "you", "your",
}

_LIST_ITEM = re.compile(r"^\s*(?:[-*•‣◦▪]|\d{1,3}[.)]|[a-zA-Z][.)]|#{1,6})\s")
_BREAK = re.compile(r"[.!?…]+[\"'”’)\]]*\s+")


def _word_before(text: str, end: int) -> str:
    """The word that ends at text[end] (the position of the stop), lowercased."""
    start = end
    while start > 0 and not text[start - 1].isspace() and text[start - 1] not in "\"'“‘([":
        start -= 1
    return text[start:end].lower()


_MARKER = re.compile(r"\(?(?:\d{1,3}|[a-zA-Z]|[ivxlcdmIVXLCDM]{1,6})\)?")


def _is_break(text: str, match: re.Match[str], start: int, end: int) -> bool:
    """Whether a run of sentence-ending punctuation really ends a sentence.

    `start` is where the current sentence starts and `end` where its unit of
    text ends.
    """
    after = match.end()
    if _MARKER.fullmatch(text[start:match.start()].strip()):
        return False  # a list number or letter: "2. Retention", "b. Cookies"
    if after >= end:
        return True
    nxt = text[after]
    if not (nxt.isupper() or nxt.isdigit() or nxt in "\"'“‘([¿¡"):
        return False
    stop = match.start()
    if text[stop] != ".":
        return True  # ! ? and … always end a sentence before a capital
    if text[stop:match.end()].strip().startswith(".."):
        return True  # an ellipsis
    word = _word_before(text, stop)
    if not word:
        return True
    if len(word) == 1 and word.isalpha():
        return False  # an initial: "J. Smith"
    if word in _NEVER_ENDS:
        return False
    if word in _BEFORE_NUMBERS:
        return not nxt.isdigit()
    if word in _MAY_END:
        nxt_word = re.match(r"[A-Za-z]+", text[after:])
        return bool(nxt_word and nxt_word.group(0).lower() in _STARTERS)
    return True


def _units(text: str) -> list[tuple[int, int]]:
    """Paragraphs, headings and list items, as (start, end) spans of text.

    A line break ends a unit unless the line runs on into a next line that
    starts in lower case (text hard-wrapped at a fixed width).
    """
    units: list[tuple[int, int]] = []
    pos = 0
    start: int | None = None
    lines = text.split("\n")
    for i, line in enumerate(lines):
        line_start, line_end = pos, pos + len(line)
        pos = line_end + 1
        if not line.strip():
            if start is not None:
                units.append((start, line_start - 1))
                start = None
            continue
        if start is None:
            start = line_start
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        runs_on = (
            nxt.strip()
            and not _LIST_ITEM.match(nxt)
            and nxt.lstrip()[0].islower()
            and line.rstrip()[-1:] not in ".!?:;…"
        )
        if not runs_on:
            units.append((start, line_end))
            start = None
    if start is not None:
        units.append((start, len(text)))
    return units


def _cap(start: int, end: int, text: str) -> list[tuple[int, int]]:
    """Cut an over-long span into pieces of at most MAX_SENTENCE_CHARS, at spaces where possible."""
    pieces = []
    while end - start > MAX_SENTENCE_CHARS:
        cut = text.rfind(" ", start + 1, start + MAX_SENTENCE_CHARS)
        if cut <= start:
            cut = start + MAX_SENTENCE_CHARS
        pieces.append((start, cut))
        start = cut
    pieces.append((start, end))
    return pieces


def split_sentences(text: str) -> list[str]:
    """Split cleaned text into sentences, each with its inner whitespace collapsed."""
    sentences: list[str] = []
    for unit_start, unit_end in _units(text):
        start = unit_start
        for match in _BREAK.finditer(text, unit_start, unit_end):
            if _is_break(text, match, start, unit_end):
                spans = _cap(start, match.end(), text)
                sentences.extend(text[a:b] for a, b in spans)
                start = match.end()
        sentences.extend(text[a:b] for a, b in _cap(start, unit_end, text))
    collapsed = (" ".join(s.split()) for s in sentences)
    return [s for s in collapsed if s]


# --- documents --------------------------------------------------------------


def sentence_id(doc_number: int, sentence_number: int) -> str:
    """The display id of a sentence, both numbers counted from 1: D2:S14."""
    return f"D{doc_number}:S{sentence_number}"


_SENTENCE_ID = re.compile(r"D([1-9][0-9]{0,4}):S([1-9][0-9]{0,5})")


def parse_sentence_id(text: str) -> tuple[int, int] | None:
    """(document index, sentence index), both from 0, or None if text isn't an id."""
    if not isinstance(text, str):
        return None
    match = _SENTENCE_ID.fullmatch(text.strip())
    if not match:
        return None
    return int(match.group(1)) - 1, int(match.group(2)) - 1


@dataclass(frozen=True)
class Document:
    """A titled list of sentences. `ids` are the sentences' ids in the source data, if any."""

    title: str
    sentences: tuple[str, ...]
    ids: tuple[str, ...] = ()
    removed: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if not self.sentences:
            raise InputError(f"{self.title or 'A document'} has no text.")
        if self.ids and len(self.ids) != len(self.sentences):
            raise ValueError("ids and sentences differ in length")
        if any(not s.strip() for s in self.sentences):
            raise ValueError("empty sentence")

    @property
    def text(self) -> str:
        return " ".join(self.sentences)

    @property
    def removed_counts(self) -> dict[str, int]:
        return dict(self.removed)

    def source_id(self, index: int) -> str:
        """The source-data id of sentence `index` (from 0), or its position from 1."""
        return self.ids[index] if self.ids else str(index + 1)

    @classmethod
    def from_text(cls, title: str, text: str) -> Document:
        cleaned = clean(text)
        return cls(
            _title(title),
            tuple(split_sentences(cleaned.text)),
            removed=tuple(sorted(cleaned.removed.items())),
        )

    @classmethod
    def from_sentences(cls, title: str, sentences: list[str], ids: list[str] | None = None) -> Document:
        """A document already split into sentences, as datasets supply them.

        Sentences that are empty after cleaning are dropped (a model can't cite
        an empty block), along with their ids.
        """
        if ids is not None and len(ids) != len(sentences):
            raise ValueError("ids and sentences differ in length")
        kept, kept_ids = [], []
        removed: dict[str, int] = {}
        for i, raw in enumerate(sentences):
            cleaned = clean(raw)
            for kind, n in cleaned.removed.items():
                removed[kind] = removed.get(kind, 0) + n
            text = " ".join(cleaned.text.split())
            if text:
                kept.append(text)
                if ids is not None:
                    kept_ids.append(ids[i])
        return cls(_title(title), tuple(kept), tuple(kept_ids), tuple(sorted(removed.items())))

    @classmethod
    def load(cls, path: str | Path) -> Document:
        """Read a UTF-8 text or Markdown file. The title is the file name."""
        path = Path(path)
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            raise InputError(f"{path}: no such file.") from None
        except OSError as err:
            raise InputError(f"{path}: can't read it ({err.strerror}).") from None
        if not path.is_file():
            raise InputError(f"{path}: not a file.")
        if size > MAX_FILE_BYTES:
            raise InputError(f"{path}: {size:,} bytes is over the {MAX_FILE_BYTES:,}-byte limit for one document.")
        try:
            raw = path.read_bytes()
        except OSError as err:
            raise InputError(f"{path}: can't read it ({err.strerror}).") from None
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as err:
            raise InputError(f"{path}: not UTF-8 text (bad byte at offset {err.start}).") from None
        try:
            return cls.from_text(path.name, text)
        except InputError:
            raise InputError(f"{path}: has no text.") from None


def _title(title: str) -> str:
    title = " ".join(clean(title).text.split()) or "Untitled"
    if len(title) > MAX_TITLE_CHARS:
        title = title[: MAX_TITLE_CHARS - 1] + "…"
    return title
