"""Stand-ins for the Claude API, shaped like the SDK's message.to_dict() output."""

from __future__ import annotations

import json
from typing import Any

from scrutineer.claude import CallError


def usage(input_tokens=100, output_tokens=50, cache_read=0, cache_write=0) -> dict[str, Any]:
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_write,
    }


def message(content: list[dict[str, Any]], *, stop_reason="end_turn", model="claude-opus-5-5", **extra) -> dict[str, Any]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "usage": extra.pop("usage", usage()),
        **extra,
    }


def text(value: str, *citations: dict[str, Any]) -> dict[str, Any]:
    block: dict[str, Any] = {"type": "text", "text": value}
    if citations:
        block["citations"] = list(citations)
    return block


def cite(doc: int, start: int, end: int, cited_text: str = "") -> dict[str, Any]:
    return {
        "type": "content_block_location",
        "cited_text": cited_text,
        "document_index": doc,
        "document_title": "doc",
        "start_block_index": start,
        "end_block_index": end,
    }


def handoff(reason="not_covered", note="The documents don't say.") -> dict[str, Any]:
    return {"type": "tool_use", "id": "toolu_test", "name": "hand_off_to_person", "input": {"reason": reason, "note": note}}


def thinking() -> dict[str, Any]:
    return {"type": "thinking", "thinking": "", "signature": "sig"}


def claims_json(*claims: dict[str, Any]) -> dict[str, Any]:
    return text(json.dumps({"claims": list(claims)}))


def claim(quote, verdict="supported", evidence=("D1:S1",), problem="", note="") -> dict[str, Any]:
    return {"quote": quote, "verdict": verdict, "evidence": list(evidence), "problem": problem, "note": note}


class FakeCaller:
    """Returns scripted responses in order and records the requests it got."""

    def __init__(self, *responses: dict[str, Any] | BaseException, fallbacks: bool = True) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []
        self.fallbacks = fallbacks

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("FakeCaller ran out of responses")
        item = self.responses.pop(0)
        if isinstance(item, BaseException):  # KeyboardInterrupt too, to act out Ctrl-C
            raise item
        return item


def failure(fatal=False, status=500) -> CallError:
    return CallError(f"API error {status}", fatal=fatal, status=status)
