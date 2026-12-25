"""Published Claude API prices, and what a response cost from its usage."""

from __future__ import annotations

from dataclasses import dataclass

PRICES_AS_OF = "2026-12-24"
PRICES_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"


@dataclass(frozen=True)
class Rates:
    """US dollars per million tokens."""

    input: float
    cache_write_5m: float
    cache_write_1h: float
    cache_read: float
    output: float


PRICES: dict[str, Rates] = {
    "claude-fable-5-2": Rates(8.00, 10.00, 16.00, 0.20, 40.00),
    "claude-fable-5-1": Rates(10.00, 12.50, 20.00, 0.25, 50.00),
    "claude-fable-5": Rates(10.00, 12.50, 20.00, 1.00, 50.00),
    "claude-opus-5-6": Rates(4.00, 5.00, 8.00, 0.20, 20.00),
    "claude-opus-5-5": Rates(4.00, 5.00, 8.00, 0.20, 20.00),
    "claude-opus-5": Rates(5.00, 6.25, 10.00, 0.50, 25.00),
    "claude-opus-4-8": Rates(5.00, 6.25, 10.00, 0.50, 25.00),
    "claude-opus-4-7": Rates(5.00, 6.25, 10.00, 0.50, 25.00),
    "claude-opus-4-6": Rates(5.00, 6.25, 10.00, 0.50, 25.00),
    "claude-sonnet-5-6": Rates(2.00, 2.50, 4.00, 0.10, 10.00),
    "claude-sonnet-5-5": Rates(2.00, 2.50, 4.00, 0.10, 10.00),
    "claude-sonnet-5": Rates(2.00, 2.50, 4.00, 0.20, 10.00),
    "claude-sonnet-4-6": Rates(3.00, 3.75, 6.00, 0.30, 15.00),
    "claude-haiku-5-5": Rates(0.10, 0.125, 0.20, 0.01, 0.50),
    "claude-haiku-4-5": Rates(1.00, 1.25, 2.00, 0.10, 5.00),
}
_HAIKU_LONG = Rates(0.50, 0.625, 1.00, 0.05, 2.50)
"""Claude Haiku 5.5 for prompts over 100,000 tokens, cache reads and writes included."""

BATCH_DISCOUNT = 0.5


def rates_for(model: str) -> Rates | None:
    return PRICES.get(model)


def _count(usage: dict, key: str) -> int:
    value = usage.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _attempts(model: str, usage: dict) -> list[tuple[str, dict]]:
    """Each attempt behind one response, with the model that ran it.

    After a server-side fallback the top-level counts cover only the model
    that answered; usage.iterations lists every attempt, and each one is
    billed at its own model's prices. Counting every listed attempt can
    overstate a little (an attempt declined before any output is billed only
    for some refusal categories), which is the safe side for a budget.
    """
    iterations = usage.get("iterations")
    if isinstance(iterations, list) and iterations and all(isinstance(it, dict) for it in iterations):
        return [(it["model"] if isinstance(it.get("model"), str) else model, it) for it in iterations]
    return [(model, usage)]


def _tokens_one(usage: dict) -> dict[str, int]:
    written = _count(usage, "cache_creation_input_tokens")
    detail = usage.get("cache_creation")
    detail = detail if isinstance(detail, dict) else {}
    written_1h = min(_count(detail, "ephemeral_1h_input_tokens"), written)
    return {
        "input": _count(usage, "input_tokens"),
        "cache_write_5m": written - written_1h,
        "cache_write_1h": written_1h,
        "cache_read": _count(usage, "cache_read_input_tokens"),
        "output": _count(usage, "output_tokens"),
    }


def tokens(usage: dict) -> dict[str, int]:
    """The billed token counts by kind, added up over every attempt."""
    total = dict.fromkeys(("input", "cache_write_5m", "cache_write_1h", "cache_read", "output"), 0)
    for _, attempt in _attempts("", usage):
        for kind, n in _tokens_one(attempt).items():
            total[kind] += n
    return total


def _cost_one(model: str, usage: dict) -> float | None:
    rates = rates_for(model)
    if rates is None:
        return None
    counts = _tokens_one(usage)
    prompt = counts["input"] + counts["cache_write_5m"] + counts["cache_write_1h"] + counts["cache_read"]
    if model == "claude-haiku-5-5" and prompt > 100_000:
        rates = _HAIKU_LONG
    return (
        counts["input"] * rates.input
        + counts["cache_write_5m"] * rates.cache_write_5m
        + counts["cache_write_1h"] * rates.cache_write_1h
        + counts["cache_read"] * rates.cache_read
        + counts["output"] * rates.output
    ) / 1_000_000


def cost(model: str, usage: dict, *, batch: bool = False) -> float | None:
    """What a response cost in US dollars, or None if any attempt ran on a model with no known prices."""
    total = 0.0
    for attempt_model, attempt in _attempts(model, usage):
        usd = _cost_one(attempt_model, attempt)
        if usd is None:
            return None
        total += usd
    return total * BATCH_DISCOUNT if batch else total
