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
    "claude-opus-5-6": Rates(4.00, 5.00, 8.00, 0.20, 20.00),
    "claude-opus-5-5": Rates(4.00, 5.00, 8.00, 0.20, 20.00),
    "claude-opus-5": Rates(5.00, 6.25, 10.00, 0.50, 25.00),
    "claude-opus-4-8": Rates(5.00, 6.25, 10.00, 0.50, 25.00),
    "claude-sonnet-5-6": Rates(2.00, 2.50, 4.00, 0.10, 10.00),
    "claude-sonnet-5-5": Rates(2.00, 2.50, 4.00, 0.10, 10.00),
    "claude-sonnet-5": Rates(2.00, 2.50, 4.00, 0.20, 10.00),
    "claude-haiku-5-5": Rates(0.10, 0.125, 0.20, 0.01, 0.50),
}
_HAIKU_LONG = Rates(0.50, 0.625, 1.00, 0.05, 2.50)
"""Claude Haiku 5.5 for prompts over 100,000 tokens, cache reads and writes included."""

BATCH_DISCOUNT = 0.5


def rates_for(model: str) -> Rates | None:
    return PRICES.get(model)


def _count(usage: dict, key: str) -> int:
    value = usage.get(key)
    return value if isinstance(value, int) and value > 0 else 0


def tokens(usage: dict) -> dict[str, int]:
    """The usage counts that are billed, by kind."""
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


def cost(model: str, usage: dict, *, batch: bool = False) -> float | None:
    """What a response cost in US dollars, or None for a model with no known prices."""
    rates = rates_for(model)
    if rates is None:
        return None
    counts = tokens(usage)
    prompt = counts["input"] + counts["cache_write_5m"] + counts["cache_write_1h"] + counts["cache_read"]
    if model == "claude-haiku-5-5" and prompt > 100_000:
        rates = _HAIKU_LONG
    usd = (
        counts["input"] * rates.input
        + counts["cache_write_5m"] * rates.cache_write_5m
        + counts["cache_write_1h"] * rates.cache_write_1h
        + counts["cache_read"] * rates.cache_read
        + counts["output"] * rates.output
    ) / 1_000_000
    return usd * BATCH_DISCOUNT if batch else usd
