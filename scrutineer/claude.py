"""Calls to the Claude API: one request dict in, one response dict out.

The rest of Scrutineer builds plain request dicts and reads plain response
dicts, so all of it can be tested without the network. This is the only
module that touches the anthropic SDK, and it imports it only when a real
call is about to be made.

On top of the raw call it keeps three promises:
- every response is saved on disk under a hash of the exact request, so the
  same request is never paid for twice;
- a run stops starting new calls once it has spent its budget;
- a run stops after a few failed calls in a row instead of failing the same
  way hundreds of times.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from . import pricing

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "medium"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
FALLBACK_BETA = "server-side-fallback-2026-07-01"
SIGN_IN = "Sign in with `ant auth login`, or set ANTHROPIC_API_KEY."


class SetupError(RuntimeError):
    """Something the person running Scrutineer has to fix before any call can work."""


class BudgetExceeded(RuntimeError):
    """The run has spent its budget, so no new calls are started."""


class CallError(RuntimeError):
    """A failed API call. `fatal` means later calls would fail the same way."""

    def __init__(self, message: str, *, fatal: bool, status: int | None = None) -> None:
        super().__init__(message)
        self.fatal = fatal
        self.status = status


class Caller(Protocol):
    """Sends one Messages API request and returns the response as a plain dict."""

    fallbacks: bool

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]: ...


class AnthropicCaller:
    """Sends requests with the official SDK.

    With `fallbacks` on, requests go through the beta endpoint with the
    API's server-side fallback: if a model declines a request, another model
    can finish it, and the response names the model that did.
    """

    def __init__(self, *, fallbacks: bool = True, max_retries: int = 4, timeout: float = 600.0, sdk: Any = None) -> None:
        if sdk is None:
            try:
                import anthropic
            except ImportError:
                raise SetupError("The anthropic package isn't installed. Run: pip install .") from None
            try:
                sdk = anthropic.Anthropic(max_retries=max_retries, timeout=timeout)
            except Exception as err:
                problem = _call_error(err)
                if problem is err:
                    raise
                raise SetupError(str(problem)) from err
        self._sdk = sdk
        self.fallbacks = fallbacks

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        try:
            if self.fallbacks:
                message = self._sdk.beta.messages.create(**request, betas=[FALLBACK_BETA], fallbacks="default")
            else:
                message = self._sdk.messages.create(**request)
        except Exception as err:  # mapped to a CallError, or re-raised as it is
            problem = _call_error(err)
            if problem is err:
                raise
            raise problem from err
        return message.to_dict()


def _call_error(err: Exception) -> Exception:
    """Turn an SDK exception into a CallError that says whether to keep going."""
    try:
        import anthropic
    except ImportError:  # only a stand-in SDK can get here
        return err
    status = getattr(err, "status_code", None)
    request_id = getattr(err, "request_id", None)
    detail = getattr(err, "message", None) or str(err)
    where = f" (request {request_id})" if request_id else ""
    if isinstance(err, anthropic.AuthenticationError):
        return CallError(f"The API didn't accept the credentials{where}: {detail}. {SIGN_IN}", fatal=True, status=status)
    if isinstance(err, anthropic.PermissionDeniedError):
        return CallError(f"These credentials can't use this model or feature{where}: {detail}", fatal=True, status=status)
    if isinstance(err, anthropic.NotFoundError):
        return CallError(f"Unknown model or endpoint{where}: {detail}", fatal=True, status=status)
    if isinstance(err, anthropic.RateLimitError):
        return CallError(f"Still rate limited after retries{where}: {detail}", fatal=True, status=status)
    if isinstance(err, anthropic.BadRequestError):
        return CallError(f"The API rejected the request{where}: {detail}", fatal=False, status=status)
    if isinstance(err, anthropic.APIStatusError):
        return CallError(f"API error {status}{where}: {detail}", fatal=False, status=status)
    if isinstance(err, anthropic.APIConnectionError):
        return CallError(f"Couldn't reach the API: {detail}", fatal=True)
    words = str(err).lower()
    if isinstance(err, (anthropic.AnthropicError, TypeError)) and any(
            w in words for w in ("authentication", "credential", "api_key", "api key", "auth_token")):
        return CallError(f"No Claude API credentials were found. {SIGN_IN}", fatal=True)
    if isinstance(err, anthropic.AnthropicError):
        return CallError(f"The Claude SDK reported a problem: {detail}", fatal=True)
    return err


def request_key(request: dict[str, Any], *, fallbacks: bool) -> str:
    """A hash of everything that decides what a call returns."""
    canonical = json.dumps(
        {"request": request, "fallbacks": fallbacks},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResponseCache:
    """Saved responses, one JSON file per request hash."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("not a request hash")
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            return None  # a damaged file is treated as missing and written again
        if not isinstance(record, dict) or record.get("key") != key or not isinstance(record.get("response"), dict):
            return None
        return record

    def put(self, key: str, record: dict[str, Any]) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                json.dump(record, out, ensure_ascii=False, indent=1)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


@dataclass(frozen=True)
class Reply:
    response: dict[str, Any]
    key: str
    cached: bool
    """True when the response came from disk and cost nothing this time."""
    cost: float | None
    """What producing this response cost, whether today or when it was saved."""
    seconds: float | None


@dataclass
class Meter:
    calls: int = 0
    cached: int = 0
    failed: int = 0
    spent: float = 0.0
    """Dollars spent by calls made in this run."""
    cost_of_results: float = 0.0
    """Dollars it took to produce every response used, saved ones included."""
    unpriced: int = 0
    tokens: dict[str, int] = field(default_factory=lambda: dict.fromkeys(
        ("input", "cache_write_5m", "cache_write_1h", "cache_read", "output"), 0))


class Claude:
    """Sends requests through a Caller with saving, a budget and an error limit."""

    def __init__(
        self,
        caller: Caller,
        *,
        cache: ResponseCache | None = None,
        budget: float | None = None,
        max_failures_in_a_row: int = 3,
    ) -> None:
        if budget is not None and budget < 0:
            raise ValueError("budget can't be negative")
        self.caller = caller
        self.cache = cache
        self.budget = budget
        self.max_failures_in_a_row = max_failures_in_a_row
        self.meter = Meter()
        self._failures_in_a_row = 0
        self._lock = threading.Lock()

    def send(self, request: dict[str, Any]) -> Reply:
        key = request_key(request, fallbacks=self.caller.fallbacks)
        if self.cache is not None:
            record = self.cache.get(key)
            if record is not None:
                saved_cost = record.get("cost_usd")
                saved_cost = float(saved_cost) if isinstance(saved_cost, (int, float)) else None
                with self._lock:
                    self.meter.cached += 1
                    self.meter.cost_of_results += saved_cost or 0.0
                return Reply(record["response"], key, True, saved_cost, record.get("seconds"))

        model = request.get("model", "")
        with self._lock:
            if self.budget is not None:
                if pricing.rates_for(model) is None:
                    raise SetupError(f"There are no prices for {model!r}, so a budget can't be enforced.")
                if self.meter.spent >= self.budget:
                    raise BudgetExceeded(f"Spent ${self.meter.spent:.2f} of the ${self.budget:.2f} budget.")

        started = time.monotonic()
        try:
            response = self.caller(request)
        except CallError as err:
            with self._lock:
                self.meter.failed += 1
                self._failures_in_a_row += 1
                too_many = self._failures_in_a_row >= self.max_failures_in_a_row
            if too_many and not err.fatal:
                raise CallError(f"Stopped after {self._failures_in_a_row} failed calls in a row. Last: {err}",
                                fatal=True, status=err.status) from err
            raise
        seconds = round(time.monotonic() - started, 3)

        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        served_by = response.get("model") if isinstance(response.get("model"), str) else model
        usd = pricing.cost(served_by, usage)
        with self._lock:
            self._failures_in_a_row = 0
            self.meter.calls += 1
            if usd is None:
                self.meter.unpriced += 1
            else:
                self.meter.spent += usd
                self.meter.cost_of_results += usd
            for kind, n in pricing.tokens(usage).items():
                self.meter.tokens[kind] += n

        if self.cache is not None:
            self.cache.put(key, {
                "key": key,
                "model": model,
                "response": response,
                "cost_usd": usd,
                "seconds": seconds,
                "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })
        return Reply(response, key, False, usd, seconds)
