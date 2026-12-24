import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from scrutineer import pricing
from scrutineer.claude import (
    FALLBACK_BETA,
    AnthropicCaller,
    BudgetExceeded,
    CallError,
    Claude,
    ResponseCache,
    SetupError,
    request_key,
)

from .fakes import FakeCaller, failure, message, text, usage

REQUEST = {"model": "claude-opus-5-5", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]}


class PricingTest(unittest.TestCase):
    def test_cost_of_each_kind_of_token(self):
        u = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "cache_read_input_tokens": 1_000_000,
             "cache_creation_input_tokens": 1_000_000}
        # $4 input + $20 output + $0.20 cache read + $5 5-minute cache write
        self.assertAlmostEqual(pricing.cost("claude-opus-5-5", u), 29.20)
        self.assertAlmostEqual(pricing.cost("claude-opus-5-5", u, batch=True), 14.60)

    def test_one_hour_cache_writes_use_their_own_rate(self):
        u = {"cache_creation_input_tokens": 3_000_000, "cache_creation": {"ephemeral_1h_input_tokens": 1_000_000}}
        self.assertAlmostEqual(pricing.cost("claude-opus-5-5", u), 2 * 5.00 + 8.00)

    def test_long_haiku_prompts_cost_more(self):
        short = {"input_tokens": 100_000, "output_tokens": 0}
        long = {"input_tokens": 100_001, "output_tokens": 0}
        self.assertAlmostEqual(pricing.cost("claude-haiku-5-5", short), 0.01)
        self.assertAlmostEqual(pricing.cost("claude-haiku-5-5", long), 100_001 * 0.50 / 1e6)

    def test_unknown_model_and_bad_usage(self):
        self.assertIsNone(pricing.cost("claude-future-9", usage()))
        self.assertEqual(pricing.cost("claude-opus-5-5", {"input_tokens": -5, "output_tokens": "many", "x": None}), 0.0)
        self.assertEqual(pricing.tokens({"cache_creation_input_tokens": 10, "cache_creation": {"ephemeral_1h_input_tokens": 99}}),
                         {"input": 0, "cache_write_5m": 0, "cache_write_1h": 10, "cache_read": 0, "output": 0})


    def test_fallback_attempts_are_each_priced_at_their_own_model(self):
        u = {
            "input_tokens": 412, "output_tokens": 264,
            "iterations": [
                {"type": "message", "model": "claude-opus-5-5", "input_tokens": 1_000_000, "output_tokens": 100_000},
                {"type": "fallback_message", "model": "claude-opus-4-8", "input_tokens": 1_000_000, "output_tokens": 0,
                 "cache_read_input_tokens": 1_000_000},
            ],
        }
        # Opus 5.5: $4 + $2 of output; Opus 4.8: $5 input + $0.50 cache read
        self.assertAlmostEqual(pricing.cost("claude-opus-4-8", u), 4.0 + 2.0 + 5.0 + 0.5)
        self.assertEqual(pricing.tokens(u)["input"], 2_000_000)
        self.assertEqual(pricing.tokens(u)["cache_read"], 1_000_000)

    def test_an_attempt_on_an_unpriced_model_makes_the_cost_unknown(self):
        u = {"iterations": [{"model": "claude-opus-5-5", "input_tokens": 10},
                            {"model": "claude-future-9", "input_tokens": 10}]}
        self.assertIsNone(pricing.cost("claude-opus-5-5", u))

    def test_odd_iterations_fall_back_to_the_top_level_counts(self):
        for iterations in [[], "x", [None], [1, 2]]:
            with self.subTest(iterations=iterations):
                u = {"input_tokens": 1_000_000, "iterations": iterations}
                self.assertAlmostEqual(pricing.cost("claude-opus-5-5", u), 4.0)


class RequestKeyTest(unittest.TestCase):
    def test_key_ignores_dict_order_but_not_content_or_fallbacks(self):
        a = {"model": "m", "messages": [{"role": "user", "content": "x"}]}
        b = {"messages": [{"content": "x", "role": "user"}], "model": "m"}
        self.assertEqual(request_key(a, fallbacks=True), request_key(b, fallbacks=True))
        self.assertNotEqual(request_key(a, fallbacks=True), request_key(a, fallbacks=False))
        self.assertNotEqual(request_key(a, fallbacks=True), request_key({**a, "model": "n"}, fallbacks=True))


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.cache = ResponseCache(self.dir.name)
        self.key = request_key(REQUEST, fallbacks=True)

    def tearDown(self):
        self.dir.cleanup()

    def test_round_trip(self):
        self.assertIsNone(self.cache.get(self.key))
        self.cache.put(self.key, {"key": self.key, "response": {"ok": True}})
        self.assertEqual(self.cache.get(self.key)["response"], {"ok": True})

    def test_damaged_or_mismatched_files_count_as_missing(self):
        path = Path(self.dir.name) / self.key[:2] / f"{self.key}.json"
        path.parent.mkdir(parents=True)
        for bad in ["{not json", "[]", json.dumps({"key": "other", "response": {}}), json.dumps({"key": self.key})]:
            with self.subTest(bad=bad):
                path.write_text(bad)
                self.assertIsNone(self.cache.get(self.key))

    def test_rejects_keys_that_could_escape_the_folder(self):
        for bad in ["../../etc/passwd", "a" * 63, "Z" * 64, "../" + "a" * 61]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.cache.get(bad)


class ClaudeTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.dir.cleanup()

    def test_send_records_cost_and_tokens(self):
        caller = FakeCaller(message([text("hi")], usage=usage(1000, 500, cache_read=2000, cache_write=300)))
        claude = Claude(caller)
        reply = claude.send(REQUEST)
        expected = (1000 * 4 + 500 * 20 + 2000 * 0.20 + 300 * 5) / 1e6
        self.assertFalse(reply.cached)
        self.assertAlmostEqual(reply.cost, expected)
        self.assertAlmostEqual(claude.meter.spent, expected)
        self.assertEqual(claude.meter.tokens["cache_read"], 2000)
        self.assertEqual(claude.meter.calls, 1)

    def test_saved_responses_are_not_paid_for_twice(self):
        cache = ResponseCache(self.dir.name)
        first = Claude(FakeCaller(message([text("hi")])), cache=cache)
        paid = first.send(REQUEST)
        second = Claude(FakeCaller(), cache=cache)  # no responses: a real call would fail the test
        again = second.send(REQUEST)
        self.assertTrue(again.cached)
        self.assertEqual(again.response, paid.response)
        self.assertEqual(second.meter.spent, 0.0)
        self.assertAlmostEqual(second.meter.cost_of_results, paid.cost)

    def test_budget_stops_new_calls_once_spent(self):
        expensive = usage(0, 100_000)  # $2.00 of output
        claude = Claude(FakeCaller(message([text("a")], usage=expensive), message([text("b")], usage=expensive)), budget=3.0)
        claude.send({**REQUEST, "max_tokens": 1})
        claude.send({**REQUEST, "max_tokens": 2})
        with self.assertRaises(BudgetExceeded):
            claude.send({**REQUEST, "max_tokens": 3})
        self.assertAlmostEqual(claude.meter.spent, 4.0)

    def test_budget_needs_known_prices(self):
        claude = Claude(FakeCaller(message([text("a")])), budget=1.0)
        with self.assertRaises(SetupError):
            claude.send({**REQUEST, "model": "claude-future-9"})

    def test_cost_uses_the_model_that_answered(self):
        response = message([text("a")], model="claude-sonnet-5-5", usage=usage(1_000_000, 0))
        self.assertAlmostEqual(Claude(FakeCaller(response)).send(REQUEST).cost, 2.0)

    def test_stops_after_failures_in_a_row(self):
        claude = Claude(FakeCaller(failure(), failure(), message([text("ok")]), failure(), failure(), failure()))
        for _ in range(2):
            with self.assertRaises(CallError) as caught:
                claude.send(REQUEST)
            self.assertFalse(caught.exception.fatal)
        claude.send(REQUEST)  # a success resets the count
        for _ in range(2):
            with self.assertRaises(CallError):
                claude.send(REQUEST)
        with self.assertRaises(CallError) as caught:
            claude.send(REQUEST)
        self.assertTrue(caught.exception.fatal)
        self.assertIn("3 failed calls in a row", str(caught.exception))
        self.assertEqual(claude.meter.failed, 5)

    def test_concurrent_sends_add_up(self):
        class LockedCaller(FakeCaller):
            lock = threading.Lock()

            def __call__(self, request):
                with self.lock:
                    return super().__call__(request)

        claude = Claude(LockedCaller(*[message([text(str(i))], usage=usage(0, 1000)) for i in range(40)]))
        threads = [threading.Thread(target=claude.send, args=({**REQUEST, "max_tokens": i},)) for i in range(40)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(claude.meter.calls, 40)
        self.assertAlmostEqual(claude.meter.spent, 40 * 1000 * 20 / 1e6)


class AnthropicCallerTest(unittest.TestCase):
    def fake_sdk(self, record):
        def create(**kwargs):
            record.append(kwargs)
            return SimpleNamespace(to_dict=lambda: {"echo": kwargs.get("model")})

        messages = SimpleNamespace(create=create)
        return SimpleNamespace(messages=messages, beta=SimpleNamespace(messages=messages))

    def test_fallbacks_go_through_the_beta_endpoint(self):
        calls = []
        caller = AnthropicCaller(sdk=self.fake_sdk(calls))
        self.assertEqual(caller(dict(REQUEST)), {"echo": "claude-opus-5-5"})
        self.assertEqual(calls[0]["betas"], [FALLBACK_BETA])
        self.assertEqual(calls[0]["fallbacks"], "default")

    def test_without_fallbacks_the_request_is_sent_as_is(self):
        calls = []
        AnthropicCaller(sdk=self.fake_sdk(calls), fallbacks=False)(dict(REQUEST))
        self.assertEqual(calls[0], REQUEST)


if __name__ == "__main__":
    unittest.main()
