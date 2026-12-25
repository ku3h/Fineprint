"""The real anthropic SDK against a local stand-in for the API.

Skipped when the SDK isn't installed. CI installs it, so these check what
the fakes can't: that the SDK accepts every field Scrutineer sends, that
the fallback beta and its parameter go out, that responses come back as
plain dicts with the fallback details and every attempt's usage, and that
real SDK errors turn into the right CallError. Nothing leaves this machine:
the stand-in listens on 127.0.0.1.
"""

import importlib.util
import json
import os
import socket
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from scrutineer.answer import answer
from scrutineer.check import check
from scrutineer.claude import FALLBACK_BETA, AnthropicCaller, CallError, Claude, SetupError
from scrutineer.documents import Document

HAVE_SDK = importlib.util.find_spec("anthropic") is not None
POLICY = Document.from_text("refunds.md", "Refunds are available within 30 days of purchase. Contact support to start a refund.")
HELLO = {"model": "claude-opus-5-5", "max_tokens": 16, "messages": [{"role": "user", "content": "Hi"}]}


def api_message(content, *, model="claude-opus-5-5", usage=None):
    return {"id": "msg_local", "type": "message", "role": "assistant", "model": model, "content": content,
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": usage or {"input_tokens": 1000, "output_tokens": 50,
                               "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}


def api_error(kind):
    return {"type": "error", "error": {"type": kind, "message": "from the local stand-in"}}


class StandIn:
    """Records each request and answers with the next scripted (status, body)."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                size = int(self.headers.get("content-length") or 0)
                stand_in.requests.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                                          "body": json.loads(self.rfile.read(size) or b"{}")})
                status, body = stand_in.replies.pop(0) if stand_in.replies else (500, api_error("api_error"))
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.send_header("request-id", "req_local")
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


class SDKPresenceTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("SCRUTINEER_REQUIRE_SDK") == "1", "only CI insists on the SDK")
    def test_the_sdk_is_installed_where_it_should_be(self):
        self.assertTrue(HAVE_SDK, "the anthropic package should be installed here, so these tests can't be skipped")


@unittest.skipUnless(HAVE_SDK, "needs the anthropic package (CI installs it)")
class RealSDKTest(unittest.TestCase):
    def caller(self, url, *, fallbacks=True):
        import anthropic

        client = anthropic.Anthropic(api_key="local-test-key", base_url=url, max_retries=0, timeout=20)
        return AnthropicCaller(fallbacks=fallbacks, sdk=client)

    def test_answer_finished_by_a_fallback_model(self):
        reply = api_message(
            [{"type": "fallback", "from": {"model": "claude-opus-5-5"}, "to": {"model": "claude-opus-4-8"},
              "trigger": {"type": "refusal", "category": "cyber"}},
             {"type": "text", "text": "Within 30 days of purchase", "citations": [{
                 "type": "content_block_location", "cited_text": "Refunds are available within 30 days of purchase.",
                 "document_index": 0, "document_title": "refunds.md", "start_block_index": 0, "end_block_index": 1}]},
             {"type": "text", "text": "."}],
            model="claude-opus-4-8",
            usage={"input_tokens": 1000, "output_tokens": 50, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
                   "iterations": [
                       {"type": "message", "model": "claude-opus-5-5", "input_tokens": 1000, "output_tokens": 0},
                       {"type": "fallback_message", "model": "claude-opus-4-8", "input_tokens": 1000, "output_tokens": 50}]})
        with StandIn((200, reply)) as server:
            result, _, sent = answer(Claude(self.caller(server.url)), "How long do I have to get a refund?", [POLICY],
                                     model="claude-opus-5-5", effort="medium")
        request = server.requests[0]
        self.assertTrue(request["path"].startswith("/v1/messages"))
        self.assertIn(FALLBACK_BETA, request["headers"].get("anthropic-beta", ""))
        # SDK 2.x sends the key as a bearer token, with API version 2026-10-21; earlier releases used x-api-key
        headers = request["headers"]
        self.assertEqual(headers.get("x-api-key") or headers.get("authorization", "").removeprefix("Bearer "),
                         "local-test-key")
        self.assertTrue(headers.get("anthropic-version"))
        body = request["body"]
        self.assertEqual(body["fallbacks"], "default")
        self.assertEqual(body["thinking"], {"type": "adaptive"})
        self.assertEqual(body["output_config"], {"effort": "medium"})
        self.assertEqual(body["tool_choice"], {"type": "auto"})
        self.assertTrue(body["tools"][0]["strict"])
        self.assertEqual(body["messages"][0]["content"][0]["citations"], {"enabled": True})
        self.assertEqual(body["messages"][0]["content"][0]["cache_control"], {"type": "ephemeral"})

        self.assertEqual((result.status, result.model, result.fallback), ("answered", "claude-opus-4-8", True))
        self.assertEqual(result.text, "Within 30 days of purchase.")
        self.assertEqual(result.cited, frozenset({(0, 0)}))
        self.assertEqual(len(sent.response["usage"]["iterations"]), 2)
        # 1000 input tokens on Opus 5.5 ($4/MTok), then 1000 in and 50 out on Opus 4.8 ($5 and $25/MTok)
        self.assertAlmostEqual(sent.cost, 0.004 + 0.005 + 0.00125, places=9)

    def test_check_without_fallbacks(self):
        claims = {"claims": [{"quote": "Refunds are available within 90 days.", "verdict": "contradicted",
                              "evidence": ["D1:S1"], "problem": "90 days", "note": "The policy says 30 days."}]}
        with StandIn((200, api_message([{"type": "text", "text": json.dumps(claims)}]))) as server:
            result, _, _ = check(Claude(self.caller(server.url, fallbacks=False)), "Refunds are available within 90 days.",
                                 [POLICY], model="claude-opus-5-5", effort="low")
        request = server.requests[0]
        self.assertNotIn("fallbacks", request["body"])
        self.assertNotIn(FALLBACK_BETA, request["headers"].get("anthropic-beta", ""))
        self.assertEqual(request["body"]["output_config"]["format"]["type"], "json_schema")
        self.assertEqual(request["body"]["output_config"]["effort"], "low")
        self.assertFalse(result.passed)
        self.assertEqual(result.claims[0].verdict, "contradicted")
        self.assertEqual(result.draft[slice(*result.flagged_spans[0])], "90 days")

    def test_api_errors_say_whether_to_keep_going(self):
        cases = [
            (401, "authentication_error", True, "ant auth login"),
            (403, "permission_error", True, "can't use this model"),
            (404, "not_found_error", True, "Unknown model"),
            (429, "rate_limit_error", True, "rate limited"),
            (400, "invalid_request_error", False, "rejected the request"),
            (500, "api_error", False, "API error 500"),
            (529, "overloaded_error", False, "API error 529"),
        ]
        for status, kind, fatal, words in cases:
            with self.subTest(status=status), StandIn((status, api_error(kind))) as server:
                with self.assertRaises(CallError) as caught:
                    self.caller(server.url)(HELLO)
                self.assertEqual((caught.exception.fatal, caught.exception.status), (fatal, status))
                self.assertIn(words, str(caught.exception))
                self.assertIn("req_local", str(caught.exception))

    def test_unreachable_api(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]  # closed again before the call, so nothing is listening
        with self.assertRaises(CallError) as caught:
            self.caller(f"http://127.0.0.1:{port}")(HELLO)
        self.assertTrue(caught.exception.fatal)
        self.assertIn("Couldn't reach the API", str(caught.exception))

    def test_no_credentials_says_how_to_sign_in(self):
        with StandIn((401, api_error("authentication_error"))) as server, tempfile.TemporaryDirectory() as home:
            env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
            env.update(HOME=home, USERPROFILE=home, XDG_CONFIG_HOME=home, APPDATA=home, ANTHROPIC_BASE_URL=server.url)
            with mock.patch.dict(os.environ, env, clear=True):
                with self.assertRaises((SetupError, CallError)) as caught:
                    AnthropicCaller(max_retries=0)(HELLO)
        self.assertIn("ant auth login", str(caught.exception))
        if isinstance(caught.exception, CallError):
            self.assertTrue(caught.exception.fatal)


if __name__ == "__main__":
    unittest.main()
