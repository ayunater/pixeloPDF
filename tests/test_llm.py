"""The LM Studio transport, without a model: URLs, payloads, SSE and errors."""

from __future__ import annotations

import io
import json
import unittest
import urllib.error
from unittest import mock

from src import llm

BASE = "http://127.0.0.1:1234/v1"


def body(**fields) -> io.BytesIO:
    return io.BytesIO(json.dumps(fields).encode("utf-8"))


def request_payload(request) -> dict:
    return json.loads(request.data.decode("utf-8"))


class ListModelsTest(unittest.TestCase):
    def test_ids_are_read_from_the_openai_envelope(self) -> None:
        reply = body(data=[{"id": "qwen3.5-4b"}, {"id": "text-embedding-nomic"}])
        with mock.patch("urllib.request.urlopen", return_value=reply) as opened:
            names = llm.list_models(BASE)

        self.assertEqual(names, ["qwen3.5-4b", "text-embedding-nomic"])
        self.assertEqual(opened.call_args.args[0], f"{BASE}/models")

    def test_a_missing_server_names_lm_studio_and_the_fix(self) -> None:
        with mock.patch(
            "urllib.request.urlopen", side_effect=urllib.error.URLError("refused")
        ):
            with self.assertRaises(llm.LLMUnavailable) as caught:
                llm.list_models(BASE)

        self.assertIn("cannot reach LM Studio", str(caught.exception))
        self.assertIn("127.0.0.1:1234", str(caught.exception))

    def test_a_missing_ollama_server_is_named_in_the_error(self) -> None:
        with mock.patch(
            "urllib.request.urlopen", side_effect=urllib.error.URLError("refused")
        ):
            with self.assertRaises(llm.LLMUnavailable) as caught:
                llm.list_models(
                    "http://127.0.0.1:11434/v1",
                    provider="ollama",
                )

        self.assertIn("cannot reach Ollama", str(caught.exception))
        self.assertIn("127.0.0.1:11434", str(caught.exception))

    def test_hosted_list_sends_bearer_key_and_omits_it_when_empty(self) -> None:
        reply = body(data=[{"id": "gemma4:cloud"}])
        with mock.patch("urllib.request.urlopen", return_value=reply) as opened:
            names = llm.list_models(
                "https://ollama.com/v1",
                provider="ollama_cloud",
                api_key="sk-cloud",
            )
        self.assertEqual(names, ["gemma4:cloud"])
        request = opened.call_args.args[0]
        self.assertEqual(request.full_url, "https://ollama.com/v1/models")
        self.assertEqual(request.get_header("Authorization"), "Bearer sk-cloud")

        reply = body(data=[{"id": "m"}])
        with mock.patch("urllib.request.urlopen", return_value=reply) as opened:
            llm.list_models("https://example.test/v1", provider="openai_compatible")
        request = opened.call_args.args[0]
        self.assertEqual(request, "https://example.test/v1/models")


class ChatTest(unittest.TestCase):
    def test_text_is_sent_to_chat_completions_with_thinking_off(self) -> None:
        reply = body(choices=[{"message": {"content": "  an answer  "}}])
        with mock.patch("urllib.request.urlopen", return_value=reply) as opened:
            text = llm.chat(
                [{"role": "user", "content": "q"}],
                model="m",
                base_url=BASE,
                timeout=10,
                options={"temperature": 0.1, "num_ctx": 8192},
            )

        self.assertEqual(text, "an answer")
        request = opened.call_args.args[0]
        self.assertEqual(request.full_url, f"{BASE}/chat/completions")
        payload = request_payload(request)
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertEqual(payload["temperature"], 0.1)
        self.assertNotIn("num_ctx", payload)  # a load setting, not a request one
        self.assertNotIn("options", payload)

    def test_think_true_leaves_the_provider_default_alone(self) -> None:
        reply = body(choices=[{"message": {"content": "answer"}}])
        with mock.patch("urllib.request.urlopen", return_value=reply) as opened:
            llm.chat(
                [{"role": "user", "content": "q"}],
                model="m",
                base_url=BASE,
                timeout=10,
                think=True,
            )

        self.assertNotIn("reasoning_effort", request_payload(opened.call_args.args[0]))

    def test_generic_routes_omit_the_thinking_flag(self) -> None:
        for provider in ("openvino", "openai"):
            reply = body(choices=[{"message": {"content": "answer"}}])
            with mock.patch("urllib.request.urlopen", return_value=reply) as opened:
                llm.chat(
                    [{"role": "user", "content": "q"}],
                    model="m",
                    base_url="http://127.0.0.1:8000/v1",
                    timeout=10,
                    provider=provider,
                )
            self.assertNotIn(
                "reasoning_effort", request_payload(opened.call_args.args[0])
            )

    def test_ollama_payload_disables_thinking(self) -> None:
        reply = body(choices=[{"message": {"content": "answer"}}])
        with mock.patch("urllib.request.urlopen", return_value=reply) as opened:
            llm.chat(
                [{"role": "user", "content": "q"}],
                model="qwen3.5:4b",
                base_url="http://127.0.0.1:11434/v1",
                timeout=10,
                provider="ollama",
            )
        payload = request_payload(opened.call_args.args[0])
        self.assertEqual(payload["reasoning_effort"], "none")

    def test_an_empty_reply_is_an_error_not_an_empty_answer(self) -> None:
        reply = body(choices=[{"message": {"content": ""}}])
        with mock.patch("urllib.request.urlopen", return_value=reply):
            with self.assertRaises(llm.LLMError):
                llm.chat(
                    [{"role": "user", "content": "q"}],
                    model="m",
                    base_url=BASE,
                    timeout=10,
                )

    def test_a_stream_yields_content_and_ignores_reasoning_and_done(self) -> None:
        stream = io.BytesIO(
            b'data: {"choices":[{"delta":{"reasoning_content":"thinking"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"one "}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"two"}}]}\n\n'
            b"data: [DONE]\n\n"
        )
        with mock.patch("urllib.request.urlopen", return_value=stream) as opened:
            pieces = list(
                llm.chat_stream(
                    [{"role": "user", "content": "q"}],
                    model="m",
                    base_url=BASE,
                    timeout=10,
                )
            )

        self.assertEqual(pieces, ["one ", "two"])
        payload = request_payload(opened.call_args.args[0])
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["reasoning_effort"], "none")

    def test_a_client_error_is_not_retried_as_unavailable(self) -> None:
        error = urllib.error.HTTPError(BASE, 400, "Bad Request", {}, io.BytesIO(b"bad"))
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaises(llm.LLMError) as caught:
                llm.chat(
                    [{"role": "user", "content": "q"}],
                    model="m",
                    base_url=BASE,
                    timeout=10,
                )

        self.assertNotIsInstance(caught.exception, llm.LLMUnavailable)
        self.assertIn("HTTP 400", str(caught.exception))

    def test_a_server_error_is_marked_unavailable(self) -> None:
        error = urllib.error.HTTPError(BASE, 500, "Boom", {}, io.BytesIO(b"boom"))
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaises(llm.LLMUnavailable):
                llm.chat(
                    [{"role": "user", "content": "q"}],
                    model="m",
                    base_url=BASE,
                    timeout=10,
                )

    def test_hosted_chat_and_stream_send_bearer_and_drop_reasoning_effort(self) -> None:
        reply = body(choices=[{"message": {"content": "answer"}}])
        with mock.patch("urllib.request.urlopen", return_value=reply) as opened:
            text = llm.chat(
                [{"role": "user", "content": "q"}],
                model="gemma4:cloud",
                base_url="https://ollama.com/v1",
                timeout=10,
                provider="ollama_cloud",
                api_key="sk-cloud",
            )
        self.assertEqual(text, "answer")
        request = opened.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer sk-cloud")
        self.assertNotIn("reasoning_effort", request_payload(request))

        stream = io.BytesIO(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
        with mock.patch("urllib.request.urlopen", return_value=stream) as opened:
            pieces = list(
                llm.chat_stream(
                    [{"role": "user", "content": "q"}],
                    model="gemma4:cloud",
                    base_url="https://ollama.com/v1",
                    timeout=10,
                    provider="ollama_cloud",
                    api_key="sk-cloud",
                )
            )
        self.assertEqual(pieces, ["hi"])
        request = opened.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer sk-cloud")
        self.assertNotIn("reasoning_effort", request_payload(request))


class TimeoutTest(unittest.TestCase):
    """A socket timeout names the setting, not a bare ``TimeoutError``."""

    def assert_timeout(self, call) -> None:
        with self.assertRaises(llm.LLMUnavailable) as caught:
            call()
        message = str(caught.exception)
        self.assertIn("did not finish within 7 s", message)
        self.assertIn("Request timeout", message)

    def test_the_model_list_names_the_timeout(self) -> None:
        with mock.patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            self.assert_timeout(lambda: llm.list_models(BASE, timeout=7))

    def test_a_chat_read_that_runs_out_names_the_timeout(self) -> None:
        with mock.patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            self.assert_timeout(
                lambda: llm.chat(
                    [{"role": "user", "content": "q"}],
                    model="m",
                    base_url=BASE,
                    timeout=7,
                )
            )

    def test_a_stream_that_stalls_mid_answer_names_the_timeout(self) -> None:
        class Stalling(io.BytesIO):
            def __next__(self):
                raise TimeoutError("timed out")

        with mock.patch("urllib.request.urlopen", return_value=Stalling(b"")):
            self.assert_timeout(
                lambda: list(
                    llm.chat_stream(
                        [{"role": "user", "content": "q"}],
                        model="m",
                        base_url=BASE,
                        timeout=7,
                    )
                )
            )

    def test_urlopen_wrapping_a_timeout_is_marked_unavailable(self) -> None:
        error = urllib.error.URLError(TimeoutError("timed out"))
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaises(llm.LLMUnavailable) as caught:
                llm.chat(
                    [{"role": "user", "content": "q"}],
                    model="m",
                    base_url=BASE,
                    timeout=7,
                )

        self.assertIn("LM Studio did not finish", str(caught.exception))
        self.assertIn("Settings page", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
