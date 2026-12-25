"""Provider metadata and the local-vs-hosted answer target."""

from __future__ import annotations

import unittest

from src import providers, settings


class AnswerTargetTest(unittest.TestCase):
    def test_local_route_uses_the_local_provider_and_sends_no_key(self) -> None:
        config = {
            **settings.DEFAULTS,
            "provider": "ollama",
            "base_url": "http://127.0.0.1:11434/v1/",
            "answer_model": "qwen3.5:4b",
            "hosted_api_key": "sk-keep-local",
        }
        target = providers.answer_target(config)
        self.assertEqual(target["route"], "local")
        self.assertEqual(target["provider"], "ollama")
        self.assertEqual(target["label"], "Ollama")
        self.assertEqual(target["base_url"], "http://127.0.0.1:11434/v1")
        self.assertEqual(target["model"], "qwen3.5:4b")
        self.assertEqual(target["api_key"], "")
        self.assertFalse(target["requires_api_key"])

    def test_hosted_route_uses_only_the_hosted_fields(self) -> None:
        config = {
            **settings.DEFAULTS,
            "answer_route": "hosted",
            "hosted_provider": "Ollama_Cloud",
            "hosted_base_url": "https://ollama.com/v1/",
            "hosted_model": "gemma4:cloud",
            "hosted_api_key": "sk-cloud",
            "provider": "ollama",
            "base_url": "http://127.0.0.1:11434/v1",
            "answer_model": "qwen3.5:4b",
        }
        target = providers.answer_target(config)
        self.assertEqual(target["route"], "hosted")
        self.assertEqual(target["provider"], "ollama_cloud")
        self.assertEqual(target["label"], "Ollama Cloud")
        self.assertEqual(target["base_url"], "https://ollama.com/v1")
        self.assertEqual(target["model"], "gemma4:cloud")
        self.assertEqual(target["api_key"], "sk-cloud")
        self.assertTrue(target["requires_api_key"])

        generic = providers.answer_target(
            {
                **config,
                "hosted_provider": "openai_compatible",
                "hosted_base_url": "https://api.example.test/v1/",
                "hosted_model": "gpt-x",
                "hosted_api_key": "",
            }
        )
        self.assertEqual(generic["provider"], "openai_compatible")
        self.assertEqual(generic["label"], "OpenAI-compatible hosted API")
        self.assertEqual(generic["base_url"], "https://api.example.test/v1")
        self.assertFalse(generic["requires_api_key"])

    def test_hosted_lookup_falls_back_and_get_knows_both_routes(self) -> None:
        self.assertEqual(providers.hosted_ids(), ("ollama_cloud", "openai_compatible"))
        self.assertEqual(
            providers.hosted_get("unknown")["id"],
            providers.DEFAULT_HOSTED_PROVIDER,
        )
        self.assertEqual(providers.get("ollama_cloud")["label"], "Ollama Cloud")
        self.assertEqual(providers.label("openai_compatible"), "OpenAI-compatible hosted API")
        self.assertFalse(providers.supports_reasoning_effort("ollama_cloud"))
        self.assertTrue(providers.supports_reasoning_effort("lmstudio"))
        self.assertEqual(
            [item["id"] for item in providers.choices()],
            ["lmstudio", "ollama", "openvino", "openai"],
        )
        self.assertNotIn("ollama_cloud", [item["id"] for item in providers.choices()])


if __name__ == "__main__":
    unittest.main()
