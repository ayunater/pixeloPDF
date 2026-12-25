"""Prompt shape, citation mapping and refusal - all without loading the 4B model."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from src import llm, paths, settings
from src.answer import (
    NOT_FOUND,
    ask,
    build_messages,
    format_history,
    format_sources,
    page_window,
    strip_citations,
)
from src.search import PageHit, SearchHit, SearchIndex


HITS = [
    SearchHit(
        chunk_id="ostep-cpu-intro:10:1",
        doc_id="ostep-cpu-intro",
        page=10,
        text="The process is the major OS abstraction of a running program.",
        score=0.785,
    ),
    SearchHit(
        chunk_id="ostep-cpu-intro:1:1",
        doc_id="ostep-cpu-intro",
        page=1,
        text="In this chapter, we discuss the process abstraction.",
        score=0.759,
    ),
]


class AnswerTest(unittest.TestCase):
    def setUp(self) -> None:
        # Never read the developer's real settings.json: answer_model is a
        # per-machine choice and would change the expected default here.
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        patcher = mock.patch.dict(
            os.environ, {paths.HOME_ENV: self._tmp.name}, clear=True
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_prompt_numbers_sources_and_states_pages(self) -> None:
        messages = build_messages("What is a process?", HITS)

        self.assertEqual(messages[0]["role"], "system")
        self.assertIn(NOT_FOUND, messages[0]["content"])
        user = messages[1]["content"]
        self.assertIn("[1] ostep-cpu-intro, page 10", user)
        self.assertIn("[2] ostep-cpu-intro, page 1", user)
        self.assertIn("Question: What is a process?", user)
        self.assertIn("major OS abstraction", user)

    def test_a_known_title_replaces_the_document_id_in_the_prompt(self) -> None:
        messages = build_messages(
            "What is a process?",
            HITS,
            titles={"ostep-cpu-intro": "OSTEP, Ch. 4 The Abstraction: The Process"},
        )

        self.assertIn(
            "[1] OSTEP, Ch. 4 The Abstraction: The Process, page 10",
            messages[1]["content"],
        )
        self.assertNotIn("[1] ostep-cpu-intro", messages[1]["content"])

    def test_format_sources_falls_back_to_the_document_id(self) -> None:
        block = format_sources(HITS, titles={"other": "Other"})

        self.assertIn("[1] ostep-cpu-intro, page 10", block)

    def test_answer_loads_titles_once_and_uses_them(self) -> None:
        with mock.patch(
            "src.answer.llm.chat", return_value="A process [1]."
        ) as chat, mock.patch(
            "src.answer.document_titles",
            return_value={"ostep-cpu-intro": "OSTEP, Ch. 4 The Process"},
        ):
            ask("What is a process?", hits=HITS)

        prompt = chat.call_args.args[0][1]["content"]
        self.assertIn("[1] OSTEP, Ch. 4 The Process, page 10", prompt)

    def test_answer_keeps_the_reply_and_maps_citations_to_pages(self) -> None:
        with mock.patch(
            "src.answer.llm.chat",
            return_value="A process is a running program [1].",
        ):
            answer = ask("What is a process?", hits=HITS)

        self.assertEqual(answer.text, "A process is a running program [1].")
        self.assertFalse(answer.refused)
        self.assertEqual([source.marker for source in answer.sources], [1, 2])
        self.assertEqual([source.page for source in answer.sources], [10, 1])
        self.assertEqual(answer.model, settings.DEFAULTS["answer_model"])

    def test_refusal_is_normalised_to_one_string(self) -> None:
        with mock.patch(
            "src.answer.llm.chat",
            return_value="Not in the documents. The sources do not mention it.",
        ):
            answer = ask("What is the capital of France?", hits=HITS)

        self.assertEqual(answer.text, NOT_FOUND)
        self.assertTrue(answer.refused)

    def test_no_sources_means_no_model_call(self) -> None:
        with mock.patch("src.answer.llm.chat") as chat:
            answer = ask("Anything?", hits=[])

        chat.assert_not_called()
        self.assertEqual(answer.text, NOT_FOUND)
        self.assertEqual(answer.sources, [])

    def test_a_model_failure_is_not_hidden(self) -> None:
        with mock.patch(
            "src.answer.llm.chat", side_effect=llm.LLMError("server down")
        ):
            with self.assertRaises(llm.LLMError):
                ask("What is a process?", hits=HITS)

    def test_sources_are_truncated_per_page(self) -> None:
        long_hit = SearchHit(
            chunk_id="doc:1:1",
            doc_id="doc",
            page=1,
            text="x" * 8000,
            score=0.5,
        )
        messages = build_messages("q", [long_hit])
        source_block = messages[1]["content"]
        self.assertEqual(source_block.count("x"), 4000)

    def test_normal_mode_keeps_five_sources(self) -> None:
        with mock.patch("src.answer.search_pages", return_value=HITS) as search:
            with mock.patch("src.answer.llm.chat", return_value="x [1]"):
                ask("What is a process?")

        self.assertEqual(search.call_args.kwargs["k"], 5)

    def test_normal_mode_follows_the_saved_top_k(self) -> None:
        with mock.patch(
            "src.answer.settings.load", return_value={**settings.DEFAULTS, "top_k": 3}
        ), mock.patch("src.answer.search_pages", return_value=HITS) as search:
            with mock.patch("src.answer.llm.chat", return_value="x [1]"):
                ask("What is a process?")

        self.assertEqual(search.call_args.kwargs["k"], 3)

    def test_detailed_mode_retrieves_six_sources_and_a_wider_context(self) -> None:
        with mock.patch("src.answer.search_pages", return_value=HITS) as search:
            with mock.patch("src.answer.llm.chat", return_value="x [1]") as chat:
                ask("What is a process?", detailed=True)

        self.assertEqual(search.call_args.kwargs["k"], 6)
        self.assertEqual(chat.call_args.kwargs["options"]["num_ctx"], 16384)

    def test_detailed_mode_asks_for_depth_and_allows_longer_pages(self) -> None:
        long_hit = SearchHit(
            chunk_id="doc:1:1",
            doc_id="doc",
            page=1,
            text="y" * 8000,
            score=0.5,
        )
        messages = build_messages("q", [long_hit], detailed=True)

        self.assertIn("Answer thoroughly", messages[0]["content"])
        self.assertEqual(messages[1]["content"].count("y"), 6000)

    def test_an_explicit_k_wins_over_the_detailed_default(self) -> None:
        with mock.patch("src.answer.search_pages", return_value=HITS) as search:
            with mock.patch("src.answer.llm.chat", return_value="x [1]"):
                ask("q", k=3, detailed=True)

        self.assertEqual(search.call_args.kwargs["k"], 3)

    def test_the_prompt_gets_the_whole_page_not_just_the_matching_chunk(self) -> None:
        index = SearchIndex(
            np.array([[1.0, 0.0], [0.0, 1.0]]),
            [
                {
                    "chunk_id": "doc:3:1",
                    "doc_id": "doc",
                    "page": 3,
                    "ordinal": 1,
                    "text": "first half of the list",
                },
                {
                    "chunk_id": "doc:3:2",
                    "doc_id": "doc",
                    "page": 3,
                    "ordinal": 2,
                    "text": "second half of the list",
                },
            ],
        )

        with mock.patch("src.search.embed_texts", return_value=np.array([[0.0, 1.0]])):
            with mock.patch("src.answer.llm.chat", return_value="x [1]") as chat:
                answer = ask("q", index=index)

        prompt = chat.call_args.args[0][1]["content"]
        self.assertIn("first half of the list", prompt)
        self.assertIn("second half of the list", prompt)
        self.assertEqual([source.page for source in answer.sources], [3])

    def test_citation_markers_are_stripped_from_history(self) -> None:
        self.assertEqual(strip_citations("A process is a program [1]."), "A process is a program .")

    def test_history_is_labelled_as_context_and_kept_before_the_sources(self) -> None:
        messages = build_messages(
            "what about the blocked state?",
            HITS,
            history=[("what is a process?", "A running program [1].")],
        )

        user = messages[1]["content"]
        self.assertIn("Previous conversation", user)
        self.assertIn("what is a process?", user)
        self.assertNotIn("A running program [1]", user)
        self.assertLess(user.index("Previous conversation"), user.index("Sources:"))

    def test_history_drops_the_oldest_turns_when_the_budget_is_short(self) -> None:
        history = [
            ("first question", "first answer " + "x" * 700),
            ("second question", "second answer " + "y" * 700),
        ]

        text = format_history(history, max_chars=800)

        self.assertIn("second question", text)
        self.assertNotIn("first question", text)

    def test_no_history_means_no_history_block(self) -> None:
        messages = build_messages("q", HITS)

        self.assertNotIn("Previous conversation", messages[1]["content"])

    def test_ask_passes_the_document_scope_and_the_retrieval_query(self) -> None:
        with mock.patch("src.answer.search_pages", return_value=HITS) as search:
            with mock.patch("src.answer.llm.chat", return_value="x [1]"):
                ask(
                    "what about blocked?",
                    retrieval="what states can a process be in? what about blocked?",
                    doc_id="ostep-cpu-intro",
                )

        self.assertEqual(search.call_args.args[0], "what states can a process be in? what about blocked?")
        self.assertEqual(search.call_args.kwargs["doc_id"], "ostep-cpu-intro")

    def test_visual_service_hits_are_fused_with_the_text_hits(self) -> None:
        page_hit = PageHit(
            chunk_id="doc:3:1",
            doc_id="doc",
            page=3,
            text="diagram page text",
            score=2.0,
        )
        visual = mock.Mock()
        visual.search_components.return_value = ("visual-index", "visual-embedder")
        with mock.patch("src.answer.search_pages", return_value=HITS) as search, \
             mock.patch("src.answer.retrieve_pages", return_value=[page_hit]) as fuse, \
             mock.patch("src.answer.llm.chat", return_value="x [1]"):
            answer = ask("q", doc_id="doc-a", visual=visual)

        visual.search_components.assert_called_once_with()
        self.assertEqual(search.call_args.kwargs["k"], 5)
        self.assertEqual(fuse.call_args.args[0], "q")
        self.assertEqual(
            fuse.call_args.kwargs,
            {
                "k": 5,
                "text_hits": HITS,
                "visual": "visual-index",
                "visual_embedder": "visual-embedder",
                "index": None,
                "doc_id": "doc-a",
            },
        )
        self.assertEqual([source.page for source in answer.sources], [3])

    def test_streaming_passes_pieces_on_and_keeps_the_whole_text(self) -> None:
        pieces: list[str] = []

        with mock.patch(
            "src.answer.llm.chat_stream",
            return_value=iter(["A process ", "is a running ", "program [1]."]),
        ) as stream:
            answer = ask("q", hits=HITS, on_text=pieces.append)

        self.assertEqual(pieces, ["A process ", "is a running ", "program [1]."])
        self.assertEqual(answer.text, "A process is a running program [1].")
        self.assertEqual(stream.call_args.kwargs["model"], settings.DEFAULTS["answer_model"])

    def test_streaming_does_not_use_the_blocking_call(self) -> None:
        with mock.patch("src.answer.llm.chat_stream", return_value=iter(["x [1]"])):
            with mock.patch("src.answer.llm.chat") as blocking:
                ask("q", hits=HITS, on_text=lambda piece: None)

        blocking.assert_not_called()

    # -- hosted answer route -------------------------------------------------

    def hosted(self, **changes):
        config = {
            **settings.DEFAULTS,
            "answer_route": "hosted",
            "hosted_provider": "ollama_cloud",
            "hosted_base_url": "https://ollama.com/v1/",
            "hosted_model": "gemma4:cloud",
            "hosted_api_key": "sk-cloud",
            "provider": "ollama",
            "base_url": "http://127.0.0.1:11434/v1",
            "embed_model": "nomic-embed-text",
        }
        config.update(changes)
        return config

    def test_hosted_answer_uses_only_the_hosted_target_and_sends_its_key(self) -> None:
        config = self.hosted()
        with mock.patch("src.answer.settings.load", return_value=config), \
             mock.patch("src.answer.document_titles", return_value={}), \
             mock.patch("src.answer.llm.chat", return_value="x [1]") as chat:
            answer = ask("q", hits=HITS)

        self.assertEqual(answer.model, "gemma4:cloud")
        self.assertEqual(chat.call_args.kwargs["base_url"], "https://ollama.com/v1")
        self.assertEqual(chat.call_args.kwargs["provider"], "ollama_cloud")
        self.assertEqual(chat.call_args.kwargs["api_key"], "sk-cloud")
        self.assertEqual(chat.call_args.kwargs["model"], "gemma4:cloud")

        # Streaming (the window's path) goes to the same hosted target.
        with mock.patch("src.answer.settings.load", return_value=config), \
             mock.patch("src.answer.document_titles", return_value={}), \
             mock.patch("src.answer.llm.chat_stream", return_value=iter(["x [1]"])) as stream:
            ask("q", hits=HITS, on_text=lambda piece: None)
        self.assertEqual(stream.call_args.kwargs["provider"], "ollama_cloud")
        self.assertEqual(stream.call_args.kwargs["api_key"], "sk-cloud")
        self.assertEqual(stream.call_args.kwargs["base_url"], "https://ollama.com/v1")

    def test_hosted_answer_refuses_missing_model_or_base_url_before_calling(self) -> None:
        for changes, fragment in (
            ({"hosted_model": ""}, "no hosted answer model"),
            ({"hosted_base_url": ""}, "no base URL"),
        ):
            with self.subTest(changes=changes):
                with mock.patch(
                    "src.answer.settings.load", return_value=self.hosted(**changes)
                ), mock.patch("src.answer.llm.chat") as chat:
                    with self.assertRaises(llm.LLMError) as caught:
                        ask("q", hits=HITS)
                self.assertIn(fragment, str(caught.exception))
                chat.assert_not_called()

    def test_local_answer_never_sends_a_hosted_key(self) -> None:
        config = {**settings.DEFAULTS, "hosted_api_key": "sk-keep-local"}
        with mock.patch("src.answer.settings.load", return_value=config), \
             mock.patch("src.answer.document_titles", return_value={}), \
             mock.patch("src.answer.llm.chat", return_value="x [1]") as chat:
            ask("q", hits=HITS)
        self.assertEqual(chat.call_args.kwargs["api_key"], "")
        self.assertEqual(chat.call_args.kwargs["provider"], "lmstudio")
        self.assertEqual(chat.call_args.kwargs["base_url"], config["base_url"])

    def test_an_empty_streamed_reply_is_an_error(self) -> None:
        with mock.patch("src.answer.llm.chat_stream", return_value=iter([])):
            with self.assertRaises(llm.LLMError):
                ask("q", hits=HITS, on_text=lambda piece: None)

    # -- citation and refusal correctness --------------------------------

    def test_a_real_answer_that_mentions_the_phrase_is_not_a_refusal(self) -> None:
        with mock.patch(
            "src.answer.llm.chat",
            return_value="The manual quotes the phrase 'not in the documents' [1].",
        ):
            answer = ask("q", hits=HITS)

        self.assertFalse(answer.refused)
        self.assertIn("not in the documents", answer.text)

    def test_out_of_range_markers_are_dropped_from_the_text(self) -> None:
        with mock.patch(
            "src.answer.llm.chat", return_value="A [1], B [7], C [9]."
        ):
            answer = ask("q", hits=HITS)  # only two sources

        self.assertEqual(answer.text, "A [1], B, C.")
        self.assertEqual([source.cited for source in answer.sources], [True, False])

    def test_an_uncited_answer_keeps_its_sources_but_marks_them(self) -> None:
        with mock.patch("src.answer.llm.chat", return_value="No marker at all."):
            answer = ask("q", hits=HITS)

        self.assertEqual(answer.cited_sources, [])
        self.assertEqual([source.cited for source in answer.sources], [False, False])

    def test_page_window_centres_on_the_matching_chunk(self) -> None:
        text = "A" * 5000 + "MATCH" + "B" * 2000
        window = page_window(text, "MATCH", 1000)

        self.assertIn("MATCH", window)
        self.assertTrue(window.startswith("…\n"))
        self.assertTrue(window.endswith("\n…"))

    def test_a_long_prompt_page_keeps_the_matching_chunk(self) -> None:
        hit = PageHit(
            chunk_id="doc:1:1",
            doc_id="doc",
            page=1,
            text="A" * 5000 + "MATCH" + "B" * 1000,
            score=0.5,
            anchor="MATCH",
        )
        messages = build_messages("q", [hit])

        self.assertIn("MATCH", messages[1]["content"])
        self.assertLess(messages[1]["content"].count("A"), 5000)

    def test_a_short_page_is_not_widened(self) -> None:
        hit = PageHit(
            chunk_id="doc:1:1",
            doc_id="doc",
            page=1,
            text="short page",
            score=0.5,
            anchor="short",
        )
        messages = build_messages("q", [hit])

        self.assertIn("short page", messages[1]["content"])
        self.assertNotIn("…", messages[1]["content"])


if __name__ == "__main__":
    unittest.main()
