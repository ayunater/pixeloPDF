"""Conversation state without the model: follow-up expansion and history budget."""

from __future__ import annotations

import unittest
from unittest import mock

from src.answer import Answer
from src.chat import HISTORY_TURNS, ChatBusy, ChatSession


def reply(text: str = "ok") -> Answer:
    return Answer(question="q", text=text, sources=[], model="m")


class ChatSessionTest(unittest.TestCase):
    def session(self, **kwargs) -> ChatSession:
        # The index is only forwarded to ask(), which is mocked here.
        return ChatSession(index=object(), **kwargs)

    def test_a_first_question_is_not_rewritten(self) -> None:
        session = self.session()

        self.assertEqual(
            session.retrieval_query("What is a process?"), "What is a process?"
        )

    def test_a_continuation_prepends_the_previous_question(self) -> None:
        session = self.session()
        with mock.patch("src.chat.ask", return_value=reply()):
            session.ask("What states can a process be in?")

        self.assertEqual(
            session.retrieval_query("what about blocked?"),
            "What states can a process be in? what about blocked?",
        )

    def test_a_new_question_after_a_turn_is_not_rewritten(self) -> None:
        session = self.session()
        with mock.patch("src.chat.ask", return_value=reply()):
            session.ask("What states can a process be in?")

        self.assertEqual(
            session.retrieval_query("How does the OS create a process?"),
            "How does the OS create a process?",
        )

    def test_a_long_question_starting_with_that_is_not_a_follow_up(self) -> None:
        # Keyword-only matching used to prepend the previous question to a new,
        # unrelated question that happened to open with "that" or "so".
        session = self.session()
        with mock.patch("src.chat.ask", return_value=reply()):
            session.ask("What states can a process be in?")

        question = (
            "That machine has eight registers, a stack pointer and a program counter, "
            "so which one does the CPU save first on a trap?"
        )
        self.assertEqual(session.retrieval_query(question), question)

    def test_a_short_question_starting_with_that_still_follows_up(self) -> None:
        session = self.session()
        with mock.patch("src.chat.ask", return_value=reply()):
            session.ask("What states can a process be in?")

        self.assertEqual(
            session.retrieval_query("that blocked state?"),
            "What states can a process be in? that blocked state?",
        )

    def test_turns_are_stored_as_typed_not_as_retrieved(self) -> None:
        session = self.session()
        with mock.patch("src.chat.ask", return_value=reply("an answer")):
            session.ask("What states can a process be in?")
            session.ask("what about blocked?")

        self.assertEqual(
            session.turns,
            [
                ("What states can a process be in?", "an answer"),
                ("what about blocked?", "an answer"),
            ],
        )

    def test_history_keeps_only_the_most_recent_turns(self) -> None:
        session = self.session()
        with mock.patch("src.chat.ask", return_value=reply()):
            for number in range(HISTORY_TURNS + 2):
                session.ask(f"question {number}")

        self.assertEqual(len(session.history()), HISTORY_TURNS)
        self.assertEqual(session.history()[-1][0], f"question {HISTORY_TURNS + 1}")

    def test_ask_forwards_scope_history_and_the_expanded_query(self) -> None:
        session = self.session(doc_id="ostep-cpu-intro", detailed=True)

        with mock.patch("src.chat.ask", return_value=reply()) as ask:
            session.ask("What states can a process be in?")
            session.ask("and which is blocked?")

        kwargs = ask.call_args.kwargs
        self.assertEqual(kwargs["doc_id"], "ostep-cpu-intro")
        self.assertTrue(kwargs["detailed"])
        self.assertEqual(
            kwargs["retrieval"],
            "What states can a process be in? and which is blocked?",
        )
        self.assertEqual(
            kwargs["history"], [("What states can a process be in?", "ok")]
        )

    def test_a_second_ask_is_refused_while_one_is_running(self) -> None:
        session = self.session()
        session._ask_lock.acquire()
        try:
            with self.assertRaises(ChatBusy):
                session.ask("a second question")
        finally:
            session._ask_lock.release()

    def test_ask_forwards_the_visual_service(self) -> None:
        visual = object()
        session = self.session(visual=visual)

        with mock.patch("src.chat.ask", return_value=reply()) as ask:
            session.ask("question")

        self.assertIs(ask.call_args.kwargs["visual"], visual)

    def test_ask_forwards_the_live_text_sink(self) -> None:
        sink = lambda piece: None

        with mock.patch("src.chat.ask", return_value=reply()) as ask:
            self.session().ask("question", on_text=sink)

        self.assertIs(ask.call_args.kwargs["on_text"], sink)


if __name__ == "__main__":
    unittest.main()
