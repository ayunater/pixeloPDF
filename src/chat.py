"""A terminal conversation that keeps context between questions.

Retrieval stays stateless: every turn searches for the question it was given.
What a conversation adds is two things:

1. **Elliptical follow-ups.** "and the blocked state?" has almost no content
   words of its own, so when a question starts like a continuation, the previous
   question is prepended for retrieval only. The model still sees the question
   as typed.
2. **A short history in the prompt.** The last few turns are included as plain
   text so "it" or "the second one" can be resolved. Their citation markers are
   stripped, because source numbers restart every turn; citing an old [1] would
   point at a page that is no longer source 1.

The source list for each answer still comes from that turn's retrieval, never
from the model's prose.

    python -m src.chat
    python -m src.chat --doc rp2040-datasheet
    python -m src.chat --doc ostep-cpu-intro --detailed

Type `/exit` to leave, `/sources` to reprint the last answer's pages.
"""

from __future__ import annotations

import argparse
import re
import sys
import threading

from src.answer import Answer, ask
from src.llm import LLMError
from src.search import SearchError, SearchIndex, load_index

# Only the opening matters: "what about blocked?" follows up, "what is a
# process?" does not. Kept as a word list rather than a model call so the
# behaviour is testable and costs nothing. Length is part of the test too: a
# new question that happens to open with "that" or "so" is usually longer than
# a follow-up, so a rewrite needs both the opening and a short question.
_FOLLOW_UP = re.compile(
    r"^(and|also|then|so|but|why|what about|how about|which one|the other|"
    r"that|it|they|them)\b",
    re.IGNORECASE,
)
FOLLOW_UP_WORDS = 8


def is_follow_up(question: str) -> bool:
    """A short question that leans on the previous turn, e.g. "and the blocked state?"."""
    return len(question.split()) <= FOLLOW_UP_WORDS and bool(_FOLLOW_UP.match(question))

HISTORY_TURNS = 3


class ChatBusy(Exception):
    """A second question arrived while this session was still answering."""


class ChatSession:
    """State for one conversation: the turns so far and the optional document scope."""

    def __init__(
        self,
        *,
        doc_id: str | None = None,
        detailed: bool = False,
        index: SearchIndex | None = None,
        hybrid: bool | None = None,
        visual=None,
    ) -> None:
        self.doc_id = doc_id
        self.detailed = detailed
        self.hybrid = hybrid
        self.index = index if index is not None else load_index()
        if visual is None:
            from src.retrieval import VisualService

            visual = VisualService()
        self.visual = visual
        self.turns: list[tuple[str, str]] = []
        # The server can receive two asks for one tab (double-click, two windows
        # sharing a session id). One answer at a time keeps the turns in order
        # and keeps a scope change from landing halfway through a retrieval.
        self._ask_lock = threading.Lock()

    def history(self) -> list[tuple[str, str]]:
        """The most recent turns, oldest first, for the prompt."""
        return self.turns[-HISTORY_TURNS:]

    def retrieval_query(self, question: str) -> str:
        """Expand a follow-up with the previous question; otherwise use it as is."""
        question = question.strip()
        if self.turns and is_follow_up(question):
            previous = self.turns[-1][0].strip()
            return f"{previous} {question}"
        return question

    def ask(self, question: str, *, on_text=None) -> Answer:
        if not self._ask_lock.acquire(blocking=False):
            raise ChatBusy("this conversation is already answering a question")
        try:
            question = question.strip()
            answer = ask(
                question,
                index=self.index,
                detailed=self.detailed,
                doc_id=self.doc_id,
                retrieval=self.retrieval_query(question),
                history=self.history(),
                on_text=on_text,
                hybrid=self.hybrid,
                visual=self.visual,
            )
            self.turns.append((question, answer.text))
            return answer
        finally:
            self._ask_lock.release()


def print_sources(answer: Answer) -> None:
    if not answer.sources:
        return
    print("\nSources:")
    for source in answer.sources:
        print(
            f"  [{source.marker}] {source.doc_id} p{source.page} "
            f"({source.score:.3f})"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chat with the indexed PDFs.")
    parser.add_argument(
        "--doc",
        help="only answer from this document id (see `python -m src.search --docs`)",
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="retrieve more pages and ask for a thorough answer",
    )
    parser.add_argument(
        "--no-hybrid",
        action="store_true",
        help="cosine-only ranking, for comparing against the default hybrid ranking",
    )
    args = parser.parse_args(argv)

    try:
        index = load_index()
    except SearchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.doc is not None and args.doc not in index.documents():
        print(f"error: {index.unknown_document(args.doc)}", file=sys.stderr)
        return 2

    session = ChatSession(
        doc_id=args.doc,
        detailed=args.detailed,
        index=index,
        hybrid=not args.no_hybrid,
    )
    scope = args.doc or f"all {len(index.documents())} documents"
    print(f"Chatting with {scope}. /exit to quit, /sources to reprint the last pages.")

    def show(piece: str) -> None:
        print(piece, end="", flush=True)

    last: Answer | None = None
    while True:
        try:
            question = input("\nquestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not question:
            continue
        if question.lower() in {"/exit", "/quit", "exit", "quit"}:
            return 0
        if question == "/sources":
            if last is None:
                print("No answer yet.")
            else:
                print_sources(last)
            continue

        try:
            last = session.ask(question, on_text=show)
        except (SearchError, LLMError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            continue

        print()
        print_sources(last)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
