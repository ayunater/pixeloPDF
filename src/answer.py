"""Answer a question from retrieved pages, with the pages it used.

Grounding rules, in order of importance
---------------------------------------
1. The model sees only the numbered sources, never the whole PDF.
2. Retrieval ranks chunks, but the prompt carries whole pages: a list or table
   is often split across chunks of one page, and a single excerpt can say
   "see above" without the part that matters. A source number still maps to a
   page here, so a page in the answer is never invented by the model.
3. If the sources do not contain the answer it must say "Not in the documents."
   The refusal is checked here as well, so a model that adds a sentence after
   the phrase still produces the one deterministic string the UI and the
   evaluation expect.

The model is the 4B Qwen installed locally. Reasoning traces are disabled: they
cost seconds and the sources already contain the facts.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass

from src import llm, providers, settings
from src.corpus import document_titles
from src.llm import LLMError
from src.pageimage import PageImageError, render_sources
from src.retrieval import retrieve_pages
from src.search import (
    SearchError,
    SearchHit,
    SearchIndex,
    search,
    search_pages,
)

NOT_FOUND = "Not in the documents."

SYSTEM_PROMPT = (
    "You answer questions about technical documents. Use only the numbered "
    "sources in the user message. Cite the number of every source you rely on "
    "in square brackets, like [1] or [2][3]. Do not use outside knowledge and "
    "do not invent page numbers. If the sources do not contain the answer, "
    f"reply exactly: {NOT_FOUND}"
)

# --detailed appends this instead of changing the grounding rules.
DETAILED_PROMPT = (
    " Answer thoroughly: explain each step or term the question needs, and "
    "include a concrete example from the sources when one exists. Use every "
    "source that is relevant, not just the first."
)

# Sources are whole pages, so the cap is a page budget: the median page in the
# corpus is ~2,500 characters and the 95th percentile ~4,700. Four thousand
# keeps most pages intact; detailed mode fits the longest pages and a wider
# context. A page longer than the cap is cut, never merged with another.
PAGE_CHARS = 4000
NORMAL_PROFILE = {"sources": 5, "source_chars": PAGE_CHARS, "num_ctx": 8192}
DETAILED_PROFILE = {"sources": 6, "source_chars": 6000, "num_ctx": 16384}

# A follow-up needs enough earlier text to resolve "it" or "the second one", not
# a transcript. Older turns are dropped first when the budget runs out.
HISTORY_CHARS = 1200
_CITATION = re.compile(r"\[\d+\]")
_CITATION_MARKER = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class Source:
    marker: int  # matches [n] in the answer text
    chunk_id: str
    doc_id: str
    page: int
    score: float
    cited: bool = False  # the reply actually used this marker


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    sources: list[Source]
    model: str

    @property
    def refused(self) -> bool:
        return self.text == NOT_FOUND

    @property
    def cited_sources(self) -> list[Source]:
        return [source for source in self.sources if source.cited]


def is_refusal(text: str) -> bool:
    """Is this reply the refusal, rather than an answer mentioning the phrase?

    The model sometimes adds a sentence after the refusal ("Not in the
    documents. The sources do not mention it.") and that still counts. A real
    answer that happens to contain the words must not be replaced.
    """
    stripped = text.strip()
    if not stripped:
        return False
    bare = NOT_FOUND.lower().rstrip(".")
    lowered = stripped.lower()
    if lowered.rstrip(" .!?").strip() == bare:
        return True
    return lowered.startswith(bare)


def validate_citations(text: str, source_count: int) -> tuple[str, list[int]]:
    """Drop ``[n]`` markers that point at no source; return the ones used.

    An out-of-range marker would otherwise render as a button that opens
    nothing, and counting every retrieved page as a source would claim the
    answer used pages it never cited.
    """
    used: list[int] = []

    def keep(match: re.Match[str]) -> str:
        marker = int(match.group(1))
        if not 1 <= marker <= source_count:
            return ""
        if marker not in used:
            used.append(marker)
        return match.group(0)

    cleaned = _CITATION_MARKER.sub(keep, text)
    # A removed marker can leave "word ." or an empty pair of parentheses.
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip(), used


def page_window(text: str, anchor: str, max_chars: int) -> str:
    """Keep the stretch of a long page around the chunk that matched.

    Cutting from the top assumed the answer was near the start of the page; on
    a long page the matching chunk can sit past the cut. Centre the window on
    that chunk instead and mark the cut with an ellipsis so the model knows the
    page continues.
    """
    if len(text) <= max_chars:
        return text
    start = text.find(anchor) if anchor else -1
    if start < 0:
        return text[:max_chars]

    pad = max(0, (max_chars - len(anchor)) // 2)
    left = max(0, start - pad)
    right = min(len(text), left + max_chars)
    left = max(0, right - max_chars)
    window = text[left:right]
    if left > 0:
        window = "…\n" + window
    if right < len(text):
        window = window + "\n…"
    return window


def format_sources(
    hits: list[SearchHit],
    *,
    max_chars: int = PAGE_CHARS,
    titles: dict[str, str] | None = None,
) -> str:
    """Numbered pages for the prompt, using a human title when one is known."""
    blocks = []
    for marker, hit in enumerate(hits, start=1):
        text = page_window(hit.text, getattr(hit, "anchor", ""), max_chars)
        label = titles.get(hit.doc_id, hit.doc_id) if titles else hit.doc_id
        blocks.append(f"[{marker}] {label}, page {hit.page}\n{text}")
    return "\n\n".join(blocks)


def strip_citations(text: str) -> str:
    """Earlier answers' [n] markers point at that turn's sources, not this one's."""
    return _CITATION.sub("", text).strip()


def format_history(
    history: list[tuple[str, str]] | None, *, max_chars: int = HISTORY_CHARS
) -> str:
    """Earlier turns as plain context, most recent kept when the budget is tight.

    The markers are stripped because source numbers restart every turn: leaving
    [1] in the history would point at a page that is no longer source 1.
    """
    if not history:
        return ""

    blocks = [
        f"User: {question}\nAssistant: {strip_citations(text)}"
        for question, text in history
    ]
    kept: list[str] = []
    used = 0
    for block in reversed(blocks):
        if kept and used + len(block) > max_chars:
            break
        kept.append(block)
        used += len(block)
    if not kept:
        return ""
    kept.reverse()
    return (
        "Previous conversation (context only; not sources, do not cite):\n\n"
        + "\n\n".join(kept)
        + "\n\n"
    )


def build_messages(
    question: str,
    hits: list[SearchHit],
    *,
    max_chars: int | None = None,
    detailed: bool = False,
    history: list[tuple[str, str]] | None = None,
    titles: dict[str, str] | None = None,
) -> list[dict]:
    profile = DETAILED_PROFILE if detailed else NORMAL_PROFILE
    if max_chars is None:
        max_chars = profile["source_chars"]
    system = SYSTEM_PROMPT + DETAILED_PROMPT if detailed else SYSTEM_PROMPT
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": (
                format_history(history)
                + f"Sources:\n\n{format_sources(hits, max_chars=max_chars, titles=titles)}"
                + f"\n\nQuestion: {question}"
            ),
        },
    ]


def _reply_text(
    messages: list[dict], *, on_text: Callable[[str], None] | None = None, **kwargs
) -> str:
    """One model call, non-streaming by default, streamed when a sink is given."""
    if on_text is None:
        return llm.chat(messages, **kwargs)

    pieces: list[str] = []
    for piece in llm.chat_stream(messages, **kwargs):
        pieces.append(piece)
        on_text(piece)
    text = "".join(pieces).strip()
    if not text:
        raise LLMError(f"{kwargs.get('model')!r} returned an empty reply")
    return text


def ask(
    question: str,
    *,
    k: int | None = None,
    index: SearchIndex | None = None,
    hits: list[SearchHit] | None = None,
    detailed: bool = False,
    doc_id: str | None = None,
    retrieval: str | None = None,
    history: list[tuple[str, str]] | None = None,
    on_text: Callable[[str], None] | None = None,
    hybrid: bool | None = None,
    titles: dict[str, str] | None = None,
    visual=None,
) -> Answer:
    """Retrieve, prompt, and return the reply with the pages behind it.

    ``detailed`` trades context and prompt words for a longer answer; it does
    not relax the grounding rules. An explicit ``k`` wins in either mode.
    ``doc_id`` scopes retrieval to one PDF. ``retrieval`` is the query searched
    for, when a caller has expanded an elliptical follow-up; the model still
    sees ``question`` as asked. ``history`` is earlier (question, answer) turns,
    for pronoun resolution only. ``on_text`` receives the reply as it is
    generated, for a live display; the returned ``Answer.text`` is complete.
    ``hybrid`` chooses cosine+BM25 ranking; None follows the saved setting.
    ``visual`` is an optional ``VisualService``; when it has a page-image index
    its MaxSim ranking is fused with the text ranking by reciprocal rank.
    """
    config = settings.load()
    # The answer route can be local or hosted; embeddings stay local and are
    # not part of this target (see providers.answer_target).
    target = providers.answer_target(config)
    model = str(target["model"])
    profile = DETAILED_PROFILE if detailed else NORMAL_PROFILE

    if hits is None:
        # Rank with chunks, widen the winners to whole pages for the prompt.
        # `--detailed` keeps its six sources; normal mode follows the Settings
        # page's top_k, whose default of 5 matches the evaluated baseline.
        source_count = (
            k
            if k is not None
            else config["top_k"]
            if not detailed
            else profile["sources"]
        )
        query = retrieval if retrieval is not None else question
        text_hits = search_pages(
            query,
            k=source_count,
            index=index,
            doc_id=doc_id,
            hybrid=hybrid,
        )
        hits = text_hits
        if visual is not None:
            visual_index, visual_embedder = visual.search_components()
            if visual_index is not None:
                hits = retrieve_pages(
                    query,
                    k=source_count,
                    text_hits=text_hits,
                    visual=visual_index,
                    visual_embedder=visual_embedder,
                    index=index,
                    doc_id=doc_id,
                )

    if not hits:
        return Answer(question=question, text=NOT_FOUND, sources=[], model=model)

    if titles is None:
        titles = document_titles()
    route = str(target["route"])
    if not model:
        if route == "hosted":
            raise LLMError(
                f"no hosted answer model is set for {target['label']}; choose one "
                "in Settings -> Hosted answer"
            )
        raise LLMError("no answer model is set; choose one in Settings -> Answer model")
    if route == "hosted" and not target["base_url"]:
        raise LLMError(
            f"{target['label']} has no base URL; set the hosted base URL in Settings"
        )
    text = _reply_text(
        build_messages(
            question,
            hits,
            max_chars=profile["source_chars"],
            detailed=detailed,
            history=history,
            titles=titles,
        ),
        on_text=on_text,
        model=model,
        base_url=str(target["base_url"]),
        provider=str(target["provider"]),
        timeout=config["request_timeout"],
        options={"temperature": 0.1, "num_ctx": profile["num_ctx"]},
        api_key=str(target["api_key"]),
    )
    cited: list[int] = []
    if is_refusal(text):
        text = NOT_FOUND
    else:
        text, cited = validate_citations(text, len(hits))

    sources = [
        Source(
            marker=marker,
            chunk_id=hit.chunk_id,
            doc_id=hit.doc_id,
            page=hit.page,
            score=hit.score,
            cited=marker in cited,
        )
        for marker, hit in enumerate(hits, start=1)
    ]
    return Answer(question=question, text=text, sources=sources, model=model)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ask a question across the indexed PDFs."
    )
    parser.add_argument("question", nargs="+")
    parser.add_argument(
        "-k",
        type=int,
        default=None,
        help="pages to retrieve (default 5, or 6 with --detailed)",
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="retrieve more pages, allow longer page text and ask for a thorough answer",
    )
    parser.add_argument(
        "--doc",
        help="only answer from this document id (see `python -m src.search --docs`)",
    )
    parser.add_argument(
        "--no-hybrid",
        action="store_true",
        help="cosine-only ranking, for comparing against the default hybrid ranking",
    )
    parser.add_argument(
        "--images",
        action="store_true",
        help="also render each cited page to a cached PNG and print its path",
    )
    args = parser.parse_args(argv)

    question = " ".join(args.question)

    def show(piece: str) -> None:
        print(piece, end="", flush=True)

    try:
        from src.retrieval import VisualService

        answer = ask(
            question,
            k=args.k,
            detailed=args.detailed,
            doc_id=args.doc,
            on_text=show,
            hybrid=not args.no_hybrid,
            visual=VisualService(),
        )
    except (SearchError, LLMError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print()
    if answer.sources:
        print("\nSources:")
        for source in answer.sources:
            print(
                f"  [{source.marker}] {source.doc_id} p{source.page} "
                f"({source.score:.3f})"
            )

    if args.images and answer.sources:
        try:
            rendered = render_sources(answer.sources)
        except PageImageError as exc:
            print(f"\npage images: {exc}", file=sys.stderr)
            return 1
        print("\nPage images:")
        for item in rendered:
            print(f"  {item.doc_id} p{item.page}  {item.path}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
