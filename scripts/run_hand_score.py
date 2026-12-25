"""Run the answerable question set and save raw answers for hand scoring.

Phase 1 scores retrieval, citations and refusal. It does not judge the prose,
so this script runs every answerable question in ``data/questions.jsonl``
(the refusal questions are excluded) through the same
``evaluate(..., answers=True)`` path and writes what the model actually said,
with the pages it cited and the evidence notes from the sheet.

It never labels an answer. The correct / partly / wrong scores are written by
hand in ``docs/eval/hand-score-31-dec.md`` after reading these outputs against
``docs/eval/ground-truth.md``.

    python scripts/run_hand_score.py \
        --out docs/eval/hand-score-31-dec.json \
        --sheet "$TEMP/hand-score-review.md"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Running `python scripts/run_hand_score.py` puts scripts/ on sys.path, not the
# repo root; add the root so `src` imports the same way it does under -m.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import evaluate as ev  # noqa: E402
from src import settings  # noqa: E402
from src.llm import LLMError  # noqa: E402
from src.search import SearchError, load_index  # noqa: E402

EXPECTED_ANSWERS = 13


def review_sheet(results: list[ev.Result], k: int, hybrid: bool) -> str:
    """A readable sheet with blank Score / Why lines for the grader."""
    lines = [
        "# Hand-score review sheet",
        "",
        f"Top {k} pages, {'hybrid' if hybrid else 'cosine only'}; "
        f"{len(results)} answerable questions. Scores: correct / partly / wrong.",
        "",
    ]
    for result in results:
        question = result.question
        expect = ", ".join(f"{doc} p{page}" for doc, page in question.expect)
        cited = (
            ", ".join(f"{doc} p{page}" for doc, page in result.cited)
            if result.cited
            else "none"
        )
        retrieved = ", ".join(f"{doc} p{page}" for doc, page in result.ranked) or "none"
        answer = result.answer.text.strip() if result.answer is not None else "(no answer)"
        lines += [
            f"## {question.id} · {question.tag} · {question.question}",
            "",
            f"- Expected: {expect}",
            f"- Evidence note: {question.note}",
            f"- Cited: {cited}",
            f"- Refused: {'yes' if result.refused else 'no'}",
            f"- Retrieved: {retrieved}",
            f"- Latency ms: {result.latency_ms:.0f}",
            "- **Score:** ",
            "- **Why:** ",
            "",
            "> " + answer.replace("\n", "\n> "),
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the answerable questions and save raw answers for hand scoring."
    )
    parser.add_argument("--out", type=Path, required=True, help="raw JSON to write")
    parser.add_argument("--sheet", type=Path, help="optional markdown review sheet")
    parser.add_argument("-k", type=int, default=5, help="pages retrieved (default 5)")
    parser.add_argument(
        "--no-hybrid", action="store_true", help="cosine-only ranking"
    )
    args = parser.parse_args(argv)

    try:
        questions = [q for q in ev.load_questions() if not q.refusal]
        if len(questions) != EXPECTED_ANSWERS:
            raise ev.EvalError(
                f"expected {EXPECTED_ANSWERS} answerable questions, found {len(questions)}"
            )
        hybrid = (not args.no_hybrid) and bool(settings.get("hybrid", True))
        print("loading index ...", file=sys.stderr, flush=True)
        index = load_index()

        def progress(position: int, total: int, question: ev.Question) -> None:
            print(
                f"[{position}/{total}] {question.id} {question.question}",
                file=sys.stderr,
                flush=True,
            )

        started = time.time()
        results = ev.evaluate(
            questions,
            index=index,
            k=args.k,
            hybrid=hybrid,
            answers=True,
            progress=progress,
        )
    except (ev.EvalError, SearchError, LLMError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    payload = {
        "elapsed_s": round(time.time() - started, 1),
        "answer_model": settings.get("answer_model"),
        "embed_model": settings.get("embed_model"),
        "base_url": settings.get("base_url"),
        "k": args.k,
        "hybrid": hybrid,
        "questions": [
            {
                "id": result.question.id,
                "tag": result.question.tag,
                "question": result.question.question,
                "expect": [list(page) for page in result.question.expect],
                "note": result.question.note,
                "ranked": [list(page) for page in result.ranked],
                "cited": [list(page) for page in result.cited],
                "refused": result.refused,
                "latency_ms": round(result.latency_ms, 1),
                "answer": result.answer.text if result.answer is not None else "",
                "sources": [
                    {
                        "marker": source.marker,
                        "doc_id": source.doc_id,
                        "page": source.page,
                        "score": round(source.score, 4),
                    }
                    for source in (result.answer.sources if result.answer else [])
                ],
            }
            for result in results
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"written to {args.out}", file=sys.stderr)
    if args.sheet is not None:
        args.sheet.parent.mkdir(parents=True, exist_ok=True)
        args.sheet.write_text(review_sheet(results, args.k, hybrid), encoding="utf-8")
        print(f"review sheet written to {args.sheet}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
