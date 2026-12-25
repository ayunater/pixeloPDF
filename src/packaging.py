"""What the packaged app carries: the base app, no user-managed vision runtime.

pixeloPDF's installed app is self-contained for reading PDFs, rendering pages,
chunking, text embeddings over a local OpenAI-compatible server, retrieval and
the answer call. It is built with PyInstaller's bundled Python, so a target
user needs no Python or pip for any of that.

Page-image retrieval (ColSmol + PyTorch) is user-managed and deliberately NOT
in the bundle. The user installs their own PyTorch/torchvision build and
``sentence-transformers[image]`` into an interpreter of their choice, with the
ColSmol weights in their Hugging Face cache, and selects that interpreter in
Settings. The base app only ships ``src/vision_worker.py`` as data so it can
ask that interpreter to probe/load/encode. Existing ``index/visual`` vectors
and a Hugging Face cache are reused from the user's data folder when the image
model is unchanged; otherwise they are rebuilt.

The bundler still enforces the licence boundary: the OSTEP chapters are
copyrighted, so ``data/sources.json`` marks them ``"bundle": false`` and the
PyInstaller spec calls :func:`bundled_datas` to leave those PDFs and their
derived files out of the installed app. Users who want them can download the
official chapters and add them on the Documents page.

The relative order of vision vs. page / model availability mirrors the old
bundle: text-only still works when no vision interpreter is configured.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.loader import doc_id_for

# A source tree's optional worker script; bundled as data (never imported by
# the frozen base app, which must not load user torch into its own process).
VISION_WORKER = Path("src") / "vision_worker.py"


class PackagingError(RuntimeError):
    """The build inputs cannot provide a working packaged app."""


def manifest(root: str | Path) -> list[dict]:
    path = Path(root) / "data" / "sources.json"
    return json.loads(path.read_text(encoding="utf-8"))["sources"]


def bundled_doc_ids(root: str | Path) -> set[str]:
    """Document ids of manifest entries allowed to ship with the app."""
    return {
        doc_id_for(Path(entry["file"]))
        for entry in manifest(root)
        if entry.get("bundle", True)
    }


def base_bundle_problems(root: str | Path) -> list[str]:
    """Missing inputs the base app needs before PyInstaller can run."""
    root = Path(root)
    problems: list[str] = []
    if not (root / "web" / "dist" / "index.html").is_file():
        problems.append(
            "web/dist/index.html is missing; run `npm run build` in web/ first"
        )
    if not (root / "VERSION").is_file():
        problems.append("VERSION is missing")
    if not (root / "pixeloPDF.cmd").is_file():
        problems.append("pixeloPDF.cmd is missing (installed CLI launcher)")
    if not (root / "data" / "sources.json").is_file():
        problems.append("data/sources.json is missing")
    if not (root / VISION_WORKER).is_file():
        problems.append(
            f"{VISION_WORKER.as_posix()} is missing; the app launches it under "
            "the user-managed vision interpreter"
        )
    return problems


def check_base_bundle(root: str | Path) -> None:
    """Refuse to build a base package missing the app's own inputs."""
    problems = base_bundle_problems(root)
    if problems:
        raise PackagingError(
            "cannot build the packaged app:\n- " + "\n- ".join(problems)
        )


def bundled_datas(root: str | Path) -> list[tuple[str, str]]:
    """PyInstaller ``datas`` entries for the redistributable base app.

    Includes ``web/dist``, ``VERSION``, non-PDF data files, only the manifest
    PDFs with ``bundle`` true, only the chunk + text-vector files whose first
    chunk belongs to one of those bundled documents, and the standalone
    ``src/vision_worker.py`` data script. It deliberately does NOT include the
    PyTorch/vision packages, any Hugging Face model cache, or any
    ``index/visual`` page-image vectors: those are user-managed and live in the
    user's own environment and data folder, not in the installer. User uploads,
    the rendered page cache and other model repos are never bundled, even if
    they happen to sit in ``index/`` or the Hugging Face cache.
    """
    root = Path(root)
    datas: list[tuple[str, str]] = [
        (str(root / "web" / "dist"), "web/dist"),
        (str(root / "VERSION"), "."),
        (str(root / "pixeloPDF.cmd"), "."),
    ]

    entries = manifest(root)
    bundled = {entry["file"] for entry in entries if entry.get("bundle", True)}
    for path in sorted((root / "data").rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        relative = path.relative_to(root).as_posix()
        if relative.startswith("data/pdfs/"):
            if path.suffix.lower() == ".pdf" and path.name not in bundled:
                continue
        datas.append((str(path), relative.rsplit("/", 1)[0]))

    ids = bundled_doc_ids(root)
    chunks = root / "index" / "chunks"
    vectors = root / "index" / "vectors"
    for chunk in sorted(chunks.glob("*.jsonl")):
        try:
            with chunk.open(encoding="utf-8") as fh:
                first = json.loads(fh.readline() or "{}")
        except (OSError, ValueError):
            continue
        if first.get("doc_id") not in ids:
            continue
        datas.append((str(chunk), "index/chunks"))
        vector = vectors / f"{chunk.stem}.npz"
        if vector.is_file():
            datas.append((str(vector), "index/vectors"))

    worker = root / VISION_WORKER
    if worker.is_file():
        datas.append((str(worker), VISION_WORKER.parent.as_posix()))

    return datas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect or verify the packaged app's base payload."
    )
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail unless the base app's own bundle inputs are ready",
    )
    args = parser.parse_args(argv)
    root = Path(args.root)
    if args.check:
        try:
            check_base_bundle(root)
        except PackagingError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print("base app bundle inputs are ready (vision runtime is user-managed)")
        return 0
    datas = bundled_datas(root)
    print(f"{len(datas)} bundled data entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
