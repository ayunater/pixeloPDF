"""Combine text retrieval with the optional page-image retriever.

Text ranking is cosine/BM25 over chunks; the page-image ranker scores rendered
pages with ColSmol MaxSim. Their scores are not comparable, so they are fused by
reciprocal rank over pages (the same rule the hybrid text ranker uses). A page
that both retrievers find gets both contributions; a page only the image ranker
finds can still enter the prompt.

On the local 24-question evaluation set (text ranking from the hand-scored run
plus the full 8-document ColSmol-500M visual ranking), fusing text top-5 with
visual top-10 at equal reciprocal-rank weight raises Hit@1 from 12/24 to 14/24
and MRR from 0.701 to 0.750 while keeping Hit@5 at 24/24. That is a small
tagged-set measurement on one machine, not a blind benchmark.

The image stage is optional at runtime. When the user-managed Python selected
in Settings has the vision stack, the app builds and queries page vectors with
it; an install without torch or without any built page vectors simply keeps
text retrieval.
"""

from __future__ import annotations

import logging
import shutil
import threading
from pathlib import Path

from src import paths, settings, vision_env
from src.search import PageHit
from src.visual import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MODEL,
    ColSmolEmbedder,
    VisualError,
    VisualIndex,
    VisualUnavailable,
    build_document,
    visual_pages,
)

log = logging.getLogger(__name__)

# The visual list is kept deeper than the answer's source count: a figure page
# can sit just outside the text top-k and still enter the fused top-k.
VISUAL_POOL = 10
VISUAL_WEIGHT = 1.0
RRF_K = 60


def fuse_pages(
    text_hits: list[PageHit],
    visual_hits: list[PageHit],
    *,
    k: int = 5,
    visual_weight: float = VISUAL_WEIGHT,
) -> list[PageHit]:
    """Fuse text and page-image rankings by reciprocal rank, deduplicated by page.

    Text hits are inserted first so a page present in both lists keeps the
    text hit (which carries the whole-page text and matching-chunk anchor).
    Visual-only pages with no extractable text are dropped for answer prompts:
    the language model cannot read a blank source and the page image alone is
    not grounded text. ``visual_pages`` keeps such pages for a visual-only
    caller, so the filter belongs here, where the prompt is assembled.
    """
    limit = max(1, int(k))
    fused: dict[tuple[str, int], float] = {}
    text_by_key: dict[tuple[str, int], PageHit] = {}
    visual_by_key: dict[tuple[str, int], PageHit] = {}

    for rank, hit in enumerate(text_hits, start=1):
        key = (hit.doc_id, int(hit.page))
        if key in text_by_key:
            continue
        text_by_key[key] = hit
        fused[key] = fused.get(key, 0.0) + 1.0 / (RRF_K + rank)

    for rank, hit in enumerate(visual_hits, start=1):
        if not str(hit.text).strip():
            continue
        key = (hit.doc_id, int(hit.page))
        if key in visual_by_key:
            continue
        visual_by_key[key] = hit
        fused[key] = fused.get(key, 0.0) + float(visual_weight) / (RRF_K + rank)

    # dict insertion order gives text pages priority on an exact tie.
    chosen = sorted(fused, key=lambda key: -fused[key])[:limit]
    return [text_by_key.get(key) or visual_by_key[key] for key in chosen]


def retrieve_pages(
    question: str,
    *,
    k: int,
    text_hits: list[PageHit],
    visual: VisualIndex | None,
    visual_embedder=None,
    index=None,
    doc_id: str | None = None,
    visual_pool: int = VISUAL_POOL,
) -> list[PageHit]:
    """Rank text pages, then fuse in optional image-retrieved pages.

    ``doc_id`` scopes the image search to one document, exactly as it scopes
    text search. Without a scope every built page-image document is searched,
    so a figure in a document the text stage did not rank can still surface.
    Missing page-image files or an unavailable vision runtime leave the text
    ranking untouched; they never turn a working text answer into an error.
    """
    text_pages = list(text_hits)
    if visual is None:
        return text_pages

    try:
        visual_hits = visual_pages(
            question,
            k=max(1, int(visual_pool)),
            index=index,
            visual=visual,
            embedder=visual_embedder,
            doc_id=doc_id,
        )
    except VisualUnavailable as exc:
        log.warning("page-image retrieval unavailable: %s", exc)
        return text_pages
    except VisualError as exc:
        log.warning("page-image retrieval failed: %s", exc)
        raise

    if not visual_hits:
        return text_pages
    return fuse_pages(text_pages, visual_hits, k=k)


class VisualService:
    """Lazy owner of the optional page-image index and its encoder.

    Kept separate from ``src.visual``'s pure index functions so the server can
    inject a fake in tests and so an install without torch can still import the
    API and fall back to text retrieval. The embedder is created on first use
    and cached per model name; the ColSmol weights are loaded lazily by it.
    The loaded ``VisualIndex`` is cached too, so the page patch files are not
    re-read from disk on every question.
    """

    def __init__(
        self,
        *,
        root: str | Path | None = None,
        embedder_factory=None,
        model: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        self._root = Path(root) if root is not None else None
        self._embedder_factory = embedder_factory
        self.model_name = model
        self.batch_size = int(batch_size)
        self._embedders: dict[str, object] = {}
        self._index: VisualIndex | None = None
        self._index_loaded = False
        self._lock = threading.RLock()
        # The outcome of the most recent build (summary or {"unavailable": reason}),
        # so the upload API can report whether page images were embedded or skipped.
        self.last_visual: dict | None = None

    def root(self) -> Path:
        return self._root if self._root is not None else paths.visual_dir()

    def configured_model(self) -> str:
        """Explicitly constructed model wins; otherwise the saved setting."""
        if self.model_name:
            return self.model_name
        value = str(settings.get("vision_model", DEFAULT_MODEL) or "").strip()
        return value or DEFAULT_MODEL

    def check_available(self) -> None:
        """Fail early when no configured/discovered interpreter has the vision stack."""
        selected, _info, attempts = vision_env.select_interpreter()
        if selected is None:
            configured = str(settings.get("vision_python", "") or "").strip()
            raise VisualUnavailable(
                vision_env.unavailable_message(attempts, configured=configured)
            )

    def embedder(self, model_name: str | None = None):
        name = model_name or self.configured_model()
        with self._lock:
            encoder = self._embedders.get(name)
            if encoder is None:
                if self._embedder_factory is None:
                    device = str(settings.get("vision_device", "auto") or "auto")
                    encoder = ColSmolEmbedder(name, device=device)
                else:
                    encoder = self._embedder_factory(name)
                self._embedders[name] = encoder
            return encoder

    def invalidate(self) -> None:
        """Forget the loaded page index after a build, removal or library swap."""
        with self._lock:
            self._index = None
            self._index_loaded = False

    def reset(self) -> None:
        """Drop cached embedders/processes and the index after vision settings change."""
        with self._lock:
            for encoder in self._embedders.values():
                close = getattr(encoder, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
            self._embedders.clear()
            self.invalidate()

    def load_index(self) -> VisualIndex:
        with self._lock:
            if self._index is not None:
                return self._index
            index = VisualIndex.load(self.root())
            self._index = index
            self._index_loaded = True
            return index

    def search_index(self) -> VisualIndex | None:
        """The cached index, or None when no page images are built yet.

        A missing root or a root with no built document is the normal
        "image index not built" case and degrades to text retrieval. A document
        folder that is present but unreadable raises ``VisualError`` so a
        damaged image index is reported rather than silently ignored.
        """
        with self._lock:
            if self._index_loaded:
                return self._index
            self._index_loaded = True
            root = self.root()
            if not root.is_dir():
                self._index = None
                return None
            built = False
            for folder in root.iterdir():
                if not folder.is_dir():
                    continue
                if (folder / "meta.json").is_file() and any(
                    folder.glob("p*.npy")
                ):
                    built = True
                    break
            if not built:
                self._index = None
                return None
            self._index = VisualIndex.load(root)
            return self._index

    def search_components(self):
        """``(VisualIndex, embedder)`` for retrieval, or ``(None, None)``.

        A missing image index or a missing vision runtime degrades to text
        retrieval; it must not prevent a session from answering. A corrupt or
        mixed-model image index raises instead of being hidden.
        """
        visual = self.search_index()
        if visual is None:
            return None, None
        model = visual.model()
        configured = self.configured_model()
        if configured != model:
            log.warning(
                "page-image index was built with %r but the selected image model is %r; "
                "rebuild the page-image index to search images with the new model",
                model,
                configured,
            )
            return None, None
        try:
            return visual, self.embedder(model)
        except VisualUnavailable as exc:
            log.warning("page-image retrieval unavailable: %s", exc)
            return None, None

    def _model_for_build(self, root: Path | None = None) -> str:
        """Use the model already in the image index so uploads cannot mix models."""
        folder = root if root is not None else self.root()
        has_documents = folder.is_dir() and any(
            (path / "meta.json").is_file() for path in folder.iterdir() if path.is_dir()
        )
        configured = self.configured_model()
        if not has_documents:
            return configured
        existing = VisualIndex.load(folder)
        try:
            # The model already in the live index wins, so uploads can only
            # add pages compatible with what is installed. A Settings model
            # change needs an explicit rebuild; search_components() degrades
            # until then instead of mixing models.
            return existing.model()
        except VisualError as exc:
            raise VisualError(
                "the page-image index mixes models; rebuild it from Settings -> "
                "Page-image retrieval (or run `pixeloPDF rebuild-visual --force`) "
                "before adding more pages"
            ) from exc

    def build(
        self,
        pdf_path: str | Path,
        *,
        doc_id: str,
        pages: list[int] | None = None,
        progress=None,
        confirm=None,
        force: bool = False,
        root: str | Path | None = None,
    ) -> dict:
        self.last_visual = None
        # Always check the live index for its model; a staged build still has
        # to produce vectors the installed index can compare against.
        model = self._model_for_build(self.root())
        target = Path(root) if root is not None else self.root()
        try:
            summary = build_document(
                pdf_path,
                doc_id=doc_id,
                pages=pages,
                root=target,
                batch_size=self.batch_size,
                force=force,
                embedder=self.embedder(model),
                progress=progress,
                confirm=confirm,
            )
        except VisualUnavailable as exc:
            self.last_visual = {"unavailable": str(exc)}
            raise
        else:
            self.last_visual = dict(summary)
            return summary
        finally:
            if root is None:
                self.invalidate()

    def remove(self, doc_id: str) -> None:
        """Drop one document's page vectors, e.g. when an upload is removed."""
        folder = self.root() / doc_id
        if folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)
        self.invalidate()
