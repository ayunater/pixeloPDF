"""Adding a user's PDF: chunking, the registry, conflicts and the no-text refusal."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src import embed, library
from src.visual import VisualError, VisualUnavailable
from tests.helpers import make_pdf


def fake_index(model: str = "test-model") -> embed.VectorIndex:
    return embed.VectorIndex(
        chunk_ids=[],
        vectors=np.zeros((0, 2), dtype=np.float32),
        model=model,
        chunks_sha256="hash",
        built_at="now",
    )


class FakeVisual:
    def __init__(self, root: Path, *, error: Exception | None = None) -> None:
        self.root_path = root
        self.error = error
        self.calls: list[dict] = []
        self.invalidations = 0
        self.fail_on_page: int | None = None

    def root(self) -> Path:
        return self.root_path

    def invalidate(self) -> None:
        self.invalidations += 1

    def build(
        self,
        pdf_path,
        *,
        doc_id,
        pages=None,
        progress=None,
        confirm=None,
        force=False,
        root=None,
    ):
        self.calls.append(
            {
                "pdf": Path(pdf_path),
                "doc_id": doc_id,
                "pages": list(pages) if pages is not None else None,
                "force": force,
                "root": Path(root) if root is not None else None,
            }
        )
        if self.error is not None:
            raise self.error
        target = Path(root) / doc_id
        target.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": 1,
            "doc_id": doc_id,
            "model": "fake-colsmol",
            "pages": len(pages or []),
            "dim": 4,
        }
        (target / "meta.json").write_text(
            __import__("json").dumps(meta), encoding="utf-8"
        )
        page_list = list(pages or [])
        built = 0
        for number, page in enumerate(page_list, start=1):
            if self.fail_on_page == page:
                raise RuntimeError("stopped mid-build")
            (target / f"p{page:04d}.npy").write_bytes(b"fake")
            built += 1
            if progress is not None:
                progress(page, len(page_list), 0.01)
        return {
            "doc_id": doc_id,
            "model": "fake-colsmol",
            "pages": len(page_list),
            "built": built,
            "skipped": 0,
            "stopped": False,
            "dim": 4,
            "seconds": 0.0,
        }


class LibraryTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.chunks = self.tmp / "chunks"
        self.vectors = self.tmp / "vectors"
        self.registry = self.tmp / "index"
        self.visual_root = self.tmp / "visual"
        self.visual = FakeVisual(self.visual_root)

    def add(self, path: Path, **kwargs):
        with mock.patch(
            "src.library.embed.build_file", return_value=(fake_index(), "built")
        ):
            return library.add_pdf(
                path,
                chunks_root=self.chunks,
                vectors_root=self.vectors,
                registry_root=self.registry,
                visual=self.visual,
                **kwargs,
            )

    def test_a_pdf_is_chunked_indexed_and_recorded(self) -> None:
        pdf = make_pdf(self.tmp / "my-paper.pdf", ["alpha " * 600, "beta " * 600])

        document, chunks, status = self.add(pdf)

        self.assertEqual(status, "built")
        self.assertGreater(chunks, 0)
        chunk_file = self.chunks / f"{document.sha256[:12]}.jsonl"
        self.assertTrue(chunk_file.is_file())
        entry = library.read_registry(self.registry)[document.doc_id]
        self.assertEqual(entry["chunks"], chunks)
        self.assertEqual(entry["sha256"], document.sha256)
        self.assertEqual(Path(entry["path"]), pdf.resolve())
        self.assertEqual(
            entry["visual"],
            {
                "model": "fake-colsmol",
                "pages": 2,
                "built": 2,
                "skipped": 0,
                "dim": 4,
            },
        )
        self.assertTrue((self.visual_root / document.doc_id / "meta.json").is_file())
        call = self.visual.calls[-1]
        self.assertEqual(call["doc_id"], document.doc_id)
        self.assertEqual(call["pages"], [1, 2])
        # Built in a staging folder, then moved into the real visual root.
        self.assertNotEqual(call["root"], self.visual_root)
        self.assertFalse(call["root"].exists())

    def test_visual_progress_is_reported_per_page(self) -> None:
        pdf = make_pdf(self.tmp / "my-paper.pdf", ["alpha " * 600, "beta " * 600])
        seen: list[tuple[int, int]] = []

        self.add(pdf, visual_progress=lambda done, total: seen.append((done, total)))

        self.assertEqual(seen, [(0, 2), (1, 2), (2, 2)])

    def test_visual_failure_rolls_back_text_files_and_keeps_old_visual(self) -> None:
        pdf = make_pdf(self.tmp / "my-paper.pdf", ["alpha " * 600])
        old = self.visual_root / "my-paper"
        old.mkdir(parents=True)
        (old / "meta.json").write_text('{"old": true}', encoding="utf-8")
        self.visual.error = VisualError("encoder failed")

        with self.assertRaises(library.LibraryError) as caught:
            self.add(pdf)

        self.assertIn("page-image indexing failed", str(caught.exception))
        self.assertEqual(list(self.chunks.glob("*.jsonl")), [])
        self.assertEqual(list(self.vectors.glob("*.npz")), [])
        self.assertEqual(library.read_registry(self.registry), {})
        self.assertEqual((old / "meta.json").read_text(encoding="utf-8"), '{"old": true}')
        self.assertEqual(list(self.tmp.glob(".visual-stage-*")), [])

    def test_missing_visual_runtime_degrades_to_text_only_and_records_why(self) -> None:
        pdf = make_pdf(self.tmp / "my-paper.pdf", ["alpha " * 600])
        self.visual.error = VisualUnavailable(
            "page-image retrieval needs torch; open Settings -> Page-image retrieval"
        )

        document, chunks, status = self.add(pdf)

        self.assertEqual(status, "built")
        self.assertGreater(chunks, 0)
        self.assertEqual(len(list(self.chunks.glob("*.jsonl"))), 1)
        entry = library.read_registry(self.registry)[document.doc_id]
        self.assertEqual(entry["chunks"], chunks)
        self.assertEqual(entry["visual"]["model"], None)
        self.assertEqual(entry["visual"]["pages"], 0)
        self.assertEqual(entry["visual"]["built"], 0)
        self.assertIn("Settings -> Page-image retrieval", entry["visual"]["unavailable"])
        self.assertFalse((self.visual_root / document.doc_id).exists())
        self.assertEqual(list(self.tmp.glob(".visual-stage-*")), [])

    def test_cancel_during_visual_indexing_rolls_back_and_reports_cancel(self) -> None:
        pdf = make_pdf(self.tmp / "my-paper.pdf", ["alpha " * 600, "beta " * 600])
        self.visual.fail_on_page = 2

        with self.assertRaises(RuntimeError):
            self.add(pdf)

        self.assertEqual(list(self.chunks.glob("*.jsonl")), [])
        self.assertEqual(list(self.vectors.glob("*.npz")), [])
        self.assertEqual(library.read_registry(self.registry), {})
        self.assertEqual(list(self.visual_root.iterdir()), [])
        self.assertEqual(list(self.tmp.glob(".visual-stage-*")), [])

    def test_registry_write_failure_restores_previous_text_and_visual_files(self) -> None:
        pdf = make_pdf(self.tmp / "my-paper.pdf", ["alpha " * 600])
        document, _, _ = self.add(pdf)
        chunk_file = self.chunks / f"{document.sha256[:12]}.jsonl"
        vector_file = self.vectors / f"{document.sha256[:12]}.npz"
        visual_meta = self.visual_root / document.doc_id / "meta.json"
        visual_meta.write_text('{"old": true}', encoding="utf-8")
        old_chunks = chunk_file.read_bytes()
        vector_file.parent.mkdir(parents=True, exist_ok=True)
        vector_file.write_bytes(b"old-vectors")
        old_vectors = vector_file.read_bytes()
        old_registry = library.read_registry(self.registry)

        with mock.patch(
            "src.library.write_registry", side_effect=OSError("disk full")
        ):
            with self.assertRaises(OSError):
                self.add(pdf)

        self.assertEqual(chunk_file.read_bytes(), old_chunks)
        self.assertEqual(vector_file.read_bytes(), old_vectors)
        self.assertEqual(visual_meta.read_text(encoding="utf-8"), '{"old": true}')
        self.assertEqual(library.read_registry(self.registry), old_registry)
        self.assertEqual(list(self.tmp.glob(".visual-stage-*")), [])

    def test_a_cancelled_embedding_leaves_no_chunk_file_or_registry_entry(self) -> None:
        pdf = make_pdf(self.tmp / "my-paper.pdf", ["alpha " * 600])

        def cancel(chunk_file, *, progress=None, **kwargs):
            progress(1, 2)
            raise RuntimeError("cancelled")

        with mock.patch("src.library.embed.build_file", side_effect=cancel):
            with self.assertRaises(RuntimeError):
                library.add_pdf(
                    pdf,
                    chunks_root=self.chunks,
                    vectors_root=self.vectors,
                    registry_root=self.registry,
                    progress=lambda done, total: None,
                )

        self.assertEqual(list(self.chunks.glob("*.jsonl")), [])
        self.assertEqual(library.read_registry(self.registry), {})

    def test_adding_the_same_bytes_twice_keeps_one_entry(self) -> None:
        pdf = make_pdf(self.tmp / "paper.pdf", ["alpha " * 600])

        first = self.add(pdf)
        second = self.add(pdf)

        self.assertEqual(first[1], second[1])
        self.assertEqual(len(library.read_registry(self.registry)), 1)

    def test_two_pdfs_with_the_same_name_are_refused(self) -> None:
        first_dir = self.tmp / "one"
        second_dir = self.tmp / "two"
        first_dir.mkdir()
        second_dir.mkdir()
        make_pdf(first_dir / "paper.pdf", ["from the first file"])
        make_pdf(second_dir / "paper.pdf", ["from the second file"])
        self.add(first_dir / "paper.pdf")

        with self.assertRaises(library.LibraryError) as caught:
            self.add(second_dir / "paper.pdf")

        self.assertIn("already used", str(caught.exception))

    def test_a_pdf_with_no_text_is_refused_with_a_reason(self) -> None:
        pdf = make_pdf(self.tmp / "scan.pdf", ["", ""])

        with self.assertRaises(library.LibraryError) as caught:
            self.add(pdf)

        self.assertIn("no extractable text", str(caught.exception))
        self.assertIn("scanned", str(caught.exception))

    def test_a_missing_file_is_refused(self) -> None:
        with self.assertRaises(library.LibraryError):
            self.add(self.tmp / "nope.pdf")

    def test_remove_deletes_an_imported_document(self) -> None:
        pdf = make_pdf(self.tmp / "paper.pdf", ["alpha " * 600])
        document, _, _ = self.add(pdf)

        removed = library.remove_document(
            document.doc_id,
            chunks_root=self.chunks,
            vectors_root=self.vectors,
            registry_root=self.registry,
            visual_root=self.visual_root,
        )

        self.assertEqual(removed, document.doc_id)
        self.assertFalse((self.chunks / f"{document.sha256[:12]}.jsonl").is_file())
        self.assertFalse((self.visual_root / document.doc_id).exists())
        self.assertNotIn(document.doc_id, library.read_registry(self.registry))

    def test_remove_refuses_a_document_it_did_not_add(self) -> None:
        with self.assertRaises(library.LibraryError) as caught:
            library.remove_document(
                "ostep-cpu-intro",
                chunks_root=self.chunks,
                vectors_root=self.vectors,
                registry_root=self.registry,
            )

        self.assertIn("data/sources.json", str(caught.exception))

    def test_a_corrupt_registry_is_an_error_not_an_empty_library(self) -> None:
        self.registry.mkdir()
        library.registry_file(self.registry).write_text("{not json", encoding="utf-8")

        with self.assertRaises(library.LibraryError):
            library.read_registry(self.registry)


if __name__ == "__main__":
    unittest.main()
