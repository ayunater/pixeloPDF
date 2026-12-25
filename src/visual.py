"""Find a page by what it looks like: ColSmol page images, scored with MaxSim.

Why a second index
------------------
Text retrieval ranks pages by their words. A diagram that carries the answer
has almost none of its own: the process state-transition figure on
``ostep-cpu-intro`` p6 is 17 vector drawing paths, 0 embedded images, and its
meaning lives in boxes and arrows. The prose around it says "Figure 4.2 shows
the states", which is a description of the figure, not the figure. So the
second stage renders the page and encodes the pixels.

How it works
------------
``src.pageimage`` already renders and caches a page; this module encodes the
PNG with a ColSmol multi-vector model. Instead of one vector per page, the
model returns about 871 patch vectors of 128 dimensions. A question becomes a
few dozen query vectors. The score is MaxSim: for every query patch take its
best dot product against any page patch, then sum. That late interaction is
what the ColSmol checkpoints are trained for, and it is why a question about
the shape of a diagram can match a page whose words do not name it.

Why the score is not fused with cosine
--------------------------------------
MaxSim is not a cosine and not on the same scale. The same page scored 17.41
under ColSmol-500M and 17.40 under 256M, and the same model in two dtypes
differed by 0.03, so a shared threshold or a fused weight would be a number
with no meaning. This stays a separate ranker: it answers "which pages look
like this question", and the text index still answers everything else.

Cost, measured on the development laptop (8 logical CPUs, no GPU, CPU torch)
----------------------------------------------------------------------------
* ColSmol-500M on CPU fp32: model load 10 s, query encode 0.14 s, one
  120-DPI page 11.6-13.3 s (two encodes) - the image processor resizes to
  a fixed patch grid, so DPI barely matters
* the same model on Intel Arc 140V XPU (torch 2.16.0+xpu, bf16, driver
  32.0.101.9261): load about 4.5-5 s, warm query 0.08 s, one page
  0.46-0.90 s including a 2-page batch in a 35-page run (about 17-35x
  faster than CPU). CUDA uses the same path (bf16 when supported, else
  fp16) but was not measured on NVIDIA hardware here
* 1,135 x 128 float16 per page = 284 KB, so the 1,712 corpus pages are
  ~500 MB and on XPU a tens-of-minutes job instead of roughly 6 hours

The device defaults to the best available one (xpu, cuda, cpu) and the
dtype follows it (bf16 on xpu, bf16/fp16 on cuda, fp32 on cpu). ``--device``
and ``--dtype`` override that.

Indexing is therefore an offline, resumable job
(``src.rebuild`` and Settings -> Page-image retrieval): a page is written to its own file, so a
killed run continues where it stopped. The builder can pass several rendered
pages per encoder call (``--batch-size``, default 2); a batch of 2 measured
13.9 s/page on CPU fp32 on 16 Dec against 12.4 s/page for one page, so
batching is for the per-batch pause, not speed. Searching is fast - the
query is 24 patches and each document is
a block matmul.

    python -m src.visual "what states can a process be in"
    python -m src.visual --docs
"""

from __future__ import annotations

import argparse
import atexit
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src import paths, settings, vision_env
from src.loader import doc_id_for, file_sha256
from src.pageimage import PageImageError, render_page

log = logging.getLogger(__name__)

DEFAULT_MODEL = "vidore/colSmol-500M"
DEFAULT_DPI = 120
DEFAULT_BATCH_SIZE = 2
FORMAT = 1
META_FILE = "meta.json"
# One page is ~1,135 x 128 float16 for 500M; scoring a whole 557-page document at once
# would hold ~250 MB of float32 for the matmul. Blocks keep the peak flat
# without changing the result.
BLOCK_PAGES = 128


class VisualError(Exception):
    """No usable image index, or a page that cannot be encoded."""


class VisualUnavailable(VisualError):
    """The optional vision runtime is not installed in this environment."""


def _check_matrix(value: np.ndarray, what: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 2:
        raise VisualError(f"{what} vectors must be 2-D, got shape {array.shape}")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise VisualError(f"{what} vectors are empty (shape {array.shape})")
    return array


def max_sim(query: np.ndarray, page: np.ndarray) -> float:
    """ColBERT late interaction: sum over query patches of the best page match.

    A page that contains every query patch scores higher than one that matches
    only half the question, which a single pooled vector cannot express.
    """
    q = _check_matrix(query, "query")
    v = _check_matrix(page, "page")
    if q.shape[1] != v.shape[1]:
        raise VisualError(
            f"query vectors have {q.shape[1]} dimensions, page vectors have {v.shape[1]}"
        )
    return float((q @ v.T).max(axis=1).sum())


DEVICE_CHOICES = ("auto", "xpu", "cuda", "cpu")
DTYPE_CHOICES = ("auto", "float32", "float16", "bfloat16")
_XPU_ADAPTER_DLLS = ("ur_adapter_level_zero.dll", "ur_adapter_level_zero_v2.dll")


def _add_frozen_runtime_to_path() -> None:
    """Let the bundled XPU runtime find its dynamically loaded adapters.

    PyInstaller's onedir app puts torch's runtime DLLs in ``_internal``
    (``paths.resource_root()``), not in ``<prefix>/Library/bin``. torch's own
    Windows startup adds ``<prefix>/Library/bin`` to ``PATH`` so Unified Runtime
    can find ``ur_adapter_level_zero.dll`` by name; in the frozen app that
    directory does not exist, so ``torch.xpu.is_available()`` silently returned
    False and page-image encoding fell back to CPU. Prepend the bundle folder,
    just as torch does for a source checkout.
    """
    if not getattr(sys, "frozen", False):
        return
    root = paths.resource_root()
    if not any((root / name).is_file() for name in _XPU_ADAPTER_DLLS):
        return
    entries = [entry for entry in os.environ.get("PATH", "").split(os.pathsep) if entry]
    target = os.path.normcase(os.path.normpath(str(root)))
    if any(os.path.normcase(os.path.normpath(entry)) == target for entry in entries):
        return
    os.environ["PATH"] = os.pathsep.join([str(root), *entries])


def _device_available(torch, name: str) -> bool:
    """Can this torch build actually run on ``name``?"""
    try:
        if name == "xpu":
            xpu = getattr(torch, "xpu", None)
            return bool(xpu is not None and xpu.is_available())
        if name == "cuda":
            cuda = getattr(torch, "cuda", None)
            return bool(cuda is not None and cuda.is_available())
    except Exception:  # broken driver/runtime must fall back, not crash
        return False
    return name == "cpu"


def resolve_runtime(torch, device: str = "auto", dtype: str = "auto") -> tuple[str, str]:
    """Pick the torch device and dtype as ``(device, dtype_name)``.

    Auto prefers XPU, then CUDA, then CPU. The dtype follows the device so a
    GPU gets bf16/fp16 and CPU keeps fp32. Explicit requests are honoured or
    refused with an actionable error; they never silently fall back.
    """
    wanted_device = str(device or "auto").strip().lower()
    if wanted_device not in DEVICE_CHOICES:
        raise VisualError(
            f"unknown device {device!r}; choose one of {', '.join(DEVICE_CHOICES)}"
        )
    if wanted_device == "auto":
        if _device_available(torch, "xpu"):
            resolved_device = "xpu"
        elif _device_available(torch, "cuda"):
            resolved_device = "cuda"
        else:
            resolved_device = "cpu"
    else:
        if not _device_available(torch, wanted_device):
            raise VisualError(
                f"device {wanted_device!r} was requested but torch "
                f"{getattr(torch, '__version__', '?')} cannot use it; install "
                "the matching PyTorch build for this interpreter (see Settings -> "
                "Page-image retrieval) or use --device cpu"
            )
        resolved_device = wanted_device

    wanted_dtype = str(dtype or "auto").strip().lower()
    if wanted_dtype == "auto":
        if resolved_device == "xpu":
            resolved_dtype = "bfloat16"
        elif resolved_device == "cuda":
            try:
                supports_bf16 = bool(torch.cuda.is_bf16_supported())
            except Exception:
                supports_bf16 = False
            resolved_dtype = "bfloat16" if supports_bf16 else "float16"
        else:
            resolved_dtype = "float32"
    else:
        if wanted_dtype not in DTYPE_CHOICES[1:]:
            raise VisualError(
                f"unknown dtype {dtype!r}; choose one of {', '.join(DTYPE_CHOICES)}"
            )
        resolved_dtype = wanted_dtype
    return resolved_device, resolved_dtype


def _as_array(item) -> np.ndarray:
    """A torch tensor or list from the encoder as a float32 patch matrix."""
    if hasattr(item, "detach"):
        item = item.detach().cpu().float().numpy()
    array = np.asarray(item, dtype=np.float32)
    if array.ndim != 2:
        raise VisualError(
            f"the encoder returned a {array.ndim}-D array; expected patches x dimensions"
        )
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise VisualError("the encoder returned an empty vector")
    return array


class _WorkerGone(Exception):
    """The inventory worker process exited or broke the protocol."""


_LIVE_EMBEDDERS: set = set()


def _close_live_embedders() -> None:
    for embedder in list(_LIVE_EMBEDDERS):
        try:
            embedder.close()
        except Exception:
            pass


atexit.register(_close_live_embedders)


class ColSmolEmbedder:
    """ColSmol encoder run as a worker process under a user-managed Python.

    The frozen app no longer bundles PyTorch or the ColSmol weights, and its
    own bundled Python cannot import the user's torch in-process. Instead an
    interpreter chosen in Settings (``vision_python``; auto-detected when empty)
    runs ``src/vision_worker.py`` with JSON lines on stdin/stdout, and vectors
    come back in a temporary ``.npz``. Nothing heavy is imported or spawned at
    construction: the worker starts lazily on ``load()``/first encode and is
    shared by all calls to this embedder. ``python`` and ``worker_script`` are
    injectable for tests.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        device: str = "auto",
        dtype: str = "auto",
        python: str | None = None,
        worker_script: str | Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = str(device or "auto").strip().lower()
        self.dtype = str(dtype or "auto").strip().lower()
        self._requested_device = self.device
        self._requested_dtype = self.dtype
        self.python = python
        self._worker_script = Path(worker_script) if worker_script is not None else None
        self._model = None
        self._process: subprocess.Popen | None = None
        self._python_path = ""
        self._stderr_lines: deque[str] = deque(maxlen=40)
        self._stderr_lock = threading.Lock()
        self._stderr_thread: threading.Thread | None = None
        self._lock = threading.RLock()
        _LIVE_EMBEDDERS.add(self)

    # -- process lifecycle -------------------------------------------------

    def _script_path(self) -> Path:
        return self._worker_script if self._worker_script is not None else paths.vision_worker()

    def _choose_python(self) -> str:
        if self.python is not None:
            candidate = Path(str(self.python)).expanduser()
            if not candidate.is_file():
                raise VisualUnavailable(
                    vision_env.unavailable_message(
                        [
                            {
                                "python": str(candidate),
                                "ok": False,
                                "error": f"interpreter not found: {candidate}",
                            }
                        ],
                        configured=str(self.python),
                    )
                )
            return str(candidate)

        configured = str(settings.get("vision_python", "") or "").strip()
        if configured:
            candidate = Path(configured).expanduser()
            if not candidate.is_file():
                raise VisualUnavailable(
                    vision_env.unavailable_message(
                        [
                            {
                                "python": str(candidate),
                                "ok": False,
                                "error": f"interpreter not found: {candidate}",
                            }
                        ],
                        configured=configured,
                    )
                )
            return str(candidate)

        selected, _info, attempts = vision_env.select_interpreter("", refresh=False)
        if selected is None:
            raise VisualUnavailable(
                vision_env.unavailable_message(attempts, configured=configured)
            )
        return selected

    def _stderr_tail(self) -> str:
        with self._stderr_lock:
            lines = [line for line in self._stderr_lines if line]
        return " | ".join(lines[-6:])[-600:]

    def _drain_stderr(self, process: subprocess.Popen) -> None:
        try:
            stream = process.stderr
            if stream is None:
                return
            for line in stream:
                text = str(line).rstrip()
                if not text:
                    continue
                with self._stderr_lock:
                    self._stderr_lines.append(text)
        except Exception:
            pass

    def _start_worker(self) -> None:
        script = self._script_path()
        if not script.is_file():
            raise VisualUnavailable(
                f"the vision worker script is missing at {script}; reinstall the app "
                "or run from the project checkout"
            )
        python = self._choose_python()
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        try:
            process = subprocess.Popen(
                [python, "-u", str(script)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=int(getattr(subprocess, "CREATE_NO_WINDOW", 0)),
            )
        except OSError as exc:
            raise VisualUnavailable(
                vision_env.unavailable_message(
                    [
                        {
                            "python": python,
                            "ok": False,
                            "error": f"cannot start interpreter: {exc}",
                        }
                    ],
                    configured=python if self.python else "",
                )
            ) from exc
        self._process = process
        self._python_path = python
        self._stderr_lines.clear()
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(process,), daemon=True, name="vision-stderr"
        )
        self._stderr_thread.start()

    def _stop_worker(self) -> None:
        process = self._process
        self._process = None
        self._model = None
        if process is None:
            return
        try:
            if process.stdin is not None and not process.stdin.closed:
                if process.poll() is None:
                    process.stdin.write('{"op":"shutdown"}\n')
                    process.stdin.flush()
                process.stdin.close()
        except Exception:
            pass
        try:
            process.wait(timeout=3)
        except Exception:
            try:
                process.kill()
                process.wait(timeout=2)
            except Exception:
                pass
        for stream in (process.stdout, process.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass
        thread = self._stderr_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1)
        self._stderr_thread = None

    def close(self) -> None:
        with self._lock:
            self._stop_worker()
        _LIVE_EMBEDDERS.discard(self)

    def _request(self, payload: dict) -> dict:
        process = self._process
        if process is None or process.poll() is not None:
            raise _WorkerGone(
                "the vision worker is not running"
                + (f" ({self._stderr_tail()})" if self._stderr_tail() else "")
            )
        try:
            assert process.stdin is not None and process.stdout is not None
            process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            process.stdin.flush()
        except (OSError, ValueError) as exc:
            raise _WorkerGone(f"cannot write to the vision worker: {exc}") from exc
        try:
            line = process.stdout.readline()
        except (OSError, ValueError) as exc:
            raise _WorkerGone(f"cannot read from the vision worker: {exc}") from exc
        if not line:
            code = process.poll()
            tail = self._stderr_tail()
            self._stop_worker()
            raise _WorkerGone(
                f"the vision worker exited (code {code})"
                + (f": {tail}" if tail else "")
            )
        try:
            reply = json.loads(line)
        except json.JSONDecodeError as exc:
            tail = self._stderr_tail()
            raise _WorkerGone(
                f"the vision worker wrote something that is not JSON: {exc}"
                + (f" ({tail})" if tail else "")
            ) from exc
        if not isinstance(reply, dict):
            raise _WorkerGone("the vision worker returned a non-object reply")
        return reply

    def _check(self, response: dict) -> dict:
        if response.get("ok"):
            return response
        error = str(response.get("error") or "the vision worker failed")
        if response.get("code") == "unavailable":
            raise VisualUnavailable(
                vision_env.unavailable_message(
                    [{"python": self._python_path or "python", "ok": False, "error": error}],
                    configured=str(self.python or settings.get("vision_python", "") or ""),
                )
            )
        raise VisualError(error)

    def _hf_cache(self) -> dict:
        """The cache home and offline choice for this embedder's image model."""
        cache = vision_env.resolve_vision_cache(self.model_name)
        if cache.get("error") and not cache.get("exists"):
            raise VisualUnavailable(
                f"{cache['error']} Use Settings -> Page-image retrieval to fix the cache folder."
            )
        return cache

    def _hf_home(self) -> str:
        return str(self._hf_cache()["path"])

    def _hf_offline(self) -> bool:
        return bool(self._hf_cache()["offline"])

    # -- protocol ----------------------------------------------------------

    def load(self):
        with self._lock:
            if (
                self._model is not None
                and self._process is not None
                and self._process.poll() is None
            ):
                return self._model
            self._stop_worker()
            self._start_worker()
            try:
                cache = self._hf_cache()
                response = self._request(
                    {
                        "op": "load",
                        "model": self.model_name,
                        "device": self._requested_device,
                        "dtype": self._requested_dtype,
                        "hf_home": str(cache["path"]),
                        "hf_offline": bool(cache["offline"]),
                    }
                )
                self._check(response)
            except _WorkerGone as exc:
                tail = self._stderr_tail()
                self._stop_worker()
                detail = str(exc) if not tail or tail in str(exc) else f"{exc} ({tail})"
                raise VisualUnavailable(
                    vision_env.unavailable_message(
                        [
                            {
                                "python": self._python_path or "python",
                                "ok": False,
                                "error": detail,
                            }
                        ],
                        configured=str(self.python or settings.get("vision_python", "") or ""),
                    )
                ) from exc
            except (VisualUnavailable, VisualError):
                self._stop_worker()
                raise
            self.device = str(response.get("device") or self.device)
            self.dtype = str(response.get("dtype") or self.dtype)
            self._model = self._process
            log.info(
                "page-image encoder worker ready: python=%s device=%s dtype=%s",
                self._python_path,
                self.device,
                self.dtype,
            )
            return self._model

    def _load(self):
        return self.load()

    def _encode(self, kind: str, field_name: str, items: list[str]) -> list[np.ndarray]:
        values = [str(item) for item in items]
        if not values:
            return []
        with self._lock:
            self.load()
            directory = Path(tempfile.mkdtemp(prefix="pixelo-vision-"))
            output = directory / "vectors.npz"
            try:
                try:
                    cache = self._hf_cache()
                    response = self._request(
                        {
                            "op": "encode",
                            "kind": kind,
                            field_name: values,
                            "model": self.model_name,
                            "device": self._requested_device,
                            "dtype": self._requested_dtype,
                            "hf_home": str(cache["path"]),
                            "hf_offline": bool(cache["offline"]),
                            "out": str(output),
                        }
                    )
                    self._check(response)
                except _WorkerGone as exc:
                    self._stop_worker()
                    raise VisualError(f"the vision worker stopped: {exc}") from exc
                except (VisualUnavailable, VisualError):
                    if self._process is not None and self._process.poll() is not None:
                        self._stop_worker()
                    raise
                count = int(response.get("count") or 0)
                if count != len(values):
                    raise VisualError(
                        f"the vision worker returned {count} arrays for {len(values)} inputs"
                    )
                try:
                    with np.load(output, allow_pickle=False) as data:
                        arrays = [
                            np.asarray(data[str(index)], dtype=np.float32)
                            for index in range(count)
                        ]
                except (OSError, ValueError, KeyError) as exc:
                    raise VisualError(
                        f"cannot read vectors returned by the vision worker: {exc}"
                    ) from exc
            finally:
                shutil.rmtree(directory, ignore_errors=True)
            result: list[np.ndarray] = []
            for array in arrays:
                result.append(_as_array(array))
            return result

    def encode_query(self, texts) -> list[np.ndarray]:
        return self._encode("query", "texts", list(texts))

    def encode_document(self, images) -> list[np.ndarray]:
        return self._encode("document", "images", list(images))


@dataclass(frozen=True)
class VisualHit:
    """One page put forward by its image, with a MaxSim score."""

    doc_id: str
    page: int
    score: float


def _write_json(path: Path, data: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _page_path(directory: Path, page: int) -> Path:
    return directory / f"p{page:04d}.npy"


def _save_vectors(path: Path, vectors: np.ndarray) -> None:
    """Write a page's vectors so a crash leaves no half-written file."""
    temporary = path.with_name("." + path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, vectors.astype(np.float16, copy=False))
    os.replace(temporary, path)


@dataclass
class VisualDocument:
    """One document's pages, as patch vectors on disk and, once used, in memory."""

    doc_id: str
    model: str
    dpi: int
    sha256: str
    pages: list[int]
    directory: Path
    _vectors: dict[int, np.ndarray] | None = field(default=None, repr=False)

    def vectors(self) -> dict[int, np.ndarray]:
        if self._vectors is None:
            loaded: dict[int, np.ndarray] = {}
            for page in self.pages:
                loaded[page] = np.load(_page_path(self.directory, page), allow_pickle=False)
            self._vectors = loaded
        return self._vectors

    def scores(self, query: np.ndarray) -> tuple[list[int], np.ndarray]:
        """MaxSim for every page, in page order."""
        vectors = self.vectors()
        pages = self.pages
        result = np.empty(len(pages), dtype=np.float64)

        for start in range(0, len(pages), BLOCK_PAGES):
            block = pages[start : start + BLOCK_PAGES]
            arrays = [vectors[page] for page in block]
            if query.shape[1] != arrays[0].shape[1]:
                raise VisualError(
                    f"{self.doc_id} was built with {arrays[0].shape[1]}-dimension vectors, "
                    f"the encoder produced {query.shape[1]}"
                )
            if len({array.shape[0] for array in arrays}) == 1:
                # Same patch count, so the whole block is one matmul. The
                # reshape is page-major, patch-minor, and the max is over
                # patches per query token, then summed over query tokens.
                stacked = np.stack(arrays).astype(np.float32)
                sims = stacked.reshape(-1, stacked.shape[2]) @ query.T
                sims = sims.reshape(len(arrays), stacked.shape[1], query.shape[0])
                result[start : start + len(block)] = sims.max(axis=1).sum(axis=1)
            else:
                for offset, array in enumerate(arrays):
                    result[start + offset] = max_sim(query, array)
        return pages, result


class VisualIndex:
    """Every page-image document on disk, loaded per document on first use."""

    def __init__(self, documents: list[VisualDocument], root: Path) -> None:
        self.root = root
        self._documents = documents

    @classmethod
    def load(
        cls, root: str | Path | None = None, *, doc_id: str | None = None
    ) -> "VisualIndex":
        directory = Path(root) if root is not None else paths.visual_dir()
        if not directory.is_dir():
            raise VisualError(
                f"no page-image index in {directory}; rebuild it from Settings -> "
                "Page-image retrieval (or run `pixeloPDF rebuild-visual --force`)"
            )

        documents: list[VisualDocument] = []
        for folder in sorted(path for path in directory.iterdir() if path.is_dir()):
            meta_file = folder / META_FILE
            if not meta_file.is_file():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise VisualError(f"cannot read {meta_file}: {exc}") from exc
            if meta.get("format") != FORMAT:
                raise VisualError(
                    f"{meta_file} is format {meta.get('format')!r}, this build reads "
                    f"{FORMAT}; rebuild the index"
                )
            pages = sorted(
                int(path.stem[1:])
                for path in folder.glob("p*.npy")
                if path.stem[1:].isdigit()
            )
            if not pages:
                continue
            documents.append(
                VisualDocument(
                    doc_id=meta["doc_id"],
                    model=meta["model"],
                    dpi=int(meta["dpi"]),
                    sha256=meta.get("sha256", ""),
                    pages=pages,
                    directory=folder,
                )
            )

        if doc_id is not None:
            documents = [document for document in documents if document.doc_id == doc_id]
            if not documents:
                known = sorted(
                    path.name for path in directory.iterdir() if path.is_dir()
                )
                raise VisualError(
                    f"no page images for {doc_id!r}; built documents: "
                    + (", ".join(known) or "none")
                )
        if not documents:
            raise VisualError(
                f"{directory} has no built document; rebuild the page-image index "
                "from Settings -> Page-image retrieval (or run "
                "`pixeloPDF rebuild-visual --force`)"
            )
        return cls(documents, directory)

    def documents(self) -> list[str]:
        return sorted(document.doc_id for document in self._documents)

    def model(self) -> str:
        models = {document.model for document in self._documents}
        if len(models) != 1:
            raise VisualError(
                "the page-image index mixes models ("
                + ", ".join(sorted(models))
                + "); search one document at a time or rebuild with one model"
            )
        return models.pop()

    def search(
        self,
        question: str,
        *,
        k: int = 5,
        doc_id: str | None = None,
        embedder=None,
    ) -> list[VisualHit]:
        """Rank pages by MaxSim for one question."""
        text = question.strip()
        if not text:
            raise VisualError("question is empty")

        documents = [
            document
            for document in self._documents
            if doc_id is None or document.doc_id == doc_id
        ]
        if not documents:
            raise VisualError(
                f"no page images for {doc_id!r}; built documents: "
                + ", ".join(self.documents())
            )

        model = self.model()
        encoder = embedder if embedder is not None else ColSmolEmbedder(model)
        encoder_model = getattr(encoder, "model_name", model)
        if encoder_model != model:
            raise VisualError(
                f"the index was built with {model!r} but the encoder is {encoder_model!r}"
            )

        query = encoder.encode_query([text])[0]
        hits: list[VisualHit] = []
        for document in documents:
            pages, scores = document.scores(query)
            hits.extend(
                VisualHit(doc_id=document.doc_id, page=page, score=float(score))
                for page, score in zip(pages, scores)
            )
        hits.sort(key=lambda hit: -hit.score)
        return hits[: max(1, min(int(k), len(hits)))]


def build_document(
    pdf_path: str | Path,
    *,
    doc_id: str | None = None,
    pages: list[int] | None = None,
    dpi: int = DEFAULT_DPI,
    root: str | Path | None = None,
    cache_dir: str | Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    force: bool = False,
    embedder=None,
    progress=None,
    confirm=None,
) -> dict:
    """Encode ``pages`` of one PDF, one file per page, resuming what exists.

    Up to ``batch_size`` missing pages are rendered and passed to the encoder
    together; each page is still written to its own file. ``progress(page,
    total, seconds)`` is called once per page (batched pages share the batch
    time equally) so a long run can print an ETA. ``confirm(pages)`` is called
    before each batch and can return false to stop after the pages already
    finished. A page whose file already exists is skipped, which makes Ctrl-C
    safe: the next run continues instead of starting over.
    """
    batch_size = int(batch_size)
    if batch_size < 1:
        raise VisualError("batch size must be at least 1")
    path = Path(pdf_path)
    if not path.is_file():
        raise VisualError(f"no such PDF: {path}")
    identifier = doc_id or doc_id_for(path)
    if not identifier or any(separator in identifier for separator in ("/", "\\")):
        raise VisualError(f"unusable document id: {identifier!r}")

    directory = Path(root) if root is not None else paths.visual_dir()
    folder = paths.ensure(directory / identifier)
    meta_file = folder / META_FILE

    sha256 = file_sha256(path)
    import pymupdf

    try:
        with pymupdf.open(str(path)) as document:
            total_pages = document.page_count
    except Exception as exc:  # PyMuPDF raises its own error types
        raise VisualError(f"cannot open {path.name}: {exc}") from exc

    wanted = (
        list(range(1, total_pages + 1))
        if pages is None
        else sorted({int(page) for page in pages})
    )
    if not wanted:
        raise VisualError(f"no pages selected from {path.name}")
    out_of_range = [page for page in wanted if not 1 <= page <= total_pages]
    if out_of_range:
        raise VisualError(
            f"{path.name} has {total_pages} pages, asked for {out_of_range[:3]}"
        )

    encoder = embedder if embedder is not None else ColSmolEmbedder()
    model = getattr(encoder, "model_name", DEFAULT_MODEL)

    existing_dim = 0
    if meta_file.is_file():
        try:
            existing = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise VisualError(f"cannot read {meta_file}: {exc}") from exc
        if existing.get("format") != FORMAT:
            raise VisualError(f"{meta_file} is an older format; rebuild with --force")
        existing_dim = int(existing.get("dim", 0) or 0)
        if not force:
            if existing.get("sha256") != sha256:
                raise VisualError(
                    f"{path.name} changed since the page images were built; "
                    "rebuild with --force"
                )
            if existing.get("model") != model or int(existing.get("dpi", 0)) != dpi:
                raise VisualError(
                    f"{identifier} was built with {existing.get('model')!r} at "
                    f"{existing.get('dpi')} DPI; rebuild with --force"
                )

    meta = {
        "format": FORMAT,
        "doc_id": identifier,
        "sha256": sha256,
        "model": model,
        "dpi": dpi,
        "pages": len(wanted),
        "dim": existing_dim,
    }
    _write_json(meta_file, meta)

    started = time.perf_counter()
    built = 0
    skipped = 0
    # A resume where every page already exists must not reset the recorded
    # vector width to zero; the files are unchanged even though none was encoded.
    dim = existing_dim
    stopped = False
    batch: list[tuple[int, Path]] = []

    def encode_batch() -> None:
        nonlocal built, dim
        if not batch:
            return
        batch_started = time.perf_counter()
        vectors = encoder.encode_document(
            [str(rendered) for _, rendered in batch]
        )
        if len(vectors) != len(batch):
            listed = ", ".join(str(page) for page, _ in batch)
            raise VisualError(
                f"{identifier} pages {listed}: the encoder returned "
                f"{len(vectors)} arrays for {len(batch)} images"
            )
        seconds = (time.perf_counter() - batch_started) / len(batch)
        for (page, _), vector in zip(batch, vectors):
            array = np.asarray(vector, dtype=np.float32)
            if array.ndim != 2 or 0 in array.shape:
                raise VisualError(
                    f"{identifier} p{page}: the encoder returned shape {array.shape}"
                )
            _save_vectors(_page_path(folder, page), array)
            dim = int(array.shape[1])
            built += 1
        if progress is not None:
            for page, _ in batch:
                progress(page, len(wanted), seconds)
        batch.clear()

    for position, page in enumerate(wanted):
        target = _page_path(folder, page)
        if not force and target.is_file() and target.stat().st_size > 0:
            encode_batch()
            skipped += 1
            if progress is not None:
                progress(page, len(wanted), 0.0)
            continue

        if not batch and confirm is not None:
            upcoming: list[int] = []
            for candidate in wanted[position:]:
                candidate_path = _page_path(folder, candidate)
                if (
                    not force
                    and candidate_path.is_file()
                    and candidate_path.stat().st_size > 0
                ):
                    break
                upcoming.append(candidate)
                if len(upcoming) >= batch_size:
                    break
            if not confirm(upcoming):
                stopped = True
                break

        try:
            rendered = render_page(
                path, page, dpi=dpi, cache_dir=cache_dir, doc_id=identifier
            )
        except PageImageError as exc:
            raise VisualError(f"{identifier} p{page}: {exc}") from exc
        batch.append((page, rendered.path))
        if len(batch) >= batch_size:
            encode_batch()
    encode_batch()

    if dim:
        meta["dim"] = dim
        _write_json(meta_file, meta)

    return {
        "doc_id": identifier,
        "model": model,
        "pages": len(wanted),
        "built": built,
        "skipped": skipped,
        "stopped": stopped,
        "dim": dim,
        "seconds": round(time.perf_counter() - started, 1),
    }


def visual_pages(
    question: str,
    *,
    k: int = 5,
    index=None,
    visual: VisualIndex | None = None,
    embedder=None,
    doc_id: str | None = None,
):
    """Visual hits as ``PageHit`` objects, with the page text when there is any.

    A page with no text layer still comes back, with empty ``text``: that page
    is the reason the image index exists, and dropping it because the text
    index has no record would throw away the only result that could answer a
    "what does the figure show" question.
    """
    from src.search import PageHit, load_index  # local: keeps this module torch-free

    visual = visual if visual is not None else VisualIndex.load(doc_id=doc_id)
    text_index = index if index is not None else load_index()
    hits = visual.search(question, k=k, doc_id=doc_id, embedder=embedder)

    pages = []
    for hit in hits:
        chunk_id, text = text_index.page_text(hit.doc_id, hit.page)
        pages.append(
            PageHit(
                chunk_id=chunk_id,
                doc_id=hit.doc_id,
                page=hit.page,
                text=text,
                score=hit.score,
            )
        )
    return pages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Rank corpus pages by their image, with ColSmol MaxSim."
    )
    parser.add_argument("question", nargs="*", help="the question to search for")
    parser.add_argument("-k", type=int, default=5, help="how many pages to show")
    parser.add_argument("--doc", help="only search this document id")
    parser.add_argument("--docs", action="store_true", help="list built documents")
    parser.add_argument("--json", action="store_true", help="print JSON lines")
    parser.add_argument("--root", metavar="DIR", help="index folder (default: index/visual)")
    args = parser.parse_args(argv)

    try:
        index = VisualIndex.load(args.root, doc_id=args.doc)
    except VisualError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.docs:
        for doc_id in index.documents():
            print(doc_id)
        return 0
    if not args.question:
        parser.print_help()
        return 1

    question = " ".join(args.question)
    try:
        hits = index.search(question, k=args.k, doc_id=args.doc)
    except VisualError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        for rank, hit in enumerate(hits, start=1):
            print(
                json.dumps(
                    {
                        "rank": rank,
                        "doc_id": hit.doc_id,
                        "page": hit.page,
                        "score": round(hit.score, 3),
                    }
                )
            )
        return 0

    for rank, hit in enumerate(hits, start=1):
        print(f"{rank}. {hit.score:6.2f}  {hit.doc_id} p{hit.page}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
