# Third-party documents and licences

The project's own source code is licensed under the MIT License (see `LICENSE`). The PDFs
in the demo corpus keep their own terms; the project licence does not override them.

| Document | Files | Licence / terms | Official source | Bundled in the installer? |
| --- | --- | --- | --- | --- |
| OSTEP: Operating Systems: Three Easy Pieces, ch. 4, 5, 18, 26 — Arpaci-Dusseau & Arpaci-Dusseau | `ostep-cpu-intro.pdf`, `ostep-cpu-api.pdf`, `ostep-vm-paging.pdf`, `ostep-threads-intro.pdf` | © Arpaci-Dusseau. Free PDF chapters, not open source: the preface says "free" does not mean open source, and asks readers to link to the chapters instead of making local copies. | <https://pages.cs.wisc.edu/~remzi/OSTEP/> | **No.** `data/sources.json` marks these `"bundle": false`; their PDFs, chunks, text vectors and page-image vectors are left out of the packaged app. `scripts/fetch_ostep.py` downloads them for a local source checkout, or download from the official site and add them on the Documents page. |
| Lessons In Electric Circuits, Vol. I (DC) and Vol. IV (Digital) — Tony R. Kuphaldt | `liec-dc.pdf`, `liec-digital.pdf` | CC BY (full licence text is in the book's appendix A-3, "CC BY License"; moved from the Design Science License in 2021) | <https://www.ibiblio.org/kuphaldt/electricCircuits/> | Yes, unmodified |
| Computer Networks: A Systems Approach, v6.1 — Peterson & Davie | `cn-systems-approach.pdf` | CC BY 4.0 | <https://github.com/SystemsApproach/book/releases> (the `book.pdf` asset of release v6.1) | Yes, unmodified |
| RP2040 Datasheet — Raspberry Pi Ltd | `rp2040-datasheet.pdf` | CC BY-ND 4.0; shipped unmodified, so pages are selected for indexing in `data/sources.json` rather than trimmed from the file | <https://datasheets.raspberrypi.com/rp2040/rp2040-datasheet.pdf> | Yes, unmodified |

## Derived index files

Chunk files (`index/chunks/*.jsonl`), text vectors (`index/vectors/*.npz`) and page-image
vectors (`index/visual/<doc_id>/`) derived from the OSTEP chapters are not redistributed.
Chunks, text vectors and page-image vectors are git-ignored; local ones are rebuilt only when
the chapters are present. During development the local index still contains all eight documents
so the evaluation sheet can be run. The packaged app ships chunks and text vectors only for the
four bundled documents (Lessons In Electric Circuits volumes I and IV, Computer Networks, and
the selected RP2040 datasheet pages); page-image vectors are not bundled at all and are built
or rebuilt in the user's own environment.

## ColSmol model cache and vision runtime (user-managed)

The installer does not bundle any Hugging Face model cache or vision runtime. A user who wants
page-image retrieval installs a PyTorch/torchvision build, `sentence-transformers[image]`,
`peft` and `accelerate` into a Python interpreter of their choice, and downloads
`vidore/colSmol-500M` (the LoRA adapter) and `vidore/ColSmolVLM-Instruct-500M-base` (the
ColSmolVLM base checkpoint) into their own Hugging Face cache. The app's `src/vision_worker.py`
then uses that interpreter to encode pages. Those libraries, wheels and weights keep their own
licences: torch and torchvision are BSD-style, sentence-transformers is Apache-2.0, PyTorch
wheels and Intel's dynamically loaded Unified Runtime adapters and UMF carry their respective
upstream licences, and the ColSmol model cards state the ColSmolVLM backbone is under Apache
2.0 and the adapters under MIT (the Hub YAML metadata lists MIT). None of those files, model
caches or native DLLs are redistributed in the installer.

## Python packages and front-end libraries

The Python runtime dependencies listed in `requirements.txt` and pinned transitively in
`requirements.lock.txt` (PyMuPDF, NumPy, pywebview, python-dotenv, and their dependencies) are
what the packaged base app ships. The vision stack (PyTorch, torchvision,
sentence-transformers, transformers, peft, accelerate and their dependencies) is installed by
the user into their own interpreter and is not part of the installer. The React/Vite build in
`web/package-lock.json` includes the front-end packages. Each package keeps its own licence as
recorded by its package metadata.
