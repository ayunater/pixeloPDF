<!-- Top view added 25 Dec 2026; the dated project record below is kept as written, with a final close-out at the end. -->

<div align="center">
  <img src="docs/top-view.svg" alt="pixeloPDF top view: pipeline, corpus and headline results" width="100%"/>
</div>

<div align="center">

![License: MIT](https://img.shields.io/badge/License-MIT-b6f24a?style=for-the-badge&labelColor=0b1220)
![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white&labelColor=0b1220)
![React 19](https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=0b1220&labelColor=0b1220)
![Platform: Windows desktop](https://img.shields.io/badge/Platform-Windows_desktop-0078D4?style=for-the-badge&logo=windows&logoColor=white&labelColor=0b1220)
![Tests: 396 passing](https://img.shields.io/badge/Tests-396_passing-b6f24a?style=for-the-badge&labelColor=0b1220)
![Vision: user-managed](https://img.shields.io/badge/Vision-user--managed-b6f24a?style=for-the-badge&labelColor=0b1220)

</div>

**pixeloPDF** is a self-contained Windows desktop assistant for technical PDFs: ask a question or follow-up, get an answer grounded in your own documents with clickable citations, and see the cited page rendered beside it. Text retrieval comes first; a user-managed ColSmol page-image retriever finds figure pages, and Reciprocal Rank Fusion combines both. Runs on local models by default (LM Studio); only the answer call can optionally send the question and retrieved pages to a hosted API — retrieval, embeddings and indexes always stay on your machine.

> **Status (25 Dec 2026):** project complete — every planned feature built · **396 tests passing** · installer rebuilt (v1.0.1: image-model cache copies the adapter's base model too, rebuild progress shows the current stage/document/page) and smoke-tested on this machine · CI running on GitHub Actions · three external checks pending below. Earlier dates and states in the full record are kept as written.

## How it works

```mermaid
flowchart LR
    PDF["PDFs<br/>8 docs · 2,236 pages"] --> CHUNK["Load + chunk<br/>5,988 chunks"]
    CHUNK --> EMBED["Text vectors<br/>768-d · nomic"]
    CHUNK -. selected pages .-> IMG["ColSmol page-image index<br/>MaxSim · user-managed PyTorch"]
    EMBED --> TEXT["Text retrieval<br/>cosine + BM25"]
    TEXT --> RRF["Hybrid fusion<br/>RRF ranking"]
    IMG --> RRF
    RRF --> ANS["Answer<br/>local LM Studio or hosted"]
    ANS --> CITE["Cited page<br/>rendered PNG + viewer"]

    classDef core fill:#0f172a,stroke:#334155,color:#f8fafc;
    classDef accent fill:#b6f24a,stroke:#b6f24a,color:#07101c;
    classDef optional fill:#1e293b,stroke:#b6f24a,color:#f8fafc;
    class PDF,CHUNK,EMBED,TEXT core;
    class RRF,ANS accent;
    class IMG,CITE optional;
```

## What's inside

| | Capability | State |
| :-- | --- | --- |
| 🪟 | **Desktop window** — terminal-style black/white React + Vite UI in a native WebView2 window; streaming chat, scope select, Stop/Escape | Built |
| 💬 | **Grounded answers** — local `qwen3.5-4b` by default (LM Studio, Ollama, OpenVINO or custom route); clickable `[n]` citations, source rows, cited-page pane and enlarged viewer | Built |
| 🔎 | **Text retrieval** — 768-d embeddings, hybrid cosine + BM25 ranking, whole-page expansion, strict model-mismatch guard | Built |
| 🖼️ | **Page-image retrieval** — ColSmol-500M patch vectors, MaxSim, fused with text by RRF; XPU → CUDA → CPU auto-select | Built · optional PyTorch runtime |
| 📄 | **Your PDFs** — upload from the window, stored under the app's `uploads`; background job with progress and Cancel; remove anytime; demo library stays intact | Built |
| 🕘 | **History** — conversations saved in the WebView profile, survive restarts, reopen or delete | Built |
| ⚙️ | **Settings** — answer route (local or hosted), models, routes, vision Python/device/cache, index maintenance, logs | Built |
| 🧰 | **Self-contained app + CLI** — PyInstaller onedir base app + Inno Setup installer; no Python or pip for text; `pixeloPDF` CLI on PATH from any folder | Built · locally installed and tested |

> **Page-image search needs a runtime you install.** PyTorch/torchvision, `sentence-transformers[image]>=6.0`, `peft` and `accelerate` go into a Python interpreter you choose. Settings → Page-image retrieval shows the matching XPU/CUDA/CPU commands and probes the interpreter; without it uploads index text only (image phase marked skipped) and search falls back to text with a notice.

> **Hosted answers are optional and narrow.** Settings → Answer route can send only the answer call to Ollama Cloud or another OpenAI-compatible API with a write-only key; retrieval, text embeddings and page-image embeddings always stay local.

## Proof in numbers

| | Measure | Result |
| :-- | --- | --- |
| 📚 | **Corpus** | 8 documents · 2,236 pages on disk · 1,712 selected (1,706 with text) · 5,988 chunks · 768-d vectors (18.9 MB) |
| 🔎 | **Text retrieval** (LM Studio re-embed) | 24/24 expected pages in top 5 · Hit@1 50% (12/24) · MRR 0.69 |
| 🖼️ | **Page-image retrieval** (ColSmol-500M, full 1,712 pages) | Hit@1 13/24 (54%) · Hit@5 23/24 (96%) · MRR 0.73 · all 3 figure questions in top 5 |
| ⚡ | **Fused text + image** (RRF) | Hit@1 14/24 · Hit@5 24/24 · MRR 0.750 |
| 🧠 | **Hand-scored answers** (24 answerable questions, `qwen3.5-4b`, author-scored) | 20 correct · 4 partly · 0 wrong · all 24 cited an expected page · mean 22.9 s |
| 🧪 | **Checks** | 396 unittest checks · packaging check · real-Edge UI scripts for settings, upload/cancel, pane, history and stop |

## Quick start

**Installed app:** launch **pixeloPDF** from the Start menu (or the desktop icon). The base app bundles Python, the window and the demo library; point it at a running model server (LM Studio by default) or set a hosted answer API in Settings.

**From a checkout:**

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd web
npm install
npm run build
cd ..
python -m src.desktop
```

**Everyday CLI** — the installed `pixeloPDF.cmd` is on your PATH, so these work from any CMD or PowerShell folder; the same actions are buttons under **Settings → Index maintenance**:

```bat
pixeloPDF cache-info
pixeloPDF rebuild-text --force
pixeloPDF rebuild-visual --force
pixeloPDF rebuild --force
pixeloPDF delete-text
pixeloPDF delete-visual
pixeloPDF delete-cache
```

## Where things live

| What | Path | Notes |
| --- | --- | --- |
| ⚙️ Settings | `%LOCALAPPDATA%\pixelopdf\settings.json` | app-managed; `PIXELOPDF_HOME` moves the whole data folder |
| 📚 Index & uploads | `%LOCALAPPDATA%\pixelopdf\index` | `library.json`, `uploads\`, `chunks\`, `vectors\`, `visual\` |
| 🖼️ Image-model cache | `%LOCALAPPDATA%\pixelopdf\cache\huggingface` | ColSmol weights; to use a folder on any drive, set **Image model cache folder** or `PIXELOPDF_VISION_CACHE` to its Hugging Face home or `hub` folder — external folders are never deleted by the app |
| 🕘 History | `%LOCALAPPDATA%\pixelopdf\webview` | persistent WebView2 profile |
| 📝 Logs | `%LOCALAPPDATA%\pixelopdf\logs\app.log` | rotating log; open from Settings |

## Still to verify

The project itself is complete: every planned feature is built and works. Only these external checks are pending, because they need hardware or people that are not available right now:

- [ ] **Clean Windows VM install** of the base-only installer (installed and smoke-tested on this development machine; the clean-VM run is still to do)
- [ ] **NVIDIA CUDA measurement** — the CUDA path is implemented and auto-detected, but only Intel XPU and CPU have measured timings
- [ ] **Independent second tagger / blind scoring** — the 24-answer score is the author's hand-scoring of one model and one run

**Out of scope / limits:** no OCR of scanned PDFs, no vector database, no bundled vision runtime or model weights, and when hosted answers are enabled only the question and retrieved pages leave the machine. Full evidence and limits are in [What is verified](#what-is-verified-and-what-is-not).

## Explore the full project record

| Phase | Sections |
| --- | --- |
| **Foundations** | [Stack](#stack) · [Setup](#setup) · [Layout](#layout) · [Corpus and licences](#corpus-and-licences) · [Repo, environment and corpus](#repo-environment-and-corpus-7-dec) · [Loader](#loader-7-dec) · [Chunker](#chunker-7-dec) · [Paths and settings](#paths-and-settings-8-dec) |
| **Retrieval & answers** | [Embeddings](#embeddings-8-dec) · [Search](#search-8-dec) · [Answers](#answers-8-dec) · [Small-to-big](#small-to-big-rank-chunks-answer-from-the-page) · [Retrieval fixes](#retrieval-fixes---done-9-dec) · [Chat and your own PDFs](#chat-and-your-own-pdfs---done-10-dec) · [Hybrid ranking](#hybrid-ranking---done-14-dec) |
| **Evidence** | [What is verified](#what-is-verified-and-what-is-not) · [Evaluation — Phase 1 baseline](#evaluation---phase-1-baseline-1215-dec) · [Hand-scored answers](#hand-scored-answers-31-dec-2026) |
| **Window & close-out** | [Desktop window](#desktop-window---pixelopdf-26-29-dec) · [Close-out & final state](#close-out-final-state) |

> **Below:** the complete project record through each milestone and measurement, ending with the close-out and final state.

---
# pixeloPDF: Multimodal RAG Assistant (PDF only)

Ask a question — or a follow-up — and get an answer grounded in your own PDFs, with the
cited page shown next to it. Chat with all documents or one PDF, and add your own file.
Text retrieval first, then the cited page rendered to PNG on demand for the panel. The second
stage, page-image retrieval (ColSmol), encodes rendered pages to patch vectors and ranks them
with MaxSim, so a figure can be found by its picture once its image index is built. Earlier
notes that it was cut from scope were wrong and were corrected on 16 Dec.

**Scope:** PDFs with a text layer. A scanned or image-only PDF is detected and reported, but
it contributes no searchable text; OCR is out of scope. The page image is shown beside the
answer and is what the page-image retriever encodes; it is never OCR'd into text.
`python -m src.corpus --build` names pages with no text and skips writing a chunk file when
a document has none.

## Stack

| Piece | Choice |
| --- | --- |
| PDF parsing | PyMuPDF 2.2 (includes layout/table helpers via `pymupdf_layout`) |
| Embeddings | 768-dim vectors through a local OpenAI-compatible route (default LM Studio, `text-embedding-nomic-embed-text-v1.5`); optional Ollama, OpenVINO Model Server or custom OpenAI-compatible routes in Settings |
| Vectors | NumPy arrays in `index/vectors/*.npz` |
| Search | cosine similarity over one NumPy matrix; no vector database |
| Settings | `settings.json` in the per-user app-data folder, overridden by environment variables for development; a hosted answer API key is write-only through the API (kept in `settings.json` or `PIXELOPDF_HOSTED_API_KEY`, never returned to the window) |
| Answer model | local by default: `qwen3.5-4b` through the local route (LM Studio default, optional Ollama/OpenVINO/OpenAI-compatible servers); switchable in Settings to a hosted answer-only route (Ollama Cloud or any OpenAI-compatible API) while text and page-image embeddings stay on this machine |
| UI | React 19 + Vite 8 in a pywebview window (Edge WebView2); CSS owns the layout, Python serves the API |

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd web
npm install
npm run build
```

`requirements.txt` lists the direct dependencies with pins.
`requirements.lock.txt` is the exact resolved set (`pip freeze` from a fresh Python 3.14 venv that installed `requirements.txt` cleanly and passed the suite), use it if you need a byte-identical environment.

Python 3.14 is confirmed working: PyMuPDF 2.2 and its dependencies have `cp314` wheels.
Node is needed only to build the front end; the packaged base app runs on its bundled Python
and needs WebView2, with no separate Python or pip (page-image retrieval separately uses an
interpreter the user installs with PyTorch).

**Page-image retrieval runtime (user-managed).** Torch is deliberately not in `requirements.txt`,
and the installer does not carry it either. The page-image encoder (ColSmol through
`src/vision_worker.py`) runs as a separate process under a Python interpreter you choose. In
that interpreter install a PyTorch/torchvision build for your hardware (Intel XPU, NVIDIA CUDA
or CPU wheels from <https://pytorch.org/get-started/locally/>), `sentence-transformers[image]>=6.0`,
`peft` and `accelerate` into that interpreter. Open Settings → Page-image retrieval, choose the
PyTorch build matching the detected machine and run the two install commands it shows (they are
copyable), or in a source checkout run `scripts\setup-vision.bat` in `.venv`. Point **Vision
Python** at that interpreter (or leave it empty to search `.venv`, PATH and common install
locations) and pick **Image device** (`auto` prefers XPU, then CUDA, then CPU).

Where the image model is stored: the ColSmol weights are not bundled. The app keeps them in its
own cache, `%LOCALAPPDATA%\pixelopdf\cache\huggingface` (a Hugging Face home; weights live under
`hub\models--vidore--colSmol-500M`). If a normal Hugging Face cache already has the selected
model (`HF_HUB_CACHE`, `HF_HOME`, `%USERPROFILE%\.cache\huggingface` or an old bundle's
`vision\hf_home`), the app copies that model into its own cache once so an upgrade works offline.
To keep the weights somewhere else, on any drive, set **Image model cache folder** in Settings
(or `PIXELOPDF_VISION_CACHE`) to the Hugging Face home folder (the one containing `hub`) or
directly to its `hub` folder; the app reads that folder offline when the selected model is
present there and never deletes it. Settings shows the effective cache path, whether the
selected model is present and its size, and has **Delete image model cache** for the app-owned
cache only. After a deliberate delete the app does not copy old Hugging Face weights back; the
next page-image use downloads the model into the app cache.

Without a ready interpreter, text retrieval, answers and cited-page rendering still work; adding
a PDF indexes text only, marks the image phase skipped with a note, and page-image search falls
back to text with a warning. Existing page-image vectors and cached weights are reused when the
image model is unchanged; switching either embedding model needs a rebuild, which Settings →
Index maintenance does with a button (and reports any PDFs it could not find) or from any folder
with the `pixeloPDF` command (`pixeloPDF rebuild-text --force`, `pixeloPDF rebuild-visual --force`).
The installed base app itself needs no Python or pip; Edge WebView2 and a local model server
(or a hosted answer API) remain external prerequisites.

**Hosted answer route.** Settings → Answer route can send only the answer request to a hosted
OpenAI-compatible API: **Ollama Cloud** at `https://ollama.com/v1` with an API key (pick a model
id from <https://ollama.com/api/tags>, for example `gemma4:cloud`), or **OpenAI-compatible
hosted API** with your own base URL, model id and optional key. Retrieval, text embeddings and
page-image embeddings always stay on this machine; only the question and retrieved pages leave
in the hosted prompt. The API key field is write-only: leave it blank to keep a saved key, save
an empty value to clear it, or set `PIXELOPDF_HOSTED_API_KEY`; `GET /api/settings` reports
only whether a key is saved or comes from the environment. The setup check tests the hosted
`/models` and the local embedding `/models` separately.

**Models.** The default route is LM Studio, running with its local server started (Developer →
Local Server, usually port 1234), with both models downloaded:

- `text-embedding-nomic-embed-text-v1.5` for embeddings
- `qwen3.5-4b` for answers

LM Studio's OpenAI-compatible API answers on `http://127.0.0.1:1234/v1`; the settings use that
base URL. There is no `pull` command to copy: the models are downloaded and loaded in LM Studio's
own interface. The window checks this on launch with `GET /api/setup` and, if the server is down
or a model is missing, shows a banner naming the missing model and a **Check again** button. The
index and the PDFs still open without a model server; only the question and answer calls need it.

**Optional model routes.** Settings → Model route also supports **Ollama** (`/v1`, default
`http://127.0.0.1:11434/v1`), **OpenVINO Model Server** (`/v3`, default
`http://127.0.0.1:8000/v3`) and any custom OpenAI-compatible server. Model ids and the base URL
are editable, with route-specific setup hints; the Test button calls that route's `/models`.
Switching routes does not copy models. The saved text vectors record their embedding model name,
and search refuses to query vectors built with a different model until you rebuild the text index
(Settings → Index maintenance, or `pixeloPDF rebuild-text --force` from any folder). You can also
set a custom route through the environment variables below.

**Desktop window.** `python -m src.desktop` serves `web/dist` on `127.0.0.1:48732` and opens it
in a native pywebview window. `python -m src.server` alone serves the same build in a normal
browser. `python -m src.desktop --dev` points the window at the Vite dev server on `:5173`
while `python -m src.server --no-static` answers the API. The window enables text selection,
and every command shown in Settings or the empty state has a **Copy** button (with a
clipboard fallback), so install and rebuild commands can be copied straight into a terminal.

**Installed app and CLI.** The installer adds the app's `bin` folder to your user PATH, so
`pixeloPDF rebuild-text --force`, `pixeloPDF rebuild-visual --force`, `pixeloPDF rebuild --force`,
`pixeloPDF delete-text`, `pixeloPDF delete-visual`, `pixeloPDF delete-cache` and
`pixeloPDF cache-info` work from any CMD or PowerShell folder. `bin\pixeloPDF.cmd` calls the
console `pixeloPDF-cli.exe` beside `pixeloPDF.exe`; it shares the bundled Python and the same
`%LOCALAPPDATA%\pixelopdf` data as the window, so no checkout or terminal setup is needed. (The
shim cannot sit next to `pixeloPDF.exe`: CMD would pick the windowed `.exe` for the bare name
`pixeloPDF`.) Terminals opened before installing keep their old PATH; Settings then shows the full
quoted launcher path (for example
`"C:\Program Files\pixeloPDF\bin\pixeloPDF.cmd" rebuild-text --force`), and copied commands
work from any directory either way. In a source checkout the root `pixeloPDF.cmd` does the same
through `.venv`.

**Windows build.** Two scripts, both of which rebuild the React app first:

```bat
build-desktop.bat      REM PyInstaller onedir -> dist\pixeloPDF\pixeloPDF.exe
build-installer.bat    REM same build, then Inno Setup 6 -> dist\pixeloPDF-Setup.exe
```

Both run `python -m src.packaging --check` before PyInstaller. The check fails the build with
an actionable message if `web/dist/index.html`, `VERSION`, `data/sources.json` or
`src/vision_worker.py` is missing. It uses `.venv\Scripts\python.exe` by default; set
`PIXELOPDF_BUILD_PY` to point at another build interpreter. The base payload includes the
redistributable PDFs, their seed chunks and text vectors, `src/vision_worker.py` (as data),
`web/dist`, `VERSION` and non-PDF data. It excludes `bundle: false` OSTEP PDFs and all their
index files, user uploads, `index/visual` page-image vectors, any Hugging Face model cache and
the entire vision runtime (PyTorch, torchvision, transformers, sentence-transformers, peft,
accelerate and their native libraries); `pixelopdf.spec` also excludes those packages from
PyInstaller's static analysis. So the installed base app needs no Python and no pip, while
page-image retrieval is set up by the user in their own interpreter as described above.

The bundled index is copied to `%LOCALAPPDATA%\pixelopdf\index` on first run (only when that
folder does not exist yet), because `Program Files` is read-only. The app never re-seeds over an
existing folder, so rebuilt or deleted indexes stay deleted across restarts and upgrades. Added
PDFs live in that folder's `uploads` directory; a `library.json` entry whose recorded path is
stale is matched to the copy in `uploads` by file name. `PIXELOPDF_HOME` moves the data folder
(the tests use it). The image-model cache is `%LOCALAPPDATA%\pixelopdf\cache\huggingface`
(see above) and the WebView2 profile is kept under `%LOCALAPPDATA%\pixelopdf\webview` with
`private_mode=False`, so History survives app restarts.

### PowerShell shortcuts

Typing `.\.venv\Scripts\python.exe -m src.answer "..."` every time gets old, and the CLI
modules import `src.*`, so they only work with the project root as the working directory.
Both problems are one profile file. In a PowerShell window, `$PROFILE` prints its path (on
Windows PowerShell it is `Microsoft.PowerShell_profile.ps1` under your Documents folder, which
OneDrive may redirect):

```powershell
$PixeloRoot = 'C:\Projects\pixelopdf'
$PixeloPython = Join-Path $PixeloRoot '.venv\Scripts\python.exe'

function rag { & $PixeloPython @args }                       # the venv Python
function ask { Push-Location $PixeloRoot
    try { & $PixeloPython -m src.answer @args } finally { Pop-Location } }
function ragchat { Push-Location $PixeloRoot
    try { & $PixeloPython -m src.chat @args } finally { Pop-Location } }
```

Then, from any folder in a new PowerShell window:

```powershell
ask "what states can a process be in" --detailed
ask --doc rp2040-datasheet "which registers set the output level of a gpio pin"
ragchat --doc ostep-cpu-intro
rag -m src.search --docs
```

Windows blocks profile scripts by default; `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
turns them on for this user only (local scripts run, downloaded ones still need a signature).

## Layout

```
pixelopdf/
  data/
    pdfs/              local PDFs (git-ignored, .gitkeep only)
    sources.json       corpus manifest: files and page ranges
  index/               saved indexes and page images (git-ignored)
  src/                 loader, chunker, corpus, paths, settings, embed, llm, providers, search, lexical, answer, chat, library, pageimage, visual, retrieval, vision_env, vision_worker, packaging
  src/server.py        loopback JSON + NDJSON API over ChatSession, and the static host
  src/desktop.py       pywebview window around that server with a persistent WebView2 profile
  web/                 React + Vite front end; web/dist is the committed build
    scripts/shot.mjs   Edge screenshot check for the running window
  VERSION              the one app version string (server health, logs, installer)
  LICENSE              MIT licence for the project code
  THIRD_PARTY.md       corpus document licences and what the installer ships
  .env.example         copy to .env for local overrides; every key is optional
  desktop.py           PyInstaller entry point
  pixelopdf.spec    PyInstaller spec (onedir); build-*.bat and installer.iss wrap it
  scripts/fetch_ostep.py      download the free OSTEP chapters for a local checkout
  scripts/setup-vision.bat    install the XPU/CUDA/CPU vision runtime and prefetch ColSmol weights
  scripts/smoke_vision.py     encode one real page on the selected vision runtime
  scripts/build_visual_index.py  resumable per-page ColSmol index builder
  scripts/make_source_zip.py  clean source zip from tracked files (no build/cache output)
  scripts/run_hand_score.py   run the 24 answerable questions and save raw answers for hand scoring
  tests/               unittest suite, standard library only (the API tests bind loopback)
  docs/
    pdf-list.md        bibliography: title, source, licence, page count
    progress.md        report-ready description, decisions, viva answers
    hybrid-ranking.md  design + spike numbers for BM25/cosine fusion
  requirements.txt
  requirements.lock.txt
```

Code folders are added with the task that needs them, not before.

## Corpus and licences

The development/evaluation corpus has eight free documents: OSTEP chapters 4, 5, 18 and 26,
Lessons In Electric Circuits volumes I and IV, Computer Networks: A Systems Approach v6.1,
and the RP2040 datasheet (91 of its 615 pages). 1,712 selected pages, 1,706 with text,
5,988 chunks.

**The installer ships only the four redistributable PDFs** (both Lessons In Electric Circuits
volumes, Computer Networks, and the unmodified RP2040 datasheet) and their derived chunks and
text vectors. Page-image vectors and ColSmol weights are not shipped; they are built or cached
in the user's own environment. The OSTEP chapters are free to download from the authors,
but the book is copyrighted, its preface says "free" does not mean open source, and it asks
readers to link to the chapters rather than make local copies. `data/sources.json` therefore
marks them `"bundle": false`; `src/packaging.py` leaves their PDFs, chunks and text vectors
out of the PyInstaller payload, and the window only suggests questions for
documents actually in the index. For a local source checkout, `python scripts/fetch_ostep.py`
downloads the four official chapters into the git-ignored `data/pdfs/` and prints the rebuild
commands; in the installed app, download them from
<https://pages.cs.wisc.edu/~remzi/OSTEP/> and add them on the Documents page.
`THIRD_PARTY.md` records every licence and source, and `LICENSE` is MIT for the project's own
code.

`data/sources.json` is the manifest that decides what gets indexed, including optional
page ranges and the `bundle` flag; `docs/pdf-list.md` is the bibliography (title, source,
licence, page count).

```bash
python scripts/fetch_ostep.py   # optional: OSTEP chapters into data/pdfs/ for local work
python -m src.corpus --list     # what would be indexed, with chunk counts
python -m src.corpus --build    # write index/chunks/<hash>.jsonl
```

### Where the project lives

`C:\Projects\pixelopdf`, outside OneDrive. The earlier copy lived on a OneDrive-synced
Desktop, where OneDrive treats `.venv` as thousands of tiny files it may offload ("free up
space") and break the interpreter. The index and vectors travel with
this folder; only the settings file lives in `%LOCALAPPDATA%`. If the folder moves again,
update `$PixeloRoot` in the PowerShell profile.

## Repo, environment and corpus (7 Dec)

- [x] Git repo on `main`
- [x] `.gitignore` (venv, secrets, PDFs, generated indexes)
- [x] Virtual environment + pinned requirements
- [x] README
- [x] PDF list started
- [ ] First commit pushed to a remote

## Loader (7 Dec)

`src/loader.py` turns a PDF into `Document` → `Page` objects. Every page carries
`number` (1-based), `text`, size, and image count, so the page number is captured once
and never recomputed downstream.

```bash
python -m src.loader data/pdfs/dcn_question_bank.pdf --pages 1-2 --chars 400
```

Verified on the first two corpus files:

- `ostep-cpu-intro.pdf` — 13 pages, 29,484 chars, no empty pages
- `rp2040-datasheet.pdf` — 615 pages, 1,938,952 chars, no empty pages
- a scanned chapter (throwaway test) — correctly reports 3 of 4 pages empty instead of returning nothing

Those checks are now automated in `tests/test_loader.py` (see Tests below).

Known limits: box-drawn tables come out ragged (`│ │ │ ●`). Scanned PDFs are out of scope:
the loader reports pages with no text layer, and the page-image retriever can find such a page
but cannot quote it without OCR.

## Chunker (7 Dec)

`src/chunker.py` cuts pages into chunks that never cross a page boundary, so a citation
can only ever name one page.

Rules, and why each one exists:

| Rule | Why |
| --- | --- |
| never cross pages | a chunk from two pages makes "cited page 41" a lie |
| strip margin lines repeated across pages | `RP2040 Datasheet` on all 615 pages is noise in every embedding |
| table/code pages stay whole (up to 4x size) | a register table split between rows is unreadable for both the embedder and the model |
| ~800 chars, 1.2x hard cap, 120 overlap | fits the embedder's context with room for the question, overlap stops a definition being cut in half |
| rebase a <120 char page stub | avoids junk chunks like "PIECES" |

```bash
python -m src.chunker data/pdfs/rp2040-datasheet.pdf --pages 201 --chars 400
python -m src.chunker data/pdfs/ostep-cpu-intro.pdf --write
```

Measured:

| File | Chunks | Median | Max | Margin lines removed |
| --- | --- | --- | --- | --- |
| `ostep-cpu-intro.pdf` | 48 | 605c | 1,904c | 6 |
| `rp2040-datasheet.pdf` | 2,083 | 759c | 3,196c | 4 |

Datasheet page 201 (three register tables) comes out as exactly one chunk with every
row intact and the footer gone - the chunker's done-when.

Chunks are saved to `index/chunks/<first 12 chars of sha256>.jsonl`, one JSON object per
line with `chunk_id` (`doc_id:page:ordinal`), `pdf_sha256`, `doc_id`, `page`, `ordinal`,
`text`, `chars`. Same PDF bytes always produce the same index path, whatever the file is
called.

## Paths and settings (8 Dec)

Two writable locations, for two different reasons:

| What | Where | Why |
| --- | --- | --- |
| Settings | `%LOCALAPPDATA%\pixelopdf\settings.json` (macOS: `~/Library/Application Support/pixelopdf/`) | an installed app lives under `Program Files`, which is not writable, so a file saved next to the `.exe` silently fails to persist |
| Logs | `%LOCALAPPDATA%\pixelopdf\logs\app.log` | the packaged build has no console, so a crash must leave a line somewhere |
| Index | `index/` inside the project | it has to travel to the demo laptop, so it is copied with the folder |

`src/paths.py` resolves both. `PIXELOPDF_HOME` moves the settings folder, which is how tests avoid the real one (and how a USB-stick demo could keep its own). `src/settings.py` is the only module that touches the file:

| Key | Default | Environment override |
| --- | --- | --- |
| `provider` | `lmstudio` | `PIXELOPDF_PROVIDER` |
| `base_url` | `http://127.0.0.1:1234/v1` | `PIXELOPDF_BASE_URL` |
| `embed_model` | `text-embedding-nomic-embed-text-v1.5` | `PIXELOPDF_EMBED_MODEL` |
| `answer_model` | `qwen3.5-4b` | `PIXELOPDF_ANSWER_MODEL` |
| `top_k` | 5 | `PIXELOPDF_TOP_K` |
| `hybrid` | true | `PIXELOPDF_HYBRID` |
| `request_timeout` | 120 s | `PIXELOPDF_REQUEST_TIMEOUT` |
| `answer_route` | `local` (`local` or `hosted`) | `PIXELOPDF_ANSWER_ROUTE` |
| `hosted_provider` | `ollama_cloud` (`ollama_cloud` or `openai_compatible`) | `PIXELOPDF_HOSTED_PROVIDER` |
| `hosted_base_url` | `https://ollama.com/v1` | `PIXELOPDF_HOSTED_BASE_URL` |
| `hosted_model` | `""` | `PIXELOPDF_HOSTED_MODEL` |
| `hosted_api_key` | `""` (write-only through the API) | `PIXELOPDF_HOSTED_API_KEY` |
| `vision_python` | `""` (auto-detect) | `PIXELOPDF_VISION_PYTHON` |
| `vision_model` | `vidore/colSmol-500M` | `PIXELOPDF_VISION_MODEL` |
| `vision_device` | `auto` (`auto`/`xpu`/`cuda`/`cpu`) | `PIXELOPDF_VISION_DEVICE` |

Behaviour that matters: saves are atomic (temp file, then replace), keys a newer version does not know about survive a save, and a corrupt JSON file is renamed to `settings.json.bad` with defaults used instead of crashing the app. A `.env` in the project root is read at import (git-ignored, shell variables win; copy `.env.example` to start). The hosted answer API key is stored in `settings.json` (plain text on this machine) or `PIXELOPDF_HOSTED_API_KEY` — the API never returns the key, only whether one is saved or comes from the environment.

The idea is borrowed from Readora's `AppPaths` and `AppSettings`: same failure, same fix.

**Logging.** `src/logs.py` attaches one rotating file handler (1 MB, three backups) and records
uncaught exceptions from the main thread and from worker threads. `desktop.main` and `server.main`
call it once; the Settings page has an **Open log folder** button, and the folder is shown under
the form even when the file manager cannot be opened.

## Tests (8–26 Dec)

```bash
python -m unittest discover -s tests -v
```

360 tests, under a minute. Standard library only; the API tests bind an ephemeral loopback port, so they need no display and no pytest. They build their own PDFs, so the git-ignored corpus is not needed. The React window is checked in a browser instead of unittest (`web/scripts/shot.mjs` and `pane-check.mjs`, below):

| File | Covers |
| --- | --- |
| `tests/test_loader.py` | page count and numbering, scanned-page detection, stable `doc_id`, content hash, missing/non-PDF/password errors, text cleanup, ligature folding, hyphen join with an indented next line, real dashes left alone |
| `tests/test_chunker.py` | no chunk mixes pages, a short page stays its own chunk, chunk ids, header/footer removal, stub folding, table page intact, page-range parsing, hash-named index path |
| `tests/test_paths.py` | home override, Windows and Linux defaults, project-relative index; frozen index seeds only when missing, under a lock; quoted launcher fallback and PATH-based `pixeloPDF` command prefix; legacy `vision_home()` finds a bundled HF cache when present |
| `tests/test_settings.py` | defaults (including vision and hosted answer fields), save/load round trip, environment overrides, bad override ignored, corrupt file quarantined, unknown keys preserved |
| `tests/test_embed.py` | cache hit on second run, model change rebuilds, chunk change rebuilds, prefix change rebuilds, force rebuild, corrupt vector file, atomic write, retry then batch split, prefix helpers only for nomic, document prefix applied to chunks, legacy `.npz` reads as empty prefix |
| `tests/test_search.py` | cosine ranking, query normalisation, k larger than the index, records joined by chunk id not file order, missing chunk file, zero query, query prefix for nomic only, an index without the document prefix refused, page expansion dedupes by page and keeps the best chunk's score and provenance, `--doc` scoping and its unknown-document message, hybrid ranking: cosine winner not automatically first, `hybrid=False` reproduces the old order, the repeated-term gate, one hit per page, scoped hybrid search, all-pages fallback |
| `tests/test_lexical.py` | tokenizer keeps `gpio4`/`0x40014000` and drops stop and instruction words, minimal stemmer plus the words it must not merge, per-page aggregation, BM25 ordering and qtf cap, gate fires only on a repeated content word and never empties the result set |
| `tests/test_llm.py` | a socket timeout in the model list, a chat read or a stalled stream becomes LLMUnavailable naming the seconds and the Settings field; OpenAI `/models` ids, chat payload with thinking off, `think=True` leaving the provider default, empty reply as an error, SSE pieces with reasoning ignored, a 400 not retried and a 500 marked unavailable, a missing server naming LM Studio or the selected provider, reasoning flag sent only where supported, hosted Bearer `Authorization` header on models/chat/stream (omitted when no key) |
| `tests/test_answer.py` | prompt numbering and page labels, human titles replacing document ids with a fallback, citation-to-page mapping, out-of-range markers dropped, cited sources flagged, refusal boundary (a quoted phrase is not a refusal), no sources means no model call, model failure surfaced, per-page truncation and centring on the matching chunk, whole-page expansion before prompting, `top_k` in normal mode and six in detailed mode, history block ordering and citation stripping, document scope and retrieval query forwarded, streamed pieces forwarded and reassembled, empty stream is an error; hosted route sends only the hosted target and key, refuses a missing hosted model/base URL before calling, and local answers never send a hosted key |
| `tests/test_chat.py` | follow-up expansion only after a turn, new questions untouched, turns stored as typed, history keeps the last three, scope and history forwarded |
| `tests/test_library.py` | add writes chunks, text vectors, a registry entry and page-image vectors, same bytes are idempotent, duplicate document ids refused, no-text PDF refused with a reason, missing file, remove deletes only imported documents and their visual folder, corrupt registry is an error, a cancelled embedding leaves no chunk file or registry entry, visual progress reports per page, visual failure rolls back text and keeps the old visual folder, a missing vision runtime degrades to text-only and records why, and a registry write failure over a rebuilt document restores both the previous text and previous visual files |
| `tests/test_corpus.py` | blank pages named, a fully scanned PDF yields no chunks, build skips writing and says why, manifest titles map to document ids, a missing manifest falls back to ids |
| `tests/test_evaluate.py` | sheet parsing and validation (duplicate id, unknown tag, refusal with a page, answerable without one), first-expected-page rank and MRR, citation counting from markers rather than retrieved pages, per-tag hit/refusal maths, retrieval-only and `--answers` paths against patched search/answer |
| `tests/test_pageimage.py` | PNG signature and size, cache hit on the second call, page and DPI get separate files, a half-written image is redrawn, editing the PDF changes the key, sorting and de-duplicating, out-of-range and non-PDF refusals, DPI bounds, cited pages grouped by document, unknown document reported |
| `tests/test_visual.py` | MaxSim maths, resumable and forced page builds, batched builds, confirm stop, changed-PDF and wrong-model guards, page-image ranking order, page-text joining and CLI over fake embedders; the worker-backed `ColSmolEmbedder` does not import torch in-process, runs a real fake-worker subprocess over JSON-lines with `.npz` vectors, forwards the legacy bundled cache when present, maps missing runtime to a setup hint and refuses short replies/crashes; runtime-choice helpers |
| `tests/test_retrieval.py` | text + visual page fusion (RRF over text top-5 and visual top-10, visual weight 1.0), visual-only hits, text-only fallback when the vision runtime is unavailable, model mismatch degrades to text, corrupt visual index surfaces as an error, `VisualService` staged builds, live-model consistency, cache invalidation, reset, install hint for a missing interpreter, and `last_visual` recording why an upload skipped images |
| `tests/test_desktop.py` | WebView2 gets a persistent profile directory under the app-data folder with `private_mode=False` (so History survives restart) |
| `tests/test_search.py` extra coverage | vector files mixed across embedding models are refused, and a query model that differs from the saved vectors is refused before any embedding call |
| `tests/test_vision_setup.py` | `detect_vision_torch.py` selects XPU for an Intel Arc + driver >= 32.0.101.9033, CUDA for NVIDIA, CPU otherwise and on explicit override; `setup-vision.bat` names the right wheels for each plan |
| `tests/test_packaging.py` | the single `VERSION` source read by server and installer; the PyInstaller payload drops `bundle: false` PDFs and their chunks/vectors, ships `src/vision_worker.py` as data under `src`, leaves out `index/visual`, ColSmol caches, legacy `vision/hf_home` and every vision runtime/native library; `--check` refuses missing base inputs (`web/dist`, `VERSION`, `pixeloPDF.cmd`, `sources.json`, `vision_worker.py`); the spec has no vision bundling calls and excludes torch, torchvision, transformers, sentence-transformers and huggingface_hub; the real manifest keeps OSTEP out of the bundle |
| `tests/test_vision_env.py` | failed probes are never cached or persisted, successful probes are cached in memory and `vision_probe.json`, refresh bypasses both and clears a stale success, a missing interpreter is reported without spawning it, `select_interpreter` stops at the first usable candidate, a configured interpreter is the only candidate; hardware plan detection (NVIDIA/Arc/CPU/override), wheel commands per family, compatibility notes for ready/mismatched/missing/unavailable states, and index status for absent/matching/mismatched indexes |
| `tests/test_vision_worker.py` | auto XPU→CUDA→CPU device/dtype choice and explicit overrides/refusals, probe reports missing packages without raising and ready versions/devices, load caches encoders, applies the legacy HF cache offline, falls back to the default cache online, load errors are worker errors; encode writes indexed `.npz` for query/document inputs and rejects bad kinds/counts; `--probe` prints one JSON object; `_drop_script_dir` removes only the worker script folder from `sys.path` |
| `tests/test_providers.py` | local vs hosted `answer_target`, hosted-only fields and key isolation, hosted lookup fallback, `get` understanding both route families, reasoning-effort support, local provider choices unchanged |
| `tests/test_server.py` | health, documents and suggestions (cards for documents absent from the index are skipped); a closed reader stops the stream (ClientGone) instead of faking an error event; NDJSON order (pieces, answer, page) and payload; follow-up reuses the session and updates scope; empty question and bad JSON; page PNG bytes, 404 for an unknown document, a smaller `dpi=40` thumbnail and a non-numeric DPI refused; static index served and `../` traversal refused; upload saves the PDF, indexes that copy in a background thread with polled progress, refuses a second job while one runs (409), cancel stops between batches and removes the saved copy, never overwrites a same-named file, refuses a non-PDF, removes a failed copy, caps the body at 96 MB, marks bundled documents as `demo`, and marks the image phase `skipped` with the reason plus `result.visual` when vision is unavailable; settings read/write, hosted API key redaction and `hosted_api_key_set`/`hosted_api_key_env`, hosted/vision settings validation, clearing allowed empty fields, vision changes reset the visual service and probe cache, provider and embedding-model edits saved, hosted `/api/setup` checks hosted `/models` and local embeddings separately (success, missing key/model, 401 key hint), local route-specific setup hints for Ollama, the model test reports installed, missing and unreachable per provider; `/api/vision` status and refresh; the log-folder endpoint; `GET /api/setup` with no token, reachable and unreachable; a client hangup is swallowed while a real handler error is logged |

## What is verified (and what is not)

| Area | Verified | Not verified |
| --- | --- | --- |
| Loader | 8 corpus PDFs and generated test PDFs; Windows 11, Python 3.14 | real password-protected PDFs; files above 1 GB |
| Chunker | 5,988 chunks over 1,706 pages (1,712 selected); datasheet page 201 measured | table pages other than the datasheet sample |
| Settings and paths | Windows `%LOCALAPPDATA%`, environment override, corrupt file; the Settings page read the defaults, saved `top_k`/`hybrid`, refused six bad patches (400/409), and the LM Studio test found both models; a run wrote `logs/app.log`; `GET /api/setup` reported both models available, and with the base URL pointed at a closed port the banner named the dead URL, named both models as missing, offered Check again, and disappeared once the default was restored | macOS/Linux branches (code written, not run); packaged window clicking through the page; a missing model on a clean machine |
| Embeddings | 5,988 chunks to 768-d vectors through LM Studio in 99.5 s; second run cached in 0.0 s | CPU-only build; a different GPU or LM Studio version |
| Search | 29 tagged questions re-embedded through LM Studio: 24/24 expected pages inside top 5, 12/24 at rank 1 (Hit@1 50%), MRR 0.69; hybrid ranking moves the process-state figure page from 30 to 3 and removes the circuit page; ranking over 5,988 vectors | second tagger (19 Dec); paraphrase-heavy or non-English questions |
| Answers | 6 questions end to end on the previous Ollama build, plus "What is a process?" on LM Studio: five sources, three cited, first streamed piece at 12.4 s of an 18.5 s answer, and a second run at 25.5 s in the window, so the LM Studio pass is slower than the 2.2 s first piece measured on Ollama; the fixed 24-answer set (every answerable question, q01–q13 and q16–q26) was run on LM Studio `qwen3.5-4b` with top-5 hybrid retrieval and hand-scored: 20 correct, 4 partly, 0 wrong, all 24 citing an expected page; 550.7 s total, mean 22.9 s per answer (`docs/eval/hand-score-31-dec.md`) | hallucination rate; refusal on answerable questions; long answers; other models; page numbers the model writes in prose; a blind or independent grader |
| Chat | two-turn session on `ostep-cpu-intro`, follow-up resolved from the previous question; source list rebuilt each turn; the earlier Ollama build streamed its first piece at 2.2 s of a 6.0 s answer | pronoun resolution beyond the follow-up heuristic; sessions longer than three turns |
| Desktop window | the pixeloPDF build was served by `src.server` and captured in real Edge at 1260×820: terminal greeting, index card, suggestions and recent list; "what is a process?" produced five rows (4 cited, one `retrieved`) in 25.5 s on LM Studio, and a 2.2 s first piece was measured on the earlier Ollama build; the first cited page opens in the pane, a `[n]` marker or row swaps it, and clicking the page opens it at natural size with the tall image scrolling (720×1080 in an 820px window, measured `scrollHeight` 1138); `pane-check.mjs` drives all three paths plus the scroll with no console errors; `web/scripts/upload-check.mjs` uploaded a 120-page synthetic PDF (360 chunks) in Edge, saw live progress (`36%`, `128 of 360 chunks embedded`), cancelled it with the Cancel button and confirmed the notice and no new row or saved copy, then added a small PDF, saw it listed and removed it; the API token injection, Host check and upload/remove flow were exercised through the served page; the earlier onedir build served the same page and seeded its index into an empty `PIXELOPDF_HOME` | the native WebView2 window was not captured (the same build was checked in Edge); the installer was not rebuilt after the pixeloPDF rename, so it still carries the old exe name; the installer was not independently verified on a clean VM (the author reports a successful install on the college system); a real 500-page PDF's indexing time; HiDPI; long conversations; keyboard-only navigation |
| Packaging and licences | OSTEP terms read from the official preface (free PDF, copyrighted, link rather than copy), so the four chapters are marked `bundle: false` and excluded from the PyInstaller payload by `src/packaging.py` unit tests; `scripts/fetch_ostep.py` downloaded all four chapters from the official URLs; `LICENSE` (MIT) and `THIRD_PARTY.md` added; `installer.iss` and `src/server.py` read one `VERSION` file (`0.2`); a fresh Python 3.14 venv installed `requirements.txt`, passed the full unit suite, and its `pip freeze` refreshed `requirements.lock.txt`; `scripts/make_source_zip.py` produced a clean source zip with no build, cache or local PDF files; README has no personal path and `.env.example` exists | the installer was not rebuilt after the rename or after the OSTEP/bundle changes, so the packaged payload is checked by unit tests only; the author reports the existing installer installs successfully on the college system and installs most Python packages, but no clean Windows VM check has been done (item 5.2); the source zip was checked for forbidden entries but not unzipped and installed on another machine |
| Own PDF | a 3-page PDF added, asked with `--doc`, and removed; duplicate-id and no-text refusals; two PDFs uploaded through the window, embedded, listed under **Your PDFs**, asked with `--doc` and rendered back from `index/uploads`; the Documents page's remove button deleted an upload and left the demo library intact; a 120-page synthetic PDF showed polled upload progress and a Cancel that left no row or saved copy, then a small PDF was added and removed through the window | a real 500-page PDF's indexing time; password-protected files; the same filename with different bytes; removing a demo PDF (refused) |
| Page images | `ostep-cpu-intro` p6 rendered at 120 DPI to a 720×1080 PNG in 0.7 s, second call cached; the vector Figure 4.2 is visible; `--images` on a real answer rendered all five cited pages; the window showed source [1]'s page in its pane and opened it enlarged; source rows request a separate 40 DPI thumbnail | scrolling a long source list; DPI and memory on very large pages; a page deleted from under the cache |
| Page-image retrieval | ColSmol-500M auto-selects Intel XPU (bf16) then CUDA (implemented, not measured on NVIDIA) then CPU (fp32); measured on the Arc 140V at ~0.85–0.90 s/page XPU vs 15.9–17.4 s/page CPU OSTEP (~19.7 s/page liec), batch 2; full 1,712-page index built in 26.0 min on XPU; 24-question Phase 2 score: Hit@1 13/24 (54%), Hit@5 23/24 (96%), MRR 0.73, all 3 figure questions in the top 5 (`docs/eval/visual-eval.md`); earlier 256M OSTEP-subset partial run scored 11 questions: Hit@1 5/11 (45%), Hit@5 9/11 (82%), MRR 0.58 | NVIDIA CUDA has not been measured here; a blind or independent tagger; end-to-end answer scoring with images; OCR is out of scope |
| CI | `.github/workflows/ci.yml` runs `python -m unittest discover -s tests` and `npm run build` on Windows | the first GitHub run has not been observed from this machine |

The last column is the point: the report's limitations section can cite this table, and anything not run is marked as not run.

## Embeddings (8 Dec)

`src/embed.py` turns chunk files into vectors through LM Studio's `/v1/embeddings` and caches them.

```bash
python -m src.embed --build
```

Measured on this machine (Windows 11, LM Studio on the Intel Arc 140V GPU, `text-embedding-nomic-embed-text-v1.5`, batch 128):

| Metric | Value |
| --- | --- |
| Vectors | 5,988, one per chunk |
| Dimensions | 768 |
| Vector files | 8 `.npz`, 18.9 MB |
| Build time | 99.5 s for the full corpus |
| Second run | 0 built, 8 cached, 0.0 s |

Rules that make the cache trustworthy:

- `index/vectors/<sha[:12]>.npz` holds `vectors` (float32, N x 768), `chunk_ids`, `model`, `chunks_sha256`, `doc_prefix` and `built_at`. `chunk_ids` join back to the JSONL; the chunk-file hash, model name and document prefix decide "cached" versus "rebuild".
- Change the chunker and the chunk file's hash changes, so the vectors rebuild. Change `embed_model` and they rebuild too. Vectors from two different models are never mixed.
- Writes are atomic (`.tmp.npz`, then replace), so an interrupted build leaves the previous index intact.
- A batch is retried up to three times on a transport error, then split in half if the server rejects its size. That exists because the earlier Ollama build lost its Vulkan runner mid-request (`device lost`): one batch failed, that file was not written, and the rerun resumed from the five cached files. The LM Studio build completed all eight files in one pass.

Sanity check, not an evaluation: embedding *"What is the difference between a process and a program?"* and ranking all 5,988 vectors puts OSTEP page 10 first (0.824), the next chunk on the same page second, and a thread page third - the pages that define the process abstraction.

## Search (8 Dec)

`src/search.py` embeds one question, multiplies it against the saved matrix, and returns the
top chunks with document and page. No vector database: 5,988 × 768 floats is 18.9 MB, and one
`matrix @ query` takes milliseconds, so Chroma or FAISS would add an install and a service
without making anything faster.

```bash
python -m src.search "What states can a process be in?" -k 5
```

The five draft questions. The expected page was fixed by reading that page *before* running
the search, so this is a smoke test, not a blind evaluation:

| Question | Expected page | Top hit | Cosine |
| --- | --- | --- | --- |
| What is the difference between a process and a program? | OSTEP ch. 4, p10 or p1 | p10 | 0.794 |
| What states can a process be in? | ch. 4, p5–p8 | p5 | 0.775 |
| What is the difference between time sharing and space sharing? | ch. 4, p2 | p2 | 0.873 |
| How does the operating system create a process? | ch. 4, p4–p5 | p4 | 0.830 |
| Which registers set the output level of a GPIO pin? | RP2040 datasheet p30 | p30 | 0.844 |

Scores re-measured on 9 Dec after the task-prefix rebuild; all five still put the expected
page at rank 1.

5 of 5 top hits land on the expected page, against a done-when of 3 of 5. Two caveats for the
report: the questions and pages were written by the same person who tuned the chunker, and
five questions cannot measure retrieval quality. That is what the 25–30 tagged questions on
19 Dec are for.

## Answers (8 Dec)

`src/answer.py` retrieves five chunks, expands each to its whole page, numbers the pages
`[1]`–`[5]` with document and page, and gives the model only those sources:

```bash
python -m src.answer "How does the operating system create a process?"
```

Measured on the installed 4B model:

- "How does the operating system create a process?" – a four-sentence answer citing `[1]`,
  `[2]` and `[4]`, with the sources listed as OSTEP pp. 4, 1, 10, 5 and 8.
- "Which registers set the output level of a GPIO pin?" – `GPIO_OUT` and `GPIO_HI_OUT`,
  from datasheet p30, with the p48 read-back note from a second source.
- "What is the capital of France?" – `Not in the documents.`, even though five sources were
  retrieved and scored 0.44–0.46. Retrieval always returns *something*; the refusal comes
  from the prompt and from a check that maps any reply containing the refusal phrase back to
  one exact string.

Two prompt details are deliberate. Thinking is disabled (`think: false`): with it on, a
one-word reply took 18.6 s; with it off, 0.6 s warm. And each source is a whole page capped
at 4,000 characters in an 8k context. Pages, not chunks, because the first version answered
from the five retrieved ~800-character excerpts and failed a question whose answer was split
across two chunks of one page (see below).

### Small-to-big: rank chunks, answer from the page

The failure was reproducible, not a one-off. "explain the osi model with all of the steps
listed" refused twice in a row, even though page 33 of `cn-systems-approach` names all seven
layers. Chunk-level trace:

| Signal | Value |
| --- | --- |
| Chunks retrieved | p32 caption, p31, p33 (`33:4`, about the Internet architecture) |
| Chunk with the layer list (`33:2`) | rank 441 of 5,988 |
| Answer | `Not in the documents.` |

The chunk that ranked was on the right page but held the wrong paragraphs, and the chunk
that held the list never entered the top five. Fix: rank chunks, then put every chunk of the
winning pages in the prompt. Measured after the change:

| Question | Chunk-level prompt | Page-level prompt |
| --- | --- | --- |
| OSI model, all steps | `Not in the documents.` | application, presentation, session, transport, network, data link, physical |
| Steps in process execution | `Not in the documents.` | load, allocate, initialise, start at `main()`, running/ready/blocked, exit |

The same page expansion also shrinks the prompt: five chunks on three pages become three
sources, not five copies of the same page.

`--detailed` is the opt-in profile, so a long answer does not require writing "answer
thoroughly" into the question:

```bash
python -m src.answer --detailed "How does fork return different values in parent and child?"
```

It retrieves six pages, allows 6,000 characters per page, uses a 16k context and adds one
instruction to answer thoroughly with examples. The grounding rules and refusal sentence are
unchanged, and an explicit `-k` still wins. Measured on the fork question: normal mode gave
three sentences from p3; detailed mode gave the numbered parent/child explanation, quoted the
actual `p1.c` code from p2, and cited `[5]` alongside `[2]`.

One limit to state plainly: the **source list is built from retrieval**, not parsed out of the
model's prose, so the pages shown are real. The model is told not to write page numbers in
sentences, but a 4B model can still add a wrong one; the app's citation list does not depend
on it.

This completes the week-1 pipeline, tagged `v0.1`.

## Retrieval fixes - done (9 Dec)

A wrong answer to "expain me the complete process state and demonstrate it using a accii
diagram" started a trace of the retrieval path. Pages 5 and 6 of `ostep-cpu-intro` were
indexed, but the top five sources were TCP connection-state pages, a datasheet page and a
digital-logic page. Three defects were found by reading the code and the saved chunks:

| Fix | Why it mattered | Evidence |
| --- | --- | --- |
| Task prefixes for `nomic-embed-text` | The model is trained with `search_document: ` on stored text and `search_query: ` on questions; Ollama adds neither, so both sides were embedded "wrong" | 8 vector files now store `doc_prefix`; a prefix mismatch is refused, not silently searched |
| Ligature folding | PDFs store `ﬁ`/`ﬂ` as single characters; 3,278 of 5,997 chunks contained them, and a typed `fi` does not match | ligature chunks 3,278 → 0 after rebuild |
| Hyphen join with indentation | `(\w)-\n(\w)` missed `mem-\n     ory`; 255 chunks had a word cut in half | indented hyphen breaks 255 → 0 after rebuild |
| Cache identity includes the prefix | Prefixes change the vectors but not the chunk bytes, so old vectors would be reported as cached and searched with a prefixed question | a legacy file without `doc_prefix` reads as empty and rebuilds |

Rebuild after the loader change: **5,988 chunks** (was 5,997; the hyphen join merged a few),
**5,988 vectors of 768 dimensions, 18.9 MB, 165 s for all eight files**. The five draft
questions still put the expected page at rank 1, so the prefix change did not regress them,
and the OSI list chunk moved from rank 932 to 441.

What the fixes did **not** solve, and this is the useful result:

- The typo-heavy diagram question still retrieves TCP states first. After the rebuild,
  OSTEP pp. 5 and 6 rank 29 and 41 of 5,988 for that exact wording, so page expansion never
  sees them and the answer is confidently about the wrong "state".
- The same question with the typo and the "ascii diagram" instruction removed —
  "explain the complete process state" — ranks p5 first and p6 fifth, and the answer lists
  running, ready and blocked with citations to pp. 5, 9, 8 and 6. That result depends on the
  missing diagram instruction: see the next point.
- Measured again on the longer request "list all the steps the process goes through in it
  execution … and draw an ascii diagram": p5 ranks 2, p10 1, p9 5, but p6 ranks 30, and the
  fourth source is `liec-digital` p349, a sequential-circuit page. The page contains
  "process" 0 times, "state" 20 times and "diagram" 5 times. With wording cleaned up but the
  diagram kept, p349 moves from rank 18 to **1**, while p6 falls to 12 and p8 to 25. So
  "diagram" alone is enough to invert the ranking: an embedding cannot know that a diagram
  of process states belongs to OSTEP while a diagram of a button circuit does not. p6 is
  also the page that holds Figure 4.2, the state-transition diagram the question asks to
  reproduce, and the blocked-state definition the model then reports as missing.

So the remaining failure is query wording, not text quality: "state" plus "diagram" pulls
toward three other documents. The fix that followed the same day was a lexical component
over the top ~50 cosine hits, because "process" is the term that separates the right pages
from the circuit page and cosine does not weight it.

## Chat and your own PDFs - done (10 Dec)

Two product features became real, both on the same retrieval path:

**Live text.** The answer is streamed, not awaited: `llm.chat_stream` reads LM Studio's
Server-Sent Events stream, `ask(..., on_text=...)` forwards each piece to a callback, and the
CLI prints it as it arrives. On LM Studio, "what is a process?" delivered its first piece at
12.4 s and finished at 18.5 s; prompt processing dominates, and streaming cannot shorten that,
but the wait after the first piece is visible instead of a blinking cursor.
Non-streaming remains the default for callers that pass no callback, and the returned
`Answer.text` is still the complete reply.

**A conversation.** `python -m src.chat` keeps the last three turns in the prompt
(citations stripped, because source numbers restart each turn) and, when a question starts
like a continuation ("what about blocked?"), prepends the previous question for retrieval
only; the model still sees the question as typed. Retrieval itself stays stateless, so each
answer's source list is still built from that turn's search. Measured on `ostep-cpu-intro`:
"What states can a process be in?" then "what about blocked?" answered from pp. 5, 6, 8 and
10, with the follow-up retrieving p6 first.

**One document at a time.** `--doc <id>` restricts the cosine search to one PDF's rows.
`python -m src.search --docs` lists the ids. Measured: "which registers set the output level
of a GPIO pin" with `--doc rp2040-datasheet` returned only datasheet pages (p30, p48, p51).

**Your own PDF.** `python -m src.library add paper.pdf` chunks and embeds the file with the
same hash cache as the corpus, then records its source path in `index/library.json`. It
refuses a second PDF that would reuse an existing document id (two files with one id would
merge silently in search) and refuses a file with no text layer.
`python -m src.library list` / `remove` manage imported documents; the curated corpus is
changed only through `data/sources.json`. End-to-end check: a three-page PDF was added,
asked (`--doc`, answer cited its p1 at 0.882) and removed in one session.

```bash
python -m src.chat                                # all documents
python -m src.chat --doc ostep-cpu-intro          # one PDF
python -m src.library add "C:\path\to\paper.pdf"
```

## Hybrid ranking - done (14 Dec)

Cosine finds meaning and ignores words. BM25 does the opposite. The two are now fused by
Reciprocal Rank Fusion over pages, with one extra rule: if the question repeats a content
word, a page without that word is not a candidate.

| Query | p5 | p6 (Figure 4.2) | `liec-digital` p349 |
| --- | --- | --- | --- |
| the original typo/diagram question | 1 | **3** | gone |
| cleaned up, diagram kept | 1 | **4** | gone |
| cleaned up, no diagram | 1 | 9 | gone |

The original question now answers from p6: the blocked-state definition is present, and the
ASCII diagram's transitions are cited to the page that holds Figure 4.2. The third row is a
recorded miss — without the word "diagram" the figure page falls below several legitimate
process pages — not something the numbers hide.

`src/lexical.py` is the new half: a tokenizer that keeps `gpio4` and `0x40014000`, a minimal
plural stemmer (`states → state`, but `processor` stays its own word), BM25 with query-term
frequency, and the gate. `search_pages()` ranks pages directly: the cosine score of a page is
its best chunk, BM25 is computed over the page's tokens, and the two rank lists are fused.
`ask(..., hybrid=None)` follows the saved setting; `--no-hybrid` reproduces the old cosine
ranking so the two can be compared on the same question.

Two design candidates were measured and rejected in the process: a coverage ratio (BM25 was
already doing its job, and coverage cost p6 five places) and chunk-level fusion (it inflated
pages that happened to have several chunks near the top). Both are written up, with numbers,
in `docs/hybrid-ranking.md`. Query cost is 28–264 ms including a one-off 0.3 s index build.

## Evaluation - Phase 1 baseline (12–15 Dec)

The five draft questions were a smoke test written after reading the corpus, so they cannot
carry a report claim. They are replaced by `data/questions.jsonl`: one JSON object per line
with the question, its tag, the page(s) that genuinely answer it, and a note saying what on
the page is the evidence. The note is written before the run so the sheet is not bent to fit
the result. Absent-topic questions have an empty `expect` list and tag `refusal`.

`src/evaluate.py` scores three separate things:

```bash
python -m src.evaluate                  # retrieval only: rank of the first expected page
python -m src.evaluate --answers        # also call the model: cited page and refusal
python -m src.evaluate --tag figure -k 10
python -m src.evaluate --no-hybrid      # cosine-only comparison
python -m src.evaluate --answers --out docs/eval/phase1-text.md
```

Retrieval reports Hit@1, Hit@k and MRR per tag. `--answers` parses the `[n]` markers the
model actually used and checks whether one points at an expected page — a page being in the
prompt is not the same as a page being cited. Refusal questions score only whether the reply
is exactly `Not in the documents.` Nothing here judges prose quality; that stays hand-scored.

The first pass on 12 Dec used 15 questions (13 answerable, 2 absent) and scored 13/13 in the
top 5, 6/13 at rank 1, MRR 0.71, with 2/2 refusals. On 15 Dec the sheet was expanded to 29 and
the run repeated; the numbers below are the larger run. Twenty-nine questions are in the
sheet: 24 answerable across definition, procedure, mechanism, table, figure and compare, plus
5 absent topics. Every expected page was opened and quoted before the question was written
down, and each note says what on the page answers it.
Q08 is deliberate: the OSI stack is Figure 1.13 on p32, while the layer names are mostly in the
prose on p33, so both pages are acceptable. That is a page-image case, not something
the text score should hide.

| Tag | n | Hit@1 | Hit@5 | MRR | Cited | Refused |
| --- | --- | --- | --- | --- | --- | --- |
| definition | 7 | 3/7 | 7/7 | 0.67 | 7/7 | — |
| compare | 4 | 1/4 | 4/4 | 0.56 | 4/4 | — |
| mechanism | 4 | 3/4 | 4/4 | 0.83 | 4/4 | — |
| figure | 3 | 0/3 | 3/3 | 0.50 | 3/3 | — |
| procedure | 3 | 3/3 | 3/3 | 1.00 | 3/3 | — |
| table | 3 | 1/3 | 3/3 | 0.61 | 3/3 | — |
| refusal | 0 | — | — | — | — | 5/5 |
| **overall** | **24** | **11/24 (46%)** | **24/24 (100%)** | **0.69** | **24/24** | **5/5** |

For this frozen Ollama pass the honest headline is Hit@1 46%, not Hit@5 100%: every expected
page was somewhere in the prompt, but a different page was ranked first in more than half the
runs. The figure tag is the clearest pattern (rank 2 all three times). Retrieval takes 40–540
ms; a streamed answer takes about 13 s on CPU. The full run, including per-question ranks and
cited pages, is in `docs/eval/phase1-text.md`. This is the before column for the 19 Dec
milestone; a second tagger is still open. After the LM Studio re-embed on 31 Dec, a
retrieval-only re-run on the same 29 questions kept 24/24 inside top 5, put an expected page
first in 12/24 (Hit@1 50%) with MRR 0.69, and the 24-answer run below also put an expected page
first in 12 of 24.

One case the cited column hides: q16 ("What is a race condition?") retrieved the OSTEP page and
cited `liec-digital` p313 and p316 as well — the same phrase appears in the relay-circuit
chapter, and the answer mixed the two senses. A cited page being an expected page is not the
same as the answer being right, which is why answers are still hand-read.

### Hand-scored answers (31 Dec 2026)

The citation column above does not judge the prose, so the fixed 24-answer set — every answerable
question in the sheet (q01–q13, q16–q26; the five refusal questions excluded) — was scored by hand
against the evidence notes:

```bash
python scripts/run_hand_score.py --out docs/eval/hand-score-31-dec.json
```

The script runs `evaluate(..., answers=True)` for those 24 questions on the current LM Studio build
(`qwen3.5-4b`, top 5 pages, hybrid, default `ask()` call) and saves each answer with its evidence
note, retrieved and cited pages and latency. On 31 Dec 2026 the result was **20 correct, 4 partly,
0 wrong**: all 24 cited an expected page, and the retrieved lists put an expected page first in
12 of 24 (Hit@1 50%). The four partly answers were q05 (gave the loading
step but omitted stack, heap and I/O setup), q09 (replaced Running→Blocked with a Ready→Blocked
transition that does not exist), q16 (led with the relay-circuit sense of race condition before
the concurrency sense) and q19 (gave the latch states but omitted the cross-coupled NOR feedback).
The 24 answers took 550.7 s in total, mean 22.9 s per answer (13.5–39.8 s). Scoring was done by the
author, not blind and not machine-checked, and it is one model and one run; q16 is the score
another grader could fairly call wrong. Per-question reasons and the full answers are in
`docs/eval/hand-score-31-dec.md`.

## Desktop window - pixeloPDF (26-29 Dec)

`python -m src.desktop` opens **pixeloPDF**: a narrow nav, a work column and a cited-page pane.
The front end is React + Vite in `web/`; Python serves the build on `127.0.0.1` and the page
calls `src/server.py`, which drives the same `ChatSession` as the terminal. One retrieval path,
one answer path; the window owns no retrieval logic.

![First screen: terminal-style greeting, indexed documents and the sample questions](docs/ui/web-empty-29-dec.png)

![An answer with cited pages first and retrieved-but-uncited pages marked](docs/ui/web-answer-29-dec.png)

![Documents: upload and remove your own PDF beside the bundled demo library](docs/ui/web-documents-29-dec.png)

![Settings: models, retrieval depth and a live LM Studio test](docs/ui/web-settings-29-dec.png)

![The first-run banner when LM Studio cannot be reached, with the base URL and a re-check button](docs/ui/web-first-run-31-dec.png)

**Look.** The window is a terminal: JetBrains Mono for text, Space Mono for headings, a deep slate
ground with one lime accent, 2px panes whose title sits on the top border, a `$` prompt, a block
cursor after a page title, and a soft neon glow on active edges. The glow is a set of CSS tokens,
so it can be turned off in one place; the white theme already sets them to `none` because a halo
smudges on a projector. Two themes ship - `black` (default) and a high-contrast `white` for
projectors; the `T` key or the sidebar chip switches, and the choice is kept in `localStorage`.
The three zones stayed - nav, work column, cited page - because the cited page is the point of
the app.

**Why React.** The first pass was PySide6; every visual change meant QSS and repaint debugging.
The shell moved to the same pattern as the other desktop project: a built web front end, a fixed
loopback port and a pywebview/WebView2 window. CSS is the reason, not a claim that Qt could not
do it. The Qt package and `src/ui/` were deleted; keeping both would mean two UIs to keep correct.

**First screen.** "Ask your PDFs", an index card with the document and page totals, one suggestion
per tag (definition, figure, table), and **Recent questions** from `localStorage`, so a question
can be run again after a restart. Clicking a suggestion scopes that PDF and fills the input
without sending.

**Ask and stream.** `POST /api/ask` returns newline-delimited JSON; the browser reads the byte
stream and paints each piece, then the answer event, then one page event per cited page. There is
no websocket and no second request. The stream is the one place the protocol bit: the handler
defaulted to HTTP/1.0, where browsers ignore `Transfer-Encoding: chunked`, so the hex chunk
length arrived as the first body line (`1e`, which parses as `1` followed by garbage). Setting
HTTP/1.1 fixed it.

**Stop and timeouts.** While a question runs the send button becomes **Stop**, and Escape does
the same thing. Stop aborts the fetch; the server sees the closed socket on its next write,
closes the LM Studio stream so generation stops, and releases the conversation's ask lock. The
part text already painted stays on screen with a note that it is not saved and has no citations,
and it is left out of History. The lock can outlive the abort while the model is still producing
its first piece (about 12 s on this machine), so a question asked in that window is answered by
waiting for the lock and retrying rather than showing "already answering" as a failure. The same
socket timeout that used to surface as a bare `TimeoutError` now names the seconds and points at
**Request timeout** on the Settings page. `web/scripts/stop-check.mjs` drives the button, Escape,
the History check and a follow-up ask in Edge.

**Citations, not just retrieval.** Source blocks in the prompt are labelled with the manifest
title (`OSTEP, Ch. 4 The Abstraction: The Process`) rather than the slug, with the id as the
fallback for uploads or a missing manifest. The answer is scanned for `[n]` markers; markers outside the
source range are dropped from the text, and each source records whether the reply actually cited
it. The source list puts cited pages first and shows a `2/5` count, with a `retrieved` pill on
pages that were retrieved but not used. If the reply cites nothing, the block says so instead of
claiming five sources. A reply only counts as a refusal when it is the refusal sentence or starts
with it - a real answer that happens to quote the phrase is kept.

**Cited pages.** Each row carries a marker, the document, a page pill, a 40×52 thumbnail rendered
at 40 DPI and an `image` pill once the render lands. The first cited page opens in the pane when
the answer arrives; clicking a row or a `[n]` marker in the answer swaps to that page. The pane is
a viewer, not a stamp: clicking the page opens it over the window at its natural size and the
enlarged view scrolls when the page is taller than the window, with the close button pinned in
place. Escape or the close button returns. A refusal has no sources and clears the pane.

The first version had a real bug here: a source object carries `doc_id`, the pane reads `doc`,
so clicking a row requested `doc=undefined` and the image 404'd. Mapping happens in one place
now, and `web/scripts/pane-check.mjs` drives every path (row, `[n]`, enlarged view) in Edge. The
check reads the expected page from the row it clicks, because cited-first sorting changes the
order between answers.

**Upload, remove and the demo library.** The plus in the nav and on the index card opens a file
picker; `POST /api/upload` takes the PDF as raw bytes (Python 3.14 dropped `cgi`, so there is
no multipart parser), saves it under `index/uploads`, and starts a background indexing job,
answering 202 with a job id. The window polls `GET /api/upload/status?job=...` every 300 ms and
the Documents page shows the file name, two explicit rows — **Text embedding** and **Image
embedding** — with each phase's live state, item count and percentage, and a **Cancel** button.
The snapshot carries `phases.text` and `phases.image` alongside the older `stage`, `done`,
`total` and `percent` fields. `POST /api/upload/cancel` asks the job to stop; the progress callback checks
between embedding batches, removes the saved copy and any partial chunk file, and reports
`cancelled` so the page shows "Indexing cancelled. Nothing was added." Only one upload indexes
at a time (a second gets 409); a cancel that arrives after the last batch also removes the
registry entry. Embedding happens on this machine through the same `library.add_pdf` the CLI
uses. The Documents page shows **Your PDFs** first and the **Demo library** below it: uploads sit
beside the eight bundled PDFs and never replace them. A remove button on an uploaded row calls
`DELETE /api/documents`, drops its chunks and its saved copy, and starts a new chat because old
turns may cite a page that no longer exists. The bundled corpus is refused.
`web/scripts/upload-check.mjs` drives the two embedding rows, Cancel and a successful add/remove
in Edge; it was run on a synthetic 30-page PDF (240 chunks), read `128 of 240 text chunks
embedded` (53%) with image embedding queued, cancelled with no row or saved copy left, then
added and removed a small PDF. That is a synthetic two-page test file, not a real 500-page PDF.

**Scope and reset.** The select in the composer writes `session.doc_id` at ask time, the same
switch as `--doc`. Clear starts a new session and returns to the greeting. Enter sends.

**Settings.** It edits the model route (LM Studio, Ollama, OpenVINO Model Server or a custom
OpenAI-compatible server), the answer model, the embedding model, `top_k` (1-10, default 5),
hybrid ranking, the base URL and the request timeout. Changing the embedding model is allowed but
explicit: the text vectors store the old model name and search refuses a mismatched query model
until the Rebuild text index button in Index maintenance (or `pixeloPDF rebuild-text --force`)
rebuilds them. The **Test** button calls
`<base_url>/models` on the selected route and reports the available and missing model ids, with a
route-specific hint to start the server or load the missing model; a stopped server is shown as a
message, not a crash. The page also shows which keys an environment variable currently overrides,
so a saved value that cannot take effect says so. `POST /api/settings` validates keys, types,
ranges and provider ids, saves atomically, and applies to the next question without a restart.

**History.** Every answer is saved in this browser's `localStorage` as a conversation: the
question, the answer text, the model name and the source metadata (marker, document, page,
cited, score, thumbnail URL). No image bytes are stored, so a saved turn stays a few kilobytes.
The entry id is the session id, so a follow-up replaces its row instead of adding another. The
page lists the last 20 conversations with turn and source counts, reopens one into the work
column with its scope and first cited page, deletes one, or clears the list after a confirm.
Opening a saved conversation keeps its id, so a follow-up can still use the server's context
when the API has not restarted. In the desktop app the loopback origin is fixed
(`http://127.0.0.1:48732/`) and `src/desktop.py` starts WebView2 with `private_mode=False` and
an explicit profile at `%LOCALAPPDATA%\pixelopdf\webview`, so History survives closing and
reopening the app; clearing site data or deleting that profile folder removes it. Uploads and
settings are separate and untouched.

![History: the saved conversation, its turn and source counts, and reopen or delete](docs/ui/web-history-31-dec.png)

**Nav.** Documents, History and Settings are real pages; none of the four nav items is a dead end.

**Check and package.** `web/scripts/shot.mjs` screenshots the running window through Edge for
the visual check (`SHOT_ROUTE=Documents` reaches another page, `SHOT_ZOOM=1` opens the page
viewer); the empty, answered, documents and enlarged states are in `docs/ui/`. `build-desktop.bat`
produces `dist\pixeloPDF\`, and `build-installer.bat` adds the Inno Setup installer. The app is
onedir, not onefile: unpacking the corpus and runtime on every launch costs seconds. The frozen
build copies its bundled seed index to `%LOCALAPPDATA%\pixelopdf\index` only when that folder
does not exist yet, so imported PDFs, rebuilt or deleted vectors and the page cache survive
upgrades without being overwritten or resurrected. The
version string lives once in `VERSION`; `installer.iss` reads it at compile time and
`src/server.py` uses it for the health check and logs. The base PyInstaller payload is built
by `src/packaging.py`: only the redistributable PDFs, their chunk/text-vector files,
`src/vision_worker.py` as data, `web/dist`, `VERSION` and non-PDF data are included, so OSTEP
chapters, user uploads, `index/visual` vectors, Hugging Face caches and the vision runtime
never enter the installer. Both build scripts run `python -m src.packaging --check` first and
refuse to build when the base inputs (`web/dist/index.html`, `VERSION`,
`pixeloPDF.cmd`, `data/sources.json`, `src/vision_worker.py`) are missing. `pixelopdf.spec` excludes torch,
torchvision, transformers, sentence-transformers, peft, accelerate, huggingface_hub, kernels
and optional training backends from the frozen base app, because the user-managed worker runs
under the interpreter selected in Settings. Page-image retrieval and the hosted answer route
are verified by unit tests; the installer was not rebuilt for this split.
`python scripts/make_source_zip.py` writes a clean `dist/pixeloPDF-source.zip`
from tracked files (no `build/`, `dist/`, `__pycache__/`, `.venv/`, local PDFs or `.env`) and
rejects the archive if any forbidden path is inside. The author reports the installer installs
on the college system, but no clean Windows VM check has been done (item 5.2), and LM Studio
with both required models remains a target-machine prerequisite.

## Close-out: final state

**Final state (25 Dec 2026).** The project is feature-complete: every planned capability is built
and verified on this machine, and no project work remains. The base-only Windows app is
self-contained (PyInstaller onedir and Inno Setup installer; no Python or pip for text, uploads,
retrieval, Settings, History or the window). Page-image retrieval is user-managed through
PyTorch/torchvision, `sentence-transformers[image]`, `peft` and `accelerate` in an interpreter
chosen in Settings; ColSmol weights are fetched once into the app-owned cache
`%LOCALAPPDATA%\pixelopdf\cache\huggingface`, or read from a folder on any drive set as **Image
model cache folder** / `PIXELOPDF_VISION_CACHE`. Settings → Index maintenance rebuilds or deletes
the text index, page-image index and cache with progress, Cancel, confirmation and rollback; the
installed `bin\pixeloPDF.cmd` puts the console CLI on PATH so `pixeloPDF rebuild-text --force`,
`pixeloPDF rebuild-visual --force`, `pixeloPDF rebuild --force`, `pixeloPDF delete-text`,
`pixeloPDF delete-visual`, `pixeloPDF delete-cache` and `pixeloPDF cache-info` work from any
folder. Verified: 390 unittest checks, the packaging check, real-Edge UI checks, the installer
compiled and installed, the app and CLI smoke-tested locally, and CI running on GitHub Actions.
Only external verification remains, and it needs hardware or people not available here: a clean
Windows VM install, NVIDIA CUDA timings, and an independent second tagger / blind scoring.
Report, submission and viva are separate deliverables, not remaining project features. The dated
entries below are kept as written.

Week 2 closed the buffer and the sheet expansion: the hybrid ranker landed on 14 Dec, the
sheet reached 29 questions on 15 Dec, and the ground-truth pass on 17 Dec signed off every
expected page. 19 Dec started the page-image stage: `src/pageimage.py` renders a cited page
to PNG, cached by document hash, DPI and page number, because the vector-figure finding
proved embedded-image counts cannot find the figures that matter. `python -m src.answer
--images` already prints the rendered pages for an answer. The desktop window started on 26 Dec
with its first visual pass, then moved from Qt to React + Vite in a pywebview window; the
PyInstaller and Inno Setup pipeline was carried over from the other desktop project. It runs
the same session as the terminal, opens on the greeting with three questions from the sheet,
streams the answer, and turns the cited pages into rows with pills and thumbnails beside the
page image. On 28 Dec the plus and the Documents page began adding PDFs through the window,
with the eight demo PDFs kept in their own section. On 29 Dec the window was reskinned as
**pixeloPDF**: a terminal-style black/white UI, cited-first sources, recent questions, a remove
button, and the loopback API hardened with a Host check and a token. The same week added a
Settings page with a live local-model test, a rotating log file, CI for the tests and the web build,
and a scrollable enlarged page viewer. On 31 Dec History became a real page: answers are saved
in the browser, a conversation can be reopened with its scope, and the list can be cleared. On
31 Dec the model backend moved from Ollama to LM Studio after Ollama's GPU runner proved
unreliable; the corpus was re-embedded, the defaults and the Setup/Settings checks followed, and
the icon is a glowing lime tile with code brackets, a pixel P and a magnifier. The same block added Stop/Escape for a streaming answer, a timeout
message that names the Request timeout setting, and manifest titles in the prompt. Uploads now
run as a background job with a polled percentage and a Cancel button that stops between batches
and leaves nothing behind. The fixed 24-answer set was hand-scored on the LM Studio 4B build:
20 correct, 4 partly, 0 wrong (`docs/eval/hand-score-31-dec.md`). The Settings page now edits the
provider route too (LM Studio default, optional Ollama, OpenVINO Model Server or generic
OpenAI-compatible) and the embedding model; search refuses vectors built with a different model
until the Rebuild text index button (or `pixeloPDF rebuild-text --force`) rebuilds them, so a
route change cannot silently corrupt retrieval; the same holds for page-image vectors, rebuilt
the same way in Settings.

**Target and remaining work (16 Dec revision).** The author estimated the project is 70–80%
complete and set **31 Dec 2026 as the planned final date** - a self-set target, not a deadline
the mentor imposed, expected to be met at or before it. **15 Jan 2027 is the only hard limit**
(final submission for all). Remaining before 31 Dec: the installer rebuild and clean-VM check (the author reports
the installer works on the college system and installs the Python packages; LM Studio with
both models stays a target-machine prerequisite), hardware fallback, storage view, composer,
diagram limits written down, and a feature freeze on 31 Dec. The qwen3.5-9b comparison was run as a short
3-question performance check and is documented in `docs/eval/qwen-9b-perf.md`; it is not a
hand-score benchmark. January (1–15 Jan) is report writing and submission only; demo and
presentation preparation follows in Feb–Mar.

**Page-image retrieval (ColSmol), the final feature.** A cited page still renders to the pane;
the second stage encodes rendered pages with ColSmol-500M by default (256M is also in the setup
script) into ~871 patch vectors of 128 dims and ranks pages by MaxSim (`src/visual.py`).
`src.visual.ColSmolEmbedder` auto-selects device and dtype: Intel XPU (bf16), then NVIDIA CUDA
(bf16 when supported, else fp16), then CPU (fp32); `--device` and `--dtype` override it. The XPU
path was measured on the development laptop's Intel Arc 140V with `torch==2.16.0+xpu` and driver
`32.0.101.9261`: ~0.85–0.90 s per 120-DPI page in the full build, roughly 17–22× faster than CPU
fp32's 15.9–17.4 s/page on OSTEP and ~19.7 s/page on liec. A batch-size sweep on dense pages
measured batch 2 fastest; batch 4/8 were slower and batch 16 exceeded the 8 GB shared GPU memory,
so the default stays 2. The CUDA path is implemented and auto-detected from `nvidia-smi` but was
not measured on NVIDIA hardware here.

Retrieval (`src/retrieval.py`) keeps the image stage as a second modality: text retrieval ranks
pages from chunks/cosine+BM25, the visual index ranks pages by MaxSim, and the two page lists
are fused with Reciprocal Rank Fusion over text top-5 and visual top-10 (`VISUAL_WEIGHT = 1.0`,
`RRF_K = 60`). On the 24-question Phase 2 sheet this scored Hit@1 14/24, Hit@5 24/24, MRR 0.750,
against text-only Hit@1 12/24, MRR 0.701 and visual-only Hit@1 13/24, Hit@5 23/24, MRR 0.729.
When the vision interpreter is absent or not ready, search falls back to text-only with a surfaced
notice and uploads index text-only with the image phase marked skipped; a model mismatch degrades
to text, and a present-but-corrupt visual index raises an error instead of hiding itself.
Uploading a PDF indexes both text and page images in one staged, cancellable job when the user's
vision interpreter is ready: it builds vectors in a sibling staging directory, promotes only on
success, and restores the previous text and visual files if any step fails. (The dated build
measurements below are from the earlier bundled-vision build; the current split moves PyTorch, the
ColSmol cache and `index/visual` out of the installer into the user-managed interpreter described
under Setup, while the base app is built from `src/packaging.py` and `pixelopdf.spec` as a
base-only bundle.) The earlier rebuilt frozen app (`dist\pixeloPDF`, 8,057 files, 3,938,522,521 bytes / 3.67 GB;
`pixeloPDF.exe` 89,289,040 bytes) was verified end to end in an isolated `PIXELOPDF_HOME`:
the upload job reported `phases.text` and `phases.image` both `done` (2/2), logged
`page-image encoder using torch device=xpu dtype=bfloat16`, loaded `torch_xpu.dll` plus
`ur_adapter_level_zero.dll`, `ur_adapter_level_zero_v2.dll` and `UMF.dll` from the bundle,
wrote `visual/xpu-test/meta.json` plus two 128-d `.npy` page vectors, and the earlier build's
check confirmed page PNG rendering and History surviving an app restart through WebView2 CDP.
The rebuilt Inno Setup installer is `dist\pixeloPDF-Setup.exe` (2,172,672,414 bytes / 2.02 GiB,
compiled 20 Dec 2026 in 915.2 s, SHA-256 `C096522C015D89EB0E360E0277EE13B7B915E931BE2760D45C1A23C5A2A9BE00`).
The silent upgrade finished in 136.8 s and installed the rebuilt `pixeloPDF.exe` with the three
XPU runtime DLLs under `_internal`. A clean Windows VM and NVIDIA CUDA hardware were still not
available for measurement.

`scripts/setup-vision.bat` detects the machine and installs the matching PyTorch build (Intel XPU
when the Arc driver is ≥ `32.0.101.9033`, CUDA when `nvidia-smi` is present, otherwise CPU) plus
`sentence-transformers[image]`, `peft` and `accelerate` (the checkpoints are LoRA adapters), and prefetches the
weights; `scripts/smoke_vision.py` checks one real page encodes on the selected runtime. The
index is offline and resumable, one file per page (`scripts/build_visual_index.py`), and pages
can be encoded in batches (`--batch-size`, default 2) with a terminal prompt
`Should I start pages X? [y/N]` before each batch (`--no-confirm` skips it). ~284 KB per page,
so the 1,712-page corpus is about 500 MB; the full XPU build finished in 26.0 min (1,481 pages
encoded in that run, 231 already present). `scripts/eval_visual.py` scores it on the tagged
sheet. Full 500M result on 18 Dec over all 8 documents (1,712 pages, 24 questions, 0 skipped):
Hit@1 13/24 (54%), Hit@5 23/24 (96%), MRR 0.73, all 3 figure questions in the top 5 (q08 rank 1,
q09 rank 1, q22 rank 3), mean warm query time 0.73 s (`docs/eval/visual-eval.md`,
`docs/eval/visual-eval.json`). The only expected page outside the top 5 is q02 at rank 6. The
earlier 256M OSTEP-subset partial run (11 questions scored, 13 skipped) recorded Hit@1 5/11 (45%),
Hit@5 9/11 (82%), MRR 0.58 and is kept as history in the same file. A question that describes only
a figure still benefits from naming its topic, and no page is OCR'd; the rendered pane remains
how a reader sees the diagram.
