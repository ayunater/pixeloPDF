# Progress report: what exists, why, and how to explain it

pixeloPDF: a desktop multimodal RAG assistant for technical PDFs. Ask a question, get an
answer grounded in your own documents, with the document and page cited, and the cited
page image shown beside the answer. Text retrieval comes first; a cited page is rendered on demand so a diagram can be read
beside the answer. The second, page-image retriever (ColSmol) is the final feature: it encodes
rendered pages and ranks them by MaxSim. Earlier notes that it was cut from scope at the end
of week 4 were wrong and were corrected on 16 Dec; its cost and limits are in the known limits.

Everything below is implemented, run on real files, and committed.

---

## 1. The pipeline, and how far it is built

```
PDF ──► pages ──► chunks ──► vectors ──► search ──► answer
        done      done       done        done       done
```

| Stage | What it does | Status |
| --- | --- | --- |
| Load | PyMuPDF reads each page, keeps page number, size, image count | done |
| Chunk | cuts text into 800-char pieces that never cross a page | done |
| Embed | `text-embedding-nomic-embed-text-v1.5` via LM Studio by default (optional Ollama/OpenVINO/OpenAI-compatible routes), 768-dim, with the model's task prefixes, cached on disk | done |
| Retrieve | top-k by cosine similarity over chunks, then expand the winning chunks to whole pages | done |
| Answer | 4B model writes the reply from the retrieved pages, cites pages | done |

The backend is plain functions (`ask(question)` returns answer + sources); `src.chat` wraps
that in a session, and `src.library` adds a PDF to the same index. The desktop window started
on 26 Dec as a React + Vite front end (`web/`) served by `src/server.py` and shown through
pywebview in a WebView2 window (`src/desktop.py`): nav, greeting with real questions from the
sheet, streamed chat, source rows with page pills, a cited-page pane and its enlarged viewer.
From 28 Dec the plus in the nav and the Documents page add a PDF through `POST /api/upload`;
the upload is saved under `index/uploads`, embedded on this machine and listed beside the
bundled demo library rather than replacing it. Since week 4 the upload runs as a background
job: the window polls `GET /api/upload/status`, shows separate **Text embedding** and
**Image embedding** rows with per-phase state, count and percentage, and
`POST /api/upload/cancel` stops it after the current embedding batch and removes the saved
copy, partial chunk file and visual folder. History became a real page on 31 Dec and now survives app restarts: `src/desktop.py` starts WebView2 with a persistent profile under `%LOCALAPPDATA%\pixelopdf\webview` instead of pywebview's throwaway default. The installed base app is self-contained (PyInstaller-bundled Python; the target user needs no Python or pip for PDFs, text embedding, retrieval or the WebView window). Page-image retrieval is user-managed: the base app ships `src/vision_worker.py` as data and runs it under an interpreter chosen in Settings → Page-image retrieval (or auto-detected), where the user installs PyTorch/torchvision (XPU, CUDA or CPU wheels), `sentence-transformers[image]>=6.0`, `peft` and `accelerate` and caches ColSmol weights. Without a ready interpreter, uploads index text only and mark the image phase skipped with a notice; text and page-image embeddings always stay on this machine. The answer route can instead be switched to a hosted answer-only API (Ollama Cloud or any OpenAI-compatible endpoint) with its own base URL, model id and write-only API key; the setup check tests the hosted and local embedding routes separately. Earlier bundled-vision builds (20 Dec) needed Intel's Level Zero adapters and UMF in the package, logged the resolved device/dtype, and serialised first-launch index seeding (`src/paths.py`) to avoid a WebView2 startup copy race; those measurements remain historical, while the current split excludes torch, transformers, kernels and all model caches from the base payload. A clean-VM installer confirmation is still open (item 5.2).
On 31 Dec the model backend moved from Ollama to LM Studio and the corpus was re-embedded; LM Studio serves an
OpenAI-compatible API on the same machine. Settings can also switch to Ollama, OpenVINO Model Server or
another OpenAI-compatible route, with route-specific validation and hints (`src/providers.py`); changing the
embedding model is refused at query time until the text vectors are rebuilt. Page-image retrieval (ColSmol)
is the final feature, built in `src/visual.py` with its own offline index. `ColSmolEmbedder` auto-selects
Intel XPU (bf16), then NVIDIA CUDA (implemented, not measured on NVIDIA hardware here), then CPU (fp32);
on the development laptop's Intel Arc 140V the XPU path measured ~0.85–0.90 s per 120-DPI page in the
full build (batch 2), vs 15.9–17.4 s/page CPU on OSTEP (removed in v1.0.2) and ~19.7 s/page on liec.
On the earlier 8-document corpus the full 500M index built all 1,712 pages in 26.0 min on XPU, and
the 24-question Phase 2 score was Hit@1 13/24 (54%), Hit@5 23/24 (96%), MRR 0.73, all 3 figure
questions in the top 5 (`docs/eval/visual-eval.md`); the earlier 256M OSTEP-subset partial run
scored 11 questions (13 skipped). The index has not been re-scored on the current 4-document corpus. The earlier
"cut" notes were corrected on 16 Dec. The author's 16 Dec estimate is 70–80% complete, with a self-set planned
final date of 31 Dec (not a mentor-imposed deadline; 15 Jan is the hard submission limit);
January is report and submission only.

## 2. What is built

| File | Lines | Job |
| --- | --- | --- |
| `src/loader.py` | 217 | PDF → `Document` with `Page` objects, each carrying its 1-based page number; folds ligatures and rejoins hyphenated line breaks |
| `src/chunker.py` | 294 | `Page` text → `Chunk` records, page number preserved |
| `src/corpus.py` | 127 | reads the corpus manifest, warns on pages with no text, builds all chunk files; maps document ids to manifest titles for the prompt (id as fallback); `bundle` flag defaults to true (no current corpus entry sets it false; retained for non-redistributable documents) |
| `src/version.py` | 26 | reads the root `VERSION` file once; `src/server.py` and `installer.iss` both use that string |
| `src/packaging.py` | 167 | builds the base PyInstaller payload: `bundle`-true manifest PDFs, their chunk and text-vector files, `src/vision_worker.py` as data, `web/dist`, `VERSION` and non-PDF data; `check_base_bundle` refuses a build missing `web/dist/index.html`, `VERSION`, `data/sources.json` or the worker script; leaves any `bundle: false` documents, uploads, the page cache, `index/visual`, Hugging Face caches and the entire vision runtime out |
| `src/paths.py` | 212 | per-user settings folder, project index folder, bundles the frozen app's seed index and recursively adds missing bundled files under a lock so concurrent first-launch requests do not race, upload folder, log folder, bundled `vision/hf_home` lookup (used only as a legacy offline cache when present), `vision_worker()` path |
| `src/settings.py` | 171 | the only module that reads/writes `settings.json`: defaults (local route, vision interpreter/model/device, hosted answer route), env overrides, atomic save |
| `src/logs.py` | 103 | one rotating log file and hooks for uncaught exceptions; the folder opens from Settings |
| `src/embed.py` | 426 | chunks to 768-d vectors through the selected local route with the model's task prefixes, cached by chunk hash, model and prefix; retries transient transport failures and reports provider-aware errors |
| `src/llm.py` | 304 | one OpenAI-compatible client for the selected local route (LM Studio default) and hosted answer-only routes: model list, chat and SSE streaming, provider-aware unreachable/timeout errors, Bearer auth when an API key is supplied, and thinking disabled via `reasoning_effort` only on routes that support it |
| `src/providers.py` | 314 | registries shared by the transport, settings API, setup check and React UI: local routes (LM Studio default, Ollama, OpenVINO Model Server, generic OpenAI-compatible) plus hosted answer-only routes (Ollama Cloud at `https://ollama.com/v1`, generic OpenAI-compatible hosted API), and `answer_target()` choosing local vs hosted fields with the API key isolated to hosted answers |
| `src/search.py` | 486 | question → cosine hits with the query prefix, optional single-document scope, expansion to whole pages; hybrid mode fuses page-level cosine and BM25 (see `src/lexical.py`); the matching chunk is kept as the page anchor; refuses vector files built across mixed embedding models and refuses query models that differ from the saved vectors |
| `src/lexical.py` | 211 | page-level BM25 and the repeated-term gate: tokenizer, minimal stemmer, term counts, document frequencies |
| `src/answer.py` | 444 | retrieved pages, numbered and labelled with their manifest title, become the prompt; `top_k` for normal mode, six for `--detailed`; drops out-of-range markers, flags cited sources, windows a long page around the matching chunk; optional history, live text callback and text+visual page fusion |
| `src/chat.py` | 204 | a terminal conversation: follow-up retrieval, last three turns, streamed output, `/sources`, `/exit`; owns/forwards the optional visual service |
| `src/library.py` | 406 | add/list/remove a user PDF: chunk, embed, stage page-image indexing, registry at `index/library.json`, duplicate-id and no-text refusals; when the user's vision runtime is unavailable it indexes text only and records the reason; failed/cancelled indexing restores text + previous visual files |
| `src/retrieval.py` | 349 | page retrieval fusion (RRF over text top-5 + visual top-10, visual weight 1.0), `VisualService` with staged builds, live-index model checks and mismatch degradation to text, cache invalidation/reset, missing-vs-corrupt index distinction, install hint when no interpreter is usable, and `last_visual` recording why an upload skipped images |
| `src/evaluate.py` | 365 | run the tagged question sheet: retrieval ranks, cited pages, refusals, per-tag table |
| `src/pageimage.py` | 286 | cited page → cached PNG, keyed on document hash, page and DPI; renders vector figures instead of harvesting embedded images |
| `src/server.py` | 1190 | the window's seam: health with an app marker and version (read from `VERSION`), documents with a demo/user flag, suggestions filtered to documents actually in the index, `POST /api/ask` as newline-delimited JSON (a closed reader raises `ClientGone` so the model stream closes), uploads as a background job (`POST /api/upload` returns 202 with a job id, `GET /api/upload/status?job=...` reports overall stage/done/total/percent plus `phases.text` and `phases.image` state/count/percent, `POST /api/upload/cancel` stops between batches and removes the saved copy, one upload at a time), `DELETE /api/documents`, page PNGs with an optional thumbnail DPI, `GET/POST /api/settings` (local/hosted answer settings, vision interpreter/device/model, hosted API key redacted with set/env flags, validation, empty clears, vision changes reset the visual service and probe cache), `GET /api/setup` (local route, or hosted answer + local embedding checked separately), `GET /api/vision` (interpreter, hardware compatibility note and index status, `?refresh=1`), `POST /api/test`, `POST /api/logs/open`, static `web/dist`; one cached index and shared `VisualService`, a 20-session cap, a per-session ask lock, Host check, injected token and body caps |
| `src/desktop.py` | 134 | pywebview window around the loopback server: health probe so a second launch reuses a running API, `--dev` against Vite, fixed port for the session origin, persistent WebView2 profile (`private_mode=False`, `storage_path` under the app-data folder) so History survives restart, startup logging |
| `web/` | 4,822 | React + Vite: full-bleed three-column shell, nav with upload plus, greeting and three sheet questions, a History page that reopens or deletes saved conversations, Documents split into Your PDFs and Demo library with a remove button, two explicit Text embedding and Image embedding phase rows (state, count and percentage) and a Cancel button while indexing, streamed conversation with clickable `[n]` and a Stop button (or Escape) that cancels the generation and keeps the partial text marked not saved, source rows with thumbnails, cited-page pane with an enlarged scrolling viewer, scope select, Settings page (answer route local or hosted, hosted provider/base URL/model/write-only API key, provider/model route, answer and embedding models, `top_k`, hybrid, base URL, timeout, Test, Open log folder; Page-image retrieval section with interpreter, device, image model, status, hardware compatibility note, install commands, refresh and rebuild hints), provider-aware first-run banner; black and white terminal themes |
| `src/suggestions.py` | 44 | one real question per tag for the first screen, with the document the sheet expects |
| `tests/` | 24 test files | 396 unittest checks for corpus bounds, loader, chunker, paths (frozen seed merge under a lock and a legacy bundled cache detected only when present), settings (including vision and hosted answer fields), vector cache, prefixes, search, page expansion, hybrid ranking, answer (local and hosted answer targets), chat, library (including staged visual indexing, rollback, degraded text-only upload and registry-write recovery), evaluation, page rendering, page-image retrieval (MaxSim, resumable builds, model/PDF guards, ranking, CLI, worker-backed embedder subprocess protocol over `.npz`), prompt titles, multi-provider transport and setup detection (including timeouts, reasoning flags and hosted Bearer auth), page-fusion retrieval and `VisualService` (including model-mismatch degradation), desktop persistent WebView2 storage, version/packaging honesty (one `VERSION`, non-bundled PDFs/index files and model caches left out, base-only payload with the worker script as data, missing base inputs refused), and the loopback API, including upload progress, cancel cleanup, a second upload refused while one runs, removal, a closed reader, the first-run setup probe, hosted answer route and local-vs-hosted settings, vision settings redaction/validation and `/api/vision`, degraded text-only upload, provider answer targets, interpreter discovery/probe cache/hardware compatibility, the standalone vision worker protocol, suggestion filtering and log setup |
| `data/sources.json` | — | the manifest: 4 documents, licences, page ranges, with a `bundle` flag for installer inclusion |
| `LICENSE`, `THIRD_PARTY.md` | — | MIT for the project code; per-document terms and sources |
| `scripts/make_source_zip.py` | 94 | clean submission zip from `git ls-files`; rejects build, cache, venv, local PDF and `.env` paths |
| `web/scripts/upload-check.mjs` | 105 | Edge check for upload progress, Cancel cleanup and a successful add/remove |
| `docs/pdf-list.md` | — | bibliography: title, source, licence, page count |
| `data/questions.jsonl` | 18 | tagged question sheet: question, expected page(s), tag, and the evidence note |
| `docs/eval/phase1-text.md` | — | the recorded Phase 1 run: per-tag scores plus per-question rank and cited pages |
| `scripts/detect_vision_torch.py` | 98 | hardware probe used by the setup script: picks `xpu` (Intel Arc + driver >= `32.0.101.9033`), `cuda` (`nvidia-smi` present) or `cpu`, honoring `PIXELOPDF_VISION_TORCH` |
| `scripts/setup-vision.bat` | 106 | one-time setup for the page-image retriever in a source checkout: upgrades pip, installs the matching PyTorch/torchvision wheels (XPU, CUDA or CPU), `sentence-transformers[image]`, `peft` and `accelerate`, and prefetches the ColSmol-256M and 500M weights |
| `scripts/smoke_vision.py` | 154 | independent check that a query and one real corpus page encode (auto XPU/CUDA/CPU, `--device`/`--dtype` overrides), before retrieval depends on it |
| `src/visual.py` | 1088 | page-image retrieval: `ColSmolEmbedder` is now a worker-process owner (never imports torch in the base interpreter) that launches `src/vision_worker.py` under the configured/auto-detected interpreter, exchanges JSON lines and loads vectors from temporary `.npz` files; `VisualIndex` keeps MaxSim scoring, resumable per-document `index/visual/<doc>/pNNNN.npy`, batched page encoding, search and CLI; legacy bundled HF cache is forwarded offline when present |
| `src/vision_env.py` | 696 | user-managed vision interpreter discovery (configured path only when set, otherwise `.venv`/PATH/common installs; never a frozen interpreter), probe with success-only memory + `vision_probe.json` cache, first-usable selection, hardware detection (Intel Arc/NVIDIA/CPU), compatibility note and wheel install commands, unavailable message, and `index_status` for the staged/visual index |
| `src/vision_worker.py` | 483 | standalone stdlib+lazy-vision JSON-lines worker run under the user's interpreter: `probe`, `load` (cached `MultiVectorEncoder`, optional legacy offline HF cache), `encode` query/document into a temporary `.npz`, `shutdown`; runtime auto XPU→CUDA→CPU, structured `unavailable`/`error` codes, stdout protected from library prints, `--probe` one-shot CLI, script folder removed from `sys.path` |
| `scripts/build_visual_index.py` | 279 | offline, resumable index builder: renders pages, encodes up to `--batch-size` together (default 2) on the selected runtime (`--device`, `--dtype`), asks `Should I start pages X? [y/N]` before each batch in a terminal (`--no-confirm` skips), writes one `.npy` per page with progress and ETA; `--limit`, `--doc`, `--pdf`, `--force` |
| `scripts/eval_visual.py` | 181 | Phase 2 retrieval score on the tagged sheet: Hit@1, Hit@5, MRR, per-question ranks, query time, runtime reporting; skips questions whose expected document has no built index and counts them; writes `docs/eval/visual-eval.json` |
| `tests/test_visual.py` | 663 | MaxSim maths, resumable/forced builds, batched builds, per-batch confirm stop and batch-size guards, changed-PDF and wrong-model guards, ranking order, page-text joining and CLI over fake embedders; worker-backed `ColSmolEmbedder` subprocess JSON-lines protocol and `.npz` round trip, short-reply refusal, crash reporting, missing-interpreter setup hint, legacy cache forwarding |
| `tests/test_retrieval.py` | 362 | page fusion (text top-5 + visual top-10 RRF, visual weight 1.0), visual/text fallbacks, model mismatch degrades to text, corrupt visual index surfaced, staged `VisualService` build, live-model consistency, cache invalidation/reset, missing-interpreter install hint, and `last_visual` unavailable summary |
| `tests/test_desktop.py` | 46 | persistent WebView2 storage path and `private_mode=False` |
| `tests/test_vision_env.py` | 301 | failed probes never cached/persisted, success cache and `vision_probe.json`, refresh replacing stale cache, missing interpreter, configured-only candidate and first-usable selection, hardware plans, wheel commands, compatibility notes, unavailable message, index status absent/matching/mismatched |
| `tests/test_vision_worker.py` | 291 | auto XPU→CUDA→CPU runtime/dtype, explicit override refusals, probe missing/ready packages, load cache and legacy offline cache, load error codes, encode `.npz` for query/document and count/kind validation, `--probe` JSON, script-dir removal from `sys.path` |
| `tests/test_providers.py` | 81 | local vs hosted `answer_target`, hosted-only fields and key isolation, lookup fallbacks, reasoning-effort support, unchanged local choices |
| `tests/test_vision_setup.py` | 59 | setup-time hardware detection and wheel selection for Intel XPU, NVIDIA CUDA, CPU fallback and env override, without real GPU hardware |
| `docs/eval/visual-eval.md` | - | earlier 8-document run (included the four OSTEP chapters, removed in v1.0.2): full Phase 2 result (ColSmol-500M, XPU, all 8 documents, 1,712 pages, 24/24 questions scored, 0 skipped): Hit@1 13/24 (54%), Hit@5 23/24 (96%), MRR 0.73, all 3 figure questions in top 5, mean warm query 0.73 s; earlier 256M OSTEP-subset partial run kept as history |
| `docs/eval/visual-eval.json` | - | Raw per-question ranks and top-k pages from the full 500M run; mean warm query 0.73 s |
| `docs/eval/qwen-9b-perf.md` | — | qwen3.5-9b short performance check (3 questions): preloaded/warm state (load time not recorded), retrieval, first piece, total, citations, and why it is not a hand-score benchmark |
| `docs/eval/qwen-9b-perf.json` | — | Raw timings and answers from that 3-question check |
| `scripts/run_hand_score.py` | 165 | runs every answerable question in the sheet through `evaluate(..., answers=True)` and writes raw answers, sources and latency for hand scoring; it never labels an answer |
| `docs/eval/hand-score-31-dec.md` | — | hand-scored answer-quality results (31 Dec): per-question scores and reasons, counts by tag, full answers |
| `docs/eval/hand-score-31-dec.json` | — | raw answers from that run: evidence note, retrieved and cited pages, latency, full answer |

Current numbers: **4 documents, 2,177 pages on disk, 1,653 selected pages (1,652 with text),
5,789 chunks**, 5.5 MB of chunk JSON, and **5,789 vectors of 768 dimensions, 18.3 MB of `.npz`**
(4 vector files). The earlier 8-document corpus (including the four OSTEP chapters) had 2,236
pages on disk, 1,712 selected, 5,988 chunks and 18.9 MB of vectors.

## 3. Twenty decisions, and the reason for each

This is the part worth explaining, because each one is a trade-off rather than a feature.

**a. A chunk never crosses a page boundary.**
Citations are the product. If a chunk straddles pages 41 and 42, the answer can only say
"pages 41-42", which is weaker and occasionally wrong. Cost: some pages end with a short
chunk; the chunker folds anything under 120 characters back into its neighbour.

**b. Running headers and footers are removed, but only at the page edges.**
"The Abstraction: The Process 3" appeared on every page of an earlier OSTEP chapter (removed in
v1.0.2); "RP2040 Datasheet" appears 615 times. Left in, they dominate the embedding for every chunk and make
unrelated pages look similar. Detection: mask digits, look at the first/last two lines,
drop any line that repeats across many pages. Restricting to edges is what stops a repeated
figure caption in the middle of a page from being deleted.

**c. Table and code pages are kept whole, up to four times the normal chunk size.**
A register table split between row "31:10" and row "9:8" is meaningless to both the
embedder and the language model. Measured effect: datasheet page 201 holds three register
tables and becomes one 2,828-character chunk with every row intact.

**d. The index is named by a hash of the PDF's bytes.**
`index/chunks/<sha256[:12]>.jsonl`. Same bytes give the same index whatever the file is
called, two chats can share one index, and an edited PDF automatically gets a new one.
The model name is stored with the vectors later, because vectors from different models
cannot be compared.

**e. Page ranges live in the manifest, not in edited PDFs.**
The RP2040 datasheet is CC BY-ND: the file must stay unmodified, so "only a few chapters"
cannot mean cutting it up. `data/sources.json` records `"pages": "9-60,195-215,583-600"`,
so the index uses 91 of 615 pages while the file on disk is untouched. The same field
trims the 500-page textbooks later without touching code.

**f. Settings go to the per-user app-data folder; the index stays in the project.**
An installed app sits under `Program Files`, which a normal account cannot write to, so a
settings file saved next to the `.exe` silently never persists. `src/paths.py` resolves
`%LOCALAPPDATA%\pixelopdf\` (or the macOS/Linux equivalent), and `src/settings.py` is the
only module that touches the file: defaults, environment overrides (including an optional
git-ignored `.env`), atomic saves, and a corrupt file renamed to `.bad` instead of crashing.
The index is the opposite case — it has
to travel to the demo laptop — so it stays inside the project folder.

**g. Vector files carry their own provenance.**
`index/vectors/<sha>.npz` stores the chunk ids, model name, chunk-file hash and build time
next to the matrix. That turns "cached" into a decision rather than a guess: same chunk
bytes and same model means load; either changes means rebuild. Writes go through a
temporary file, so a crash mid-build cannot leave a half-written matrix that later looks
valid.

**h. Search is a matrix multiply, not a vector database.**
5,789 vectors of 768 float32 values is 18.3 MB: one array. A top-5 query is one
`matrix @ query` plus an `argpartition`, a few milliseconds. Chroma or FAISS would add an
install, a service and a failure mode without making this faster; they become reasonable if
the corpus grows by an order of magnitude. Loading the vectors takes under a second, so the
app does not pay an embedding cost at startup.

**i. The model sees numbered retrieved pages, never the corpus.**
Each answer gets at most five pages, each labelled with its document and page. Citations
are markers (`[1]`), and the source list shown to the user is built from the retrieved
records, not parsed from the model's prose, so a displayed page is always a real page. The
prompt also forbids outside knowledge and requires an exact refusal sentence; the code
normalises any reply containing that sentence to one string, because "the model will follow
the prompt" is not a guarantee an evaluation can score.

**j. Embeddings are built locally and only once.**
5,789 chunks is roughly 5.5 MB of text, about 1.2 million tokens per full rebuild. Sending
that to a hosted embedding API would be a recurring bill and would move the corpus off the
machine; local LM Studio does it in about 100 seconds, and the cache means it happens only
when the chunker or the model changes. Text embeddings and page-image embeddings always stay
on this machine. The answer model is local by default; Settings can switch only the answer
call to a hosted OpenAI-compatible route (Ollama Cloud or a custom endpoint) with its own base
URL, model id and API key. Per question, only the question and retrieved pages (under 20,000
characters) leave the program then, and page-image encoding never leaves it.

**k. Rank with chunks, answer from the page.**
An 800-character chunk matches the size of a question, so it ranks well, but an answer
often spans several chunks of one page: a list, a table, a numbered procedure. Two real
questions refused because the chunk that ranked was on the right page and the chunk that
held the answer did not make the top five. The fix is small-to-big retrieval: search ranks
chunks, then every chunk of each winning page goes into the prompt, with the marker still
pointing at that page. A page is capped at 4,000 characters (6,000 with `--detailed`), so
five pages fit an 8k context. Duplicate hits on one page cost one source, not five. This
also keeps citations correct: a marker means a whole page, not a fragment of one.

**l. Text is embedded with the model's task prefixes, and the cache records which prefix.**
`nomic-embed-text` is trained with `search_document: ` in front of stored text and
`search_query: ` in front of a question. The server sends text unchanged, so the first build
embedded both sides without the prefixes they expect. `query_prefix()` and
`document_prefix()` apply them only for that model family, so changing `embed_model` does
not inherit a prefix the new model never saw. Because the prefix changes the vectors but not
the chunk bytes, the `.npz` now stores `doc_prefix`, a cache hit requires it to match, and
`load_index()` refuses an index whose prefix belongs to a different model. Without that, the
old vectors would have been reported as cached and then searched with prefixed questions —
a silent mismatch that looks like "the fixes changed nothing".

**m. Extraction noise is normalised before chunking: ligatures and hyphenated line breaks.**
PDFs store `ﬁ`, `ﬂ`, `ﬀ` as single characters; 3,278 of 5,997 chunks contained at least one,
and a typed `fi` embeds differently. Only the ligature block is folded — NFKC would also
rewrite `mm²` and similar technical notation. Separately, the old hyphen join required the
next line to start immediately, so an indented `mem-\n     ory` stayed split in 255 chunks;
allowing leading spaces and tabs fixed it while leaving `well-known` and list items such as
`- two` alone. Measured after the rebuild: ligature chunks 0, indented hyphen breaks 0.
Both fixes are text-normalisation, not retrieval tricks: they make the stored text look like
the text a person types.

**n. A document scope is a row selection, not a second index.**
`--doc <id>` searches only that PDF's rows of the matrix. The document id is already in every
chunk record, so scoping needs no extra file, no metadata store and no re-embedding; it is
`self.vectors[rows] @ query` over the rows whose `doc_id` matches. An unknown id is an error
that lists the ids that do exist, instead of an empty result that looks like "not in the
documents". This is what makes "chat with this one PDF" a flag rather than a product fork.

**o. A conversation is history in the prompt plus a deterministic follow-up rule.**
Retrieval stays stateless: every turn searches for its own question. Two things make a
conversation work without paying for a query-rewrite model call. First, when a question
opens like a continuation ("and", "what about", "why"), the previous question is prepended
for retrieval only. Second, the last three turns are added to the prompt as context, with
their citation markers stripped: source numbers restart every turn, so an old `[1]` would
point at a different page. The heuristic is deliberately small and testable; a model-written
rewrite is the upgrade if the tagged set shows it is needed.

**p. User PDFs live in a registry, not in the curated corpus manifest.**
`data/sources.json` describes the four documents the report is about, so adding a user's
file there would make the report's data change every time someone imports a PDF.
`src/library.py` writes `index/library.json` instead, with the source path, hash, page range
and chunk count. Chunks and vectors still use the same hash-named cache, so an imported PDF
is cached, scoped and searched exactly like a corpus document. The registry also makes
`remove` safe: it refuses ids it did not add, so deleting an import cannot silently delete a
corpus document.

**q. The answer streams; the returned object is still the whole answer.**
A blinking cursor for twelve seconds looks like a hang. LM Studio streams Server-Sent Events,
so the client reads `data:` lines and `ask()` forwards each piece to an optional callback; the
CLI prints pieces and the session still stores the complete text for history and for `/sources`.
Non-streaming stays the default when no callback is passed, which keeps the tests and the
library callers unchanged. Measured on LM Studio: first piece at 12.4 s (prompt processing,
which streaming cannot shorten), the rest of a 662-character answer by 18.5 s. The earlier
Ollama build was faster (2.2 s first piece, 6.0 s total); the move traded speed for a local
server that stays up.

**r. Ranking has a lexical half, and a repeated word gates the result set.**
Cosine finds meaning and ignores words: on the failing process-state question it returned a
circuit page (p349) that contains "process" zero times, while the right figure page (p6) sat
at rank 30. Pages are now ranked by both cosine (best chunk) and BM25 over the page's tokens,
fused by reciprocal rank (`1/(60+rank_cos) + 1.5/(60+rank_bm25)`). RRF rather than a
weighted score sum, because cosine spans 0.03 on a query and BM25 tens; 1.5 was chosen from a
measured table, not taste. On top of that, if the question repeats a content word, a page
without it is not a candidate — an implicit AND that removes the circuit page instead of
merely sinking it. The gate only fires on a repeat, never on an instruction word, and is
ignored if it would leave nothing. Measured: original question p6 30 → 3, p349 gone; normal
questions unchanged. `--no-hybrid` reproduces the old cosine ranking for comparison. A
coverage ratio was implemented, measured worse (it cost p6 five places), and removed; both
rejections are recorded in `docs/hybrid-ranking.md`.

**s. Page images are rendered, not collected from embedded images.**
`Page.image_count` counts raster images only. On the earlier OSTEP chapter (removed in v1.0.2),
the process state-transition figure on `ostep-cpu-intro` p6 is vector art — 17 drawing paths, 0
embedded images — and two of the three
figure questions were like that. So the page stage renders each page with PyMuPDF at a fixed
DPI rather than harvesting bitmaps: one render per cited page, cached on disk by document hash,
DPI and page number. `image_count` stays in the loader as a weak hint about scans, never as a
figure detector. The renderer landed 19 Dec and the pane that shows these PNGs is built. `src/pageimage.py` renders each page with PyMuPDF at a fixed
DPI: one render per cited page, cached on disk by document hash,
DPI and page number. `image_count` stays in the loader as a weak hint about scans, never as a
figure detector. The second stage, **page-image retrieval** (`src/visual.py`), encodes those
renders with ColSmol-500M by default (256M selectable with `--model`) into
~1,135 patch vectors of 128 dims per page and ranks pages by MaxSim (sum over query patches of
the best page-patch dot product). `ColSmolEmbedder` auto-selects Intel XPU (bf16), then NVIDIA
CUDA (implemented, not measured on NVIDIA hardware here), then CPU (fp32); `--device`/`--dtype`
override it or refuse an unavailable runtime. Measured on the development laptop's Intel Arc 140V:
~0.90 s per 120-DPI page with batch 2 (vs 15.9-17.4 s/page CPU on OSTEP and ~19.7 s/page on
liec), model load ~5-15 s, ~1 GB XPU memory; batch 4/8 were slower and batch 16 ran out of the
8 GB shared GPU memory, so batch 2 remains the default. The index is built offline and
resumable by `scripts/build_visual_index.py` (pages can be encoded in batches of `--batch-size`,
default 2, with a `Should I start pages X? [y/N]` prompt before each batch in a terminal;
`--no-confirm` skips it), ~284 KB per page on disk, and `scripts/eval_visual.py` scores it on the
tagged sheet. On the earlier 8-document corpus, the full 500M run on 18 Dec built 1,712 pages in
26.0 min on XPU (1,481 pages in that run, 231 already present); 24/24 questions scored, Hit@1
13/24 (54%), Hit@5 23/24 (96%), MRR 0.73, all 3 figure questions in the top 5, mean warm query
0.73 s. On the current 4-document corpus the repo visual index covers 1,653 pages (4 documents);
the installed app index also holds user uploads (6 documents, 1,725 pages) and was not re-scored.
The earlier 256M run (59 OSTEP pages, 11 questions, 13 skipped) is kept as history in
`docs/eval/visual-eval.md`.
No OCR is involved: the image retriever ranks
pages, it never turns a picture into quoted text. Earlier notes that ColSmol was cut at the
end of week 4 were wrong and were corrected on 16 Dec.

**t. The desktop window is a view over the session, not a second pipeline.**
The front end is React + Vite in `web/`, but it holds no retrieval logic: `src/server.py` wraps
the same `ChatSession` the terminal uses and streams pieces, the answer and one page event per
cited page as NDJSON. So there is one retrieval path and one answer path to test and score, and
the API tests need no model. The first screen is built from data, not copy: the three suggestion
cards are real questions from `data/questions.jsonl`, one per tag, and the document card counts
what the index actually holds. The renderer and the pane stay Python: a page request renders
through `src.pageimage` and returns PNG bytes. The shell is pywebview/WebView2 rather than
Electron, because the backend is already Python and a Node runtime would duplicate it. It is
onedir, not onefile, because unpacking the corpus and Python runtime on every launch costs
seconds; the bundled index is copied once to the per-user data folder, since `Program Files` is
read-only. The UI is checked by screenshot through Edge (`web/scripts/shot.mjs`) rather than Qt's
offscreen mode, so the visual check exercises the real browser engine.

## 4. What was carried over from Readora

Readora is a previous Java/PDFBox desktop app by the same author. It is a different product,
but four of its engineering decisions apply here; two are deliberately deferred.

| Lesson | In Readora | Here | Status |
| --- | --- | --- | --- |
| Per-user app data | `AppPaths` writes to `%APPDATA%` because `Program Files` is not writable | `src/paths.py` | adopted 8 Dec |
| One settings owner | `AppSettings` is the only class touching `settings.properties` | `src/settings.py`, with atomic save and corrupt-file recovery | adopted 8 Dec |
| Automated tests | 12 test files, about 159 checks | `tests/`, 17 test files, 256 checks; standard library only, the API tests bind an ephemeral loopback port | adopted 8 Dec |
| Verification table | `RELEASING.md` lists what was built, installed and launched per format | README "What is verified (and what is not)" | adopted 8 Dec |
| Render service | lazy page rendering, newest request first, bounded cache, failed pages remembered | `src/pageimage.py`: render a cited page to PNG, cached by document hash, DPI and page number | built 19 Dec; panel in week 4 |
| README as public face | badges, screenshots, shortcut table | deferred until the UI exists | March |

Not copied: the Swing threading model, the editor/redaction features, and the 79-file
granularity. Readora is an application; this project is a pipeline with a thin UI, and
copying its structure would add folders without adding function.

## 5. Things testing caught (use these in the report)

> **Historical runs:** the findings and evaluation runs in this section were recorded on the
> earlier 8-document corpus and its 29-question sheet (24 answerable, 5 refusal), including the
> four OSTEP chapters removed in v1.0.2. The current corpus has four documents and
> `data/questions.jsonl` has 18 questions (13 answerable, 5 refusal); the numbers below are kept
> as recorded and were not re-run on the reduced corpus.

1. **A table was silently split across three chunks.** First version used a 1.5× hard cap;
   page 201 was 2,828 characters, so even the table branch split it. Raised the table cap to
   4× and verified the page now yields exactly one chunk.
2. **The CLI crashed on table pages.** Piping output on Windows defaults to cp1252, and
   `│` is not in cp1252, so printing a table raised `UnicodeEncodeError`. Fixed by
   reconfiguring stdout to UTF-8 with `errors="replace"`.
3. **A scanned chapter returned text without failing.** Three of four pages had no text
   layer. The loader now reports `has_text_layer` and lists empty pages, instead of
   pretending the page was empty content.
4. **Footers are per chapter, not per book.** The datasheet footer says "System Description",
   "PIO" or "Peripherals" depending on the section, so "repeats on more than half the pages"
   missed them. Replaced with edge-line detection at a 5% threshold, which catches all four.
5. **Figure caption labels nearly got deleted** by the furniture filter, because
   "Figure 12." is a short repeated edge line. Added an exception for `Figure N.` / `Table N.`.
6. **The local GPU runner dropped one batch mid-build.** On the earlier Ollama build, its
   Vulkan backend logged `device lost` and closed the connection; the request returned HTTP
   400 after 15 s, and that document wrote nothing (writes are atomic). The rerun used the
   five finished files and built the remaining three. The client retries a transport failure
   three times, then splits a batch the server rejects. Ollama's GPU reliability was the
   reason for the LM Studio switch; the LM Studio build completed all eight files in one pass
   at batch 128.
7. **The batch-split test asserted the wrong contract.** It expected every request after the
   rejected full batch to contain one text, but the implementation halves recursively
   (4 → 2 + 2, then 1 + 1 each). The code was doing the cheaper thing; the assertion was
   wrong. It now pins the real contract: try the full batch, then never send more than half
   the rejected size.
8. **Setting the answer model broke a settings test.** The test pinned `answer_model` to the
   empty placeholder from 7 Dec, so choosing a real answer model failed the suite until the
   expected default was updated. That is the test doing its job: it records a decision, and changing
   the decision has to be deliberate.
9. **Chunk-level retrieval lost a list that sat on one page.** "Explain the OSI model with
   all of the steps listed" refused twice. Page 33 of the networking textbook names all
   seven layers, and page 33 was retrieved, but the chunk that entered the top five was
   about the Internet architecture; the chunk holding the list ranked 441 of 5,988. Tracing
   each stage — is it in the corpus, was the page retrieved, what exactly was in the prompt
   — put the fault in the context builder, not the model or the question. Answering from the
   whole page fixed it, and the same change fixed "list all the steps a process goes
   through". This is the strongest evaluation finding so far because it was found by asking
   naturally, reproduced, traced, fixed, and re-asked.
10. **Clean text did not fix a badly worded question, and that is the finding.** After the
    prefix, ligature and hyphen fixes (76 tests at that point), the exact failing question — "expain me the
    complete process state and demonstrate it using a accii diagram" — still retrieves TCP
    connection states first. OSTEP pp. 5 and 6 sit at ranks 29 and 41 of 5,988, outside the
    page-expansion window. Removing the typos and the "ascii diagram" instruction
    ("explain the complete process state") puts p5 at rank 1 and p6 at rank 5, and the answer
    is correct. So the remaining defect is query wording, not chunk text: "state" plus
    "diagram" is a strong signal for the networking and digital-logic documents. This is
    recorded as a known failure and belongs to the tagged evaluation and query handling
    (for example, routing diagram requests to the image path), not to another embedding
    tweak. The five draft questions all still put the expected page at rank 1 after the
    rebuild, so the fixes did not regress the normal case.
11. **One word reorders the whole index, and the citation list is what proves it.** Re-asking
    on 11 Dec with a longer phrasing ("list all the steps the process goes through in it
    execution … draw an ascii diagram") retrieved OSTEP p10, p5, p9 in the top five and gave
    a usable answer with a state diagram, but source [4] was `liec-digital` p349, a
    sequential-circuit page. p349 contains "process" zero times, "state" 20 times and
    "diagram" 5 times; without the word "diagram" it ranks 18, with it, **1**. p6 — the page
    that holds Figure 4.2 and the definition of the blocked state — sits at rank 30, so the
    model wrote that the document "does not provide a detailed definition", which is false.
    The answer still looked right, and only the page list exposed the wrong source. That is
    the case for a lexical component in ranking and for the page-image retriever:
    the figure that answers the question is one the text stage never showed the model.
12. **A lexical second opinion fixed the figure page, and a smaller version of the miss is
    still on record.** Page-level BM25 fused with cosine by rank, plus the repeated-term
    gate, moves p6 from 30 to 3 on the exact question and removes p349 from the result
    entirely; the answer now cites p6 for the blocked definition and the transition diagram.
    Two candidate designs were measured and rejected: BM25 × query coverage (coverage
    rewarded generic words and cost p6 five places) and chunk-level fusion (it inflated
    pages with several near-top chunks). The remaining miss is honest: the cleaned question
    *without* the word "diagram" leaves p6 at rank 9, outside `k=5`, because several
    legitimate process-API pages outscore it lexically. A ±1 page-neighbour window was
    considered and rejected: citations must name exactly the page retrieval ranked, so the
    miss stays visible instead of being padded away. Measured cost:
    28–264 ms per query including a one-off 0.3 s tokenised index build.
13. **The question sheet caught its own ground truth.** The first pass expected the OSI
    question only on p32, because that page is Figure 1.13 and a phrase search found no
    "presentation layer" text. The model then cited p33 and named the layers from prose;
    re-reading p33 showed application, presentation, session, transport, network and data
    link are all there, with only the physical layer implied. The expected pages were
    corrected to p32 and p33. Writing the evidence note for every expected page is what
    made the mistake visible instead of silently scoring the model as wrong.

14. **The same phrase in two documents passes the citation check and still gets the answer
    wrong.** q16 asks what a race condition is. Retrieval put the OSTEP threads pages in the
    top five and the answer cited `ostep-threads-intro` p13, so the scorer counted it. It also
    cited `liec-digital` p313 and p316: the relay chapter uses "race condition" for a circuit
    settling unpredictably at power-up, and the answer blended the hardware sense into the
    software definition. Citation accuracy is necessary, not sufficient; answers are still
    read by hand. The scope switch is the current workaround and it works: the same question
    with `--doc ostep-threads-intro` returns p13, p14 and p10 and no `liec-digital` page at
    all. The default path is unscoped, which is what the baseline measures, and the model gets
    no hint about which document a question belongs to. Candidate fixes are a per-document
    tie-break when the top pages disagree, or naming the source document in the prompt so the
    model can prefer the domain; neither is built.
15. **Doubling the sheet moved Hit@1 by nothing.** The 15-question baseline and the
    29-question run both land on 46% at rank 1; MRR slipped from 0.71 to 0.69 and Hit@5 stayed
    at 100%. The additions are not padding — four come from `liec-digital`, which had no
    questions before, and the worst new case (latch vs flip-flop, rank 4) is a genuine
    multi-page comparison. The stable number is the useful part: the first tranche was not an
    easy sample, and the second did not flatter it.

### Phase 1 baseline, 15 Dec

The first pass on 12 Dec used 15 questions: 13 answerable and 2 absent-topic, scoring 13/13
in the top 5, 6/13 at rank 1 and MRR 0.71. On 15 Dec the sheet was expanded to 29 and the
baseline re-recorded; the table below is the larger run.

At the time, twenty-nine questions (24 answerable, 5 absent-topic) were in `data/questions.jsonl`;
each
expected page carries a note saying what on the page answers it, written before the run.
`python -m src.evaluate` measures retrieval, and `--answers` also calls the model to score
whether a cited page was expected and whether absent-topic questions were refused.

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
page was somewhere in the prompt, but another page was ranked first in 13 of 24 cases. The
figure tag is the clearest pattern — 0/3 at rank 1, rank 2 every time: "states" pulls TCP
connection states, and the OSI question's canonical picture is p32 while the layer names run
through p33. Both answers still cited an expected page, so the model saw the material even when
the ranking was not ideal. For q08 the answer reconstructs six layer names from text and says
the physical layer is not named; the complete stack is only in the figure, which is the
page-image case. Retrieval takes 40–540 ms; a streamed answer takes about 13 s on CPU. This is
the before column for the 19 Dec milestone. A second tagger is still open, so it is a baseline,
not a final score.

After the LM Studio re-embed, the retrieval-only re-run on the same 29 questions gave **24/24
inside the top 5, 12/24 at rank 1 (Hit@1 50%) and MRR 0.69** (`docs/eval/phase1-text.md`); the 31
Dec 24-answer run below also put an expected page first in 12 of 24.

### Hand-scored answers, 31 Dec 2026

The Phase 1 table scores citations, not prose. At the time, the fixed 24-answer set — every
answerable question then in `data/questions.jsonl` (q01–q13, q16–q26), with the five refusal
questions excluded — was run through
the current LM Studio build (`qwen3.5-4b`, top 5 pages, hybrid, the default `ask()` call) and each
answer was read against its evidence note in `docs/eval/ground-truth.md`:

- **20 correct, 4 partly, 0 wrong** out of 24. All 24 cited at least one expected page, so the
  citation column above stays 24/24; the prose is fully correct in 20 of 24. The retrieved lists
  put an expected page first in 12 of 24.
- Partly: **q05** gives the loading step but omits the stack, heap and I/O setup and the jump to
  main() from p5; **q09** replaces Running→Blocked with an impossible Ready→Blocked transition and
  drags in TCP state names because those pages ranked higher; **q16** again leads with the
  relay-circuit sense of race condition from `liec-digital` and gives the correct OS sense only
  second; **q19** gets the latch states right but never mentions the cross-coupled NOR feedback
  that is the "how".
- The 24 answers took 550.7 s in total, mean 22.9 s per answer (13.5–39.8 s) on this machine.
- The scoring is not blind or independent: the same person wrote the questions, built the system
  and assigned the scores; it is one model and one run. q16 is the score another grader could
  reasonably call wrong.

The script is `python scripts/run_hand_score.py --out docs/eval/hand-score-31-dec.json`; at the
time it ran `evaluate(..., answers=True)` for the 24 answerable questions and saved question,
evidence note, retrieved and cited pages, latency and full answer. After v1.0.2 removed the 11
OSTEP questions, it runs the 13 answerable questions that remain. Scores and the complete answers
from that earlier run are in `docs/eval/hand-score-31-dec.md`.

## 6. Corpus and licensing

| Document | Pages | Indexed | Licence | Shipped in the installer |
| --- | --- | --- | --- | --- |
| Lessons In Electric Circuits I, IV | 1,073 | 1,073 | CC BY | yes, unmodified |
| Computer Networks: A Systems Approach v6.1 | 489 | 489 | CC BY 4.0 | yes, unmodified |
| RP2040 Datasheet | 615 | 91 | CC BY-ND 4.0 | yes, unmodified |

The two CC BY works allow modification; the datasheet does not, hence the page-range approach.
All four corpus documents are shipped unmodified in the installer. The four OSTEP chapters used
during development were removed from the corpus in v1.0.2 together with their 11 questions,
`scripts/fetch_ostep.py` and all OSTEP-derived index files, so the current question sheet has 18
questions (13 answerable, 5 refusal) — historical measurements on the earlier 29-question sheet
are kept in `docs/eval/` and marked as such. `data/sources.json` still
supports a `"bundle": false` flag for any future document that cannot be redistributed;
`src/packaging.py` excludes such an entry's PDF, derived chunks/text vectors and page-image
vectors from the PyInstaller payload, and the suggestion cards only include questions for
documents actually in the index. `LICENSE` is MIT for the project code and `THIRD_PARTY.md`
records each document's terms and source. PDFs are git-ignored; the manifest and bibliography
are committed, so the repo still records exactly what the index was built from.

## 7. Against the plan

| Date | Task | Status |
| --- | --- | --- |
| 7 Dec | repo, venv, README, loader, chunker, corpus, first push | done |
| 8 Dec | settings and paths; embeddings cached to disk; search returning page numbers; answers with citations, refusal and `--detailed`; tag v0.1 | done, five draft questions at rank 1 |
| 9 Dec | retrieval fixes: task prefixes, ligature folding, hyphen join; index rebuilt | done, five draft questions unchanged |
| 10 Dec | chat with follow-up retrieval, per-PDF scope, user PDF import, streamed answers, profile shortcuts | done |
| 11 Dec | diagram miss reproduced and measured: p349 vs p6, a wording change reorders the index | done, diagnosis recorded |
| 12 Dec | 15-question sheet with evidence notes, Phase 1 scorer, baseline 13/13 top 5, 6/13 at rank 1 | done, 2 refusals |
| 14 Dec | buffer: four Week-1 defects re-tested; hybrid ranking built, p6 30 → 3 | done, worst Phase 1 miss fixed |
| 15 Dec | sheet expanded to 29 questions; baseline re-recorded, 24/24 top 5, 11/24 at rank 1 | done, ahead of the 19 Dec milestone |
| 17 Dec | ground-truth sheet: 40 page rows with image count and text length per page | done |
| 18 Dec | vector-figure finding; render decision recorded | done |
| 19 Dec | page renderer built and measured; Phase 1 scores frozen for the report | done |
| 26 Dec | desktop window started with its first visual pass: nav, greeting and three sheet questions, streamed chat, source rows with pills and thumbnails, cited page beside the answer | done, 21.2 s and five sources on a live question |
| 27 Dec | shell moved from PySide6 to React + Vite served by a loopback API and shown in pywebview; clickable `[n]`, thumbnails at 40 DPI, PyInstaller onedir build and Inno Setup installer | done, 4.0 s cached repeat; packaged exe served and seeded its index; installer compiled |
| 28 Dec | second visual pass against the Stratify reference (full-bleed layout, Inter, bento cards, detached composer); fixed the cited-page viewer passing `doc_id` where the pane read `doc`; added `POST /api/upload` and the plus/Documents flow that keeps the demo library beside user PDFs | done, upload embedded and asked in the window; `pane-check.mjs` drives row, `[n]` and enlarged view with no console errors; 171 tests; rebuilt installer's exe uploaded, listed and rendered a PDF in a clean home |
| 29 Dec | reskinned as **pixeloPDF**: terminal-style black/white themes (JetBrains Mono + Space Mono, titled panes, `$` prompt), recent questions, and a remove button for uploads. Hardened the loopback API (one cached index, session cap and ask lock, Host check, injected token, body caps, body drain) and made answers citation-aware: out-of-range `[n]` dropped, cited pages sorted first, `retrieved` pills, and a refusal only when the reply is/starts with the refusal sentence | done, 189 tests; `pane-check.mjs` order-independent and green; upload → list → remove exercised through the served page; installer not rebuilt after the rename |
| 30 Dec | **Settings:** replaced the placeholder with a real page — answer model, `top_k`, hybrid ranking, base URL, timeout, read-only embedding model, an Ollama Test button that lists installed and missing models with `ollama pull` commands, and an Open log folder action. `POST /api/settings` validates keys, types and ranges, refuses the embedding model, saves atomically and applies to the next question; `top_k` is now actually read by `ask()`. **Logging:** `src/logs.py` writes one rotating file and records uncaught main-thread and worker-thread exceptions. **Viewer:** the enlarged page keeps its natural size and scrolls instead of shrinking to fit. **First run:** `GET /api/setup` asks Ollama on launch; when the daemon is down or a model is missing, a banner says so, prints the exact `ollama pull` line and offers Check again, instead of letting the first question fail with an error string. **CI:** Windows workflow runs the unittest suite and the web build. **Mark and palette:** a revised icon (lime tile, dark page, pixel `P`, magnifier) and a deeper slate ground with a token-driven lime glow that the white theme switches off; screenshots regenerated | done, 199 tests; live settings read/save and six refusals checked through the API; Ollama test found both models; `pane-check.mjs` measures the lightbox scroll (1138 > 820) and passes over the new palette; Settings, Documents, empty, answer, zoom and first-run screenshots captured with no console errors; the banner was verified by pointing the base URL at a closed port, then the default was restored |
| 31 Dec | **History:** answers are saved in this browser's `localStorage` as a conversation (question, answer, model, source metadata and thumbnail URLs, no image bytes); the session id is the entry id, so a follow-up replaces its row. The page lists the last 20 with turn and source counts, reopens one with its scope and first cited page, deletes one, or clears the list after a confirm. **Follow-ups:** the rewrite now also requires a question of eight words or fewer, so a long new question that opens with "that" or "so" is no longer prepended with the previous one. **Scope:** the earlier note that ColSmol was cut at the end of week 4 was wrong and was corrected on 16 Dec; page-image retrieval is the final feature, its code is built and a 256M run indexed the four OSTEP chapters (59 pages) with a partial Phase 2 score on 11 questions (Hit@1 5/11, Hit@5 9/11, MRR 0.58, q09 figure rank 1; 13 skipped; `docs/eval/visual-eval.md`), while the default is now ColSmol-500M and its full-corpus index build remains running <br>**Backend and endgame:** moved both models from Ollama to LM Studio after Ollama's GPU runner kept dropping jobs. `src/ollama.py` became `src/llm.py`, a small OpenAI-compatible client (`GET /v1/models`, `POST /v1/embeddings`, `POST /v1/chat/completions` with SSE); Qwen's thinking is disabled per request because this GGUF ignored every prompt-side switch. Defaults are `lmstudio`, `http://127.0.0.1:1234/v1`, `text-embedding-nomic-embed-text-v1.5` and `qwen3.5-4b`; the corpus was re-embedded in 99.5 s (5,988 vectors, 768-d). The Setup probe and Settings Test now list LM Studio model ids and load hints instead of `ollama pull` commands. **Icon:** the pixel-art tile was redrawn as a basic lime rounded tile with one bold dark `P`, because the detailed mark turned to noise at 16-32 px on the title bar and taskbar; the 1024-px render became the 512-px tile, multi-size `.ico`, favicon and inline `Logo.jsx`, and screenshots were re-taken. **Verified:** a live ask returned three citations in 18.5 s (first piece 12.4 s), the window in 25.5 s; `pane-check.mjs`, the history reload check and `stop-check.mjs` passed; first-run banner checked against a closed port; 256 tests | done, 201 tests; a live answer was saved, survived a reload, reopened with its question and source count, and deleted; no console errors <br>done, 256 tests; prompt sources now use the manifest title instead of the slug, with the id as fallback; Stop (or Escape) aborts the stream, the closed reader ends generation and releases the session lock, the partial answer stays marked not saved and out of History, and a question asked before the lock frees waits and retries; a socket timeout names the seconds and the Request timeout setting; the elapsed-seconds label was mixing `Date.now()` with `performance.now()` and showing a nine-digit number, now fixed; screenshots Settings, answer, empty, first-run, History and stopped regenerated; the LM Studio build is slower than Ollama but stayed up **Packaging and licences:** one `VERSION` file (0.2) now feeds the server health/logs and `installer.iss`; OSTEP terms were checked against the official preface (free PDF, copyrighted, link rather than copy) so the four chapters are marked `bundle: false`, excluded with their chunks and vectors from the PyInstaller payload by `src/packaging.py`, and fetched only by the tested `scripts/fetch_ostep.py`; suggestion cards skip documents absent from the index; `LICENSE` (MIT) and `THIRD_PARTY.md` were added. README paths were made generic, `.env.example` was added, and a fresh Python 3.14 venv installed `requirements.txt`, passed the full unit suite and refreshed `requirements.lock.txt`. `scripts/make_source_zip.py` wrote a clean `dist/pixeloPDF-source.zip` (tracked files only, no build/cache/local PDFs). The current code changes still need an installer rebuild; the author reports the existing installer installs successfully on the college system and installs most Python packages. A clean Windows VM check is still open (item 5.2), and LM Studio with both models remains a target-machine prerequisite. **Upload progress and cancel:** uploads run as a background job (`POST /api/upload` answers 202, `GET /api/upload/status` reports stage/done/total/percent, `POST /api/upload/cancel` stops between embedding batches); the Documents page shows a progress bar, percent and chunks embedded with a Cancel button, and a cancel removes the saved copy, partial chunk file and any late registry entry; one upload at a time. `web/scripts/upload-check.mjs` drove progress and Cancel in Edge on a synthetic 120-page PDF (360 chunks, 36% at 128/360), then added and removed a small PDF. **Hand-scored answers:** the fixed 24-answer set (every answerable question, five refusal questions excluded) ran on LM Studio `qwen3.5-4b` through `scripts/run_hand_score.py` (550.7 s, mean 22.9 s per answer) and was scored by hand against `docs/eval/ground-truth.md`: 20 correct, 4 partly, 0 wrong; all 24 cited an expected page. Partly: q05 (loading only, no stack/heap/I/O), q09 (Ready→Blocked instead of Running→Blocked), q16 (led with the relay-circuit sense, OS sense second), q19 (states right, cross-coupled NOR feedback omitted). Not blind, one model, one run. 256 tests. |

**16 Dec revision: target date and remaining work.** The author's own estimate is 70–80%
complete. The **planned final date is 31 Dec 2026** - self-set, not a deadline the mentor
imposed, and the aim is to finish at or before it. **15 Jan 2027 is the only hard limit**
(final submission for all). Remaining before 31 Dec: the installer rebuild and clean-VM check (item 5.2;
the author reports the installer works on the college system and installs the Python packages, with
LM Studio and both models still a target-machine prerequisite), hardware fallback, storage view,
composer, diagram limits written down, and the doc corrections; feature freeze 31 Dec. The 500M
page-image index (1,712 pages) and full 24-question Phase 2 score are complete.
January (1–15 Jan) is report writing and submission only: draft chapters, assemble screenshots
and appendix, evaluation tables, formatting pass to the MSBTE spec, citation cross-check,
front matter, print and bind, submit by 15 Jan. Demo and presentation preparation (slides,
demo script, fallback video, viva Q&A) follows in Feb–Mar.

Week 1 closed on 12 Dec with a 15-question baseline and the diagram miss diagnosed. Week 2
opened with the buffer day that fixed it and re-tested the four Week-1 defects, then the sheet
expansion and the ground-truth pass. The renderer is the first piece of the page-image stage,
brought forward into December because the vector-figure finding showed the text stage cannot
see those figures at all. Week 3 opened the window on 26 Dec, before the retrieval rerun, so
the before-and-after numbers can be watched in the window as well as the terminal.

## 8. Known limits (say these before an examiner finds them)

- Retrieval was measured on the earlier 29-question sheet with hand-checked pages (24
  answerable, 5 absent-topic) over the earlier 8-document corpus; the full set put 24/24 inside
  top 5. In the frozen Ollama pass another page was ranked first in 13 of 24 cases (Hit@1 46%,
  MRR 0.69); after the LM Studio re-embed the retrieval-only re-run put an expected page first in
  12 of 24 (Hit@1 50%, MRR 0.69), and the 31 Dec 24-answer run's retrieved lists matched that
  count. Those questions were written by the author after reading the corpus, so this is a
  baseline, not a blind benchmark; an independent tagger is still the missing measurement. Five
  refusals is better than two but still small, and q08's OSI answer is reconstructed from p33
  prose because the complete stack exists only in the p32 figure. **After v1.0.2 removed the four
  OSTEP chapters and their 11 questions, the remaining sheet has 18 questions (13 answerable, 5
  refusal) over 4 documents; the metrics above were not re-measured on the reduced corpus.** The
  hand-score baseline on the LM Studio 4B build (31 Dec, `docs/eval/hand-score-31-dec.md`) found
  20/24 answers fully correct, 4 partly and 0 wrong; all 24 cited an expected page. Three of the
  four partly answers (q05, q09, q16) belonged to OSTEP and are no longer in the sheet; q19
  (states right, cross-coupled NOR feedback omitted) remains. Citation accuracy alone does not
  certify an answer. The scoring is single-model, single-run and not blind, and the five refusal
  questions were excluded from it. The page-image retriever (ColSmol-500M by
  default, 256M selectable; MaxSim over rendered pages) is the final feature; its index is
  built offline at ~0.85-0.90 s per 120-DPI page on the Arc XPU (vs 15.9-17.4 s/page CPU on
  OSTEP and ~19.7 s/page on liec) and ~284 KB per page. It ranks pages by picture but does not
  OCR them, so a scanned page still yields no quotable text and a question that describes only a
  figure is retrieved only when its image index is built and the wording resembles the figure's
  content. On the earlier 8-document corpus the full 500M index covered all eight documents and
  1,712 pages (26.0 min on XPU) and the full 24-question Phase 2 score was Hit@1 13/24 (54%),
  Hit@5 23/24 (96%), MRR 0.73, all 3 figure questions in the top 5; the only expected page
  outside the top 5 was q02 at rank 6 (`docs/eval/visual-eval.md`). The earlier 256M OSTEP-subset
  partial run (11 questions scored, 13 skipped, Hit@1 5/11, Hit@5 9/11, MRR 0.58) is kept as
  history. Raw
  MaxSim scores are not comparable to cosine or across models (the same page scored 17.41
  under ColSmol-500M and 17.40 under 256M), so it stays a separate ranker rather than a fused
  weight.
- Ranking is sensitive to wording, and "diagram" used to be the strongest single offender.
  The hybrid ranker (BM25 + cosine, repeated-term gate) fixes the original question: p6 moves
  from rank 30 to 3 and `liec-digital` p349 disappears, so the blocked-state definition is in
  the prompt. What is **not** fixed is the cleaned question without the word "diagram": p6
  lands at rank 9, outside `k=5`, because several process-API pages outscore it lexically.
  That is recorded as a miss in `docs/hybrid-ranking.md`, not hidden. Cosine-only ranking is
  still available with `--no-hybrid` for the A/B comparison.
- The conversation rule is a keyword heuristic, not a language model deciding what "it"
  means. It was measured on one two-turn session; a follow-up that starts with a pronoun but
  no continuation word ("it?") can still retrieve the wrong pages. The history block helps
  the answer but cannot fix retrieval on its own.
- Indexing a user PDF runs in a background thread; the window polls status every 300 ms,
  shows separate Text embedding and Image embedding rows with state, count and percentage,
  and refuses a second upload while one runs (409).
  Cancel is checked between embedding batches, not inside the in-flight HTTP request, so it
  takes effect after the current batch finishes; the saved copy and any chunk file are removed,
  and a cancel that arrives after the last batch also removes the registry entry. Tested through
  Edge on a synthetic 30-page PDF (240 chunks, showing 128 of 240 text chunks at 53% with image
  embedding queued and cancelled clean); a real 500-page PDF's total time and cancel
  latency were not measured. A failure is reported at the end of the job; an uploaded PDF can
  be removed from the Documents page and the demo library is refused. Scanned PDFs are still
  refused rather than OCR'd.
- Answer quality has one hand-scored baseline from the earlier 8-document corpus, not a general
  measure. On 31 Dec the fixed 24-answer set (the five refusal questions excluded) was run on LM
  Studio `qwen3.5-4b` and read
  against `docs/eval/ground-truth.md`: 20 correct, 4 partly, 0 wrong, all 24 citing an expected
  page (`docs/eval/hand-score-31-dec.md`). Three of the partly answers (q05, q09, q16) were
  OSTEP questions removed in v1.0.2; q19 remains. The partly answers are explained there; there were no
  wrong or refused answers to answerable questions in that run, the scoring is not blind or
  independent, and it is one model and one run. There is still no hallucination rate, no
  long-answer check, no second model's scores, and a 4B model can misread a source or write a
  wrong page number in prose; the citation list itself comes from retrieval, not from the
  generated text.
- History is per-profile `localStorage` in the app's WebView2 data folder
  (`%LOCALAPPDATA%\pixelopdf\webview`), capped at 20 conversations, so it survives closing
  and reopening the app; clearing site data or deleting that folder removes it, and it is not
  shared between machines or browsers.
- Answers use five pages in an 8k context, each capped at 4,000 characters by default;
  `--detailed` raises that to six pages, 6,000 characters and 16k on request. A question
  that needs a long comparison across documents may still lose the part that did not fit,
  and a page longer than the cap is cut.
- Embedding was built with LM Studio on the Intel Arc 140V GPU. A CPU-only machine should work
  through the same HTTP API but has not been timed here; retries cover transport drops, not a
  GPU driver that keeps crashing.
- The vector cache is tied to `text-embedding-nomic-embed-text-v1.5`, its task prefix and the
  chunk file. Changing any of them rebuilds all 5,789 vectors on the current corpus (earlier
  8-document run: 5,988 vectors, 99.5 s on this machine).
- Table chunks run to ~3,200 characters, 4× text chunks. If short table questions miss,
  split table pages at register headings instead of by size.
- Vector diagrams (pinouts, block diagrams) contribute no text. The rendered cited-page pane
  lets a reader see them; the page-image retriever (`src/visual.py`, ColSmol-500M MaxSim) also
  ranks them by picture. On the earlier 8-document corpus the index covered 1,712 pages (built
  in 26.0 min on the Arc XPU, ~500 MB on disk); its full Phase 2 retrieval score was Hit@1
  13/24 (54%), Hit@5 23/24 (96%), MRR 0.73, all 3 figure questions in the top 5. Fusing it with
  text retrieval (RRF: text top-5 + visual top-10, visual weight 1.0) scored Hit@1 14/24,
  Hit@5 24/24, MRR 0.750 against text-only Hit@1 12/24, MRR 0.701. The current repo visual
  index covers the 4 remaining documents (1,653 pages). It is a separate modality that
  supplements text retrieval,
  its score is not a cosine, it does not OCR, and a question that describes only a figure may
  still need topic words in the query; the rendered pane stays how a reader sees the diagram.
  The base installer ships no vision runtime, model cache or page-image vectors: the user
  installs PyTorch and sentence-transformers into their own interpreter (with the ColSmol
  weights in their Hugging Face cache) and selects it in Settings; text-only use works without
  it, and existing `index/visual` vectors and weights are reused when the image model is the
  same.
- Scope is text-layer PDFs. A scanned PDF is detected (`has_text_layer`, `empty_pages`) and
  reported, but yields no text chunks; OCR is deliberately out of scope. The corpus build
  names the empty pages and skips a document with zero chunks. Rendering can show a scanned
  page once someone cites it, but no text answer can be quoted from it.
- Headers that vary slightly in wording per page can survive the filter. It is a heuristic,
  not OCR-grade layout analysis.
- The macOS and Linux path branches are written and unit-tested by faking `sys.platform`,
  but only the Windows branch has run on a real machine.
- Settings are plain JSON on the local machine. The optional hosted answer API key may be
  saved there (or supplied by `PIXELOPDF_HOSTED_API_KEY`), so it is only as private as the
  user's Windows profile; `GET /api/settings` exposes only whether a key is set, and the UI
  field is write-only. Keys for embeddings are not supported because embeddings stay local.

## 9. Likely viva questions

**Why not just send the whole PDF to the model?**
Context limits, cost, and no page-level grounding. Retrieval also lets a 4B local model
answer from three pages instead of 600.

**Why run the models locally instead of calling an API?**
Embedding the corpus is 5,789 chunks (earlier 8-document corpus: 5,988), about 1.2 million tokens per rebuild. A hosted
embedding API would charge for that every time the chunker changes and would mean sending
the corpus out. Local LM Studio does it in about 100 seconds, once, and caches the result.
Per question, only the question and retrieved pages are sent to the answer model, and by
default those stay on the machine too. Settings can opt in to a hosted answer-only endpoint
(Ollama Cloud or any OpenAI-compatible API) with its own key; embeddings and page images
still never leave the machine.

**Why not use a vector database (Chroma, FAISS)?**
The whole index is 5,789 × 768 floats, 18.3 MB, and one matrix multiply finds the top five in
milliseconds. A database adds an install, a background service and a failure mode without
making this faster; the vectors would still be built the same way. Revisit if the corpus
grows by an order of magnitude.

**How is a citation guaranteed to be a real page?**
The page comes from the chunk record created at load time, and the source list is generated
from the retrieved hits. The model only writes `[n]` markers, and the app maps them back to
that numbered list. The model can still write a wrong page number in a sentence, which is
why the UI shows the retrieval list rather than trusting the prose.

**Why keep the page number on every chunk?**
So a citation is a fact, not a guess made after generation. It also makes the Phase 1 vs
Phase 2 per-tag comparison possible, because failures can be attributed to pages.

**Why chunk at 800 characters?**
It fits the embedder's context with room for the question, keeps one idea per chunk, and
stays small enough that the top-5 results can be pasted into the answer prompt.

**Why two retrievers?**
Text retrieval cannot see a pinout diagram. The page model embeds an image of the page, so
"which pin is GPIO4" can be answered from the drawing. Text stays primary because it is
cheap and precise; images are added for tables and figures.

**How do you know retrieval improved?**
The tagged sheet has 18 questions on the current corpus (13 answerable, 5 refusal) after the
OSTEP questions were removed in v1.0.2; earlier runs used 25–30 questions with a known page and
a tag (`text`, `table`, `figure`, `not-in-docs`), five never used for tuning, scored before and
after each change, per tag. The recorded metrics predate the removal and have not been re-run on
the 18-question sheet.

**How does a conversation keep context without an extra model call?**
Two small pieces. A follow-up rule ("and…", "what about…") prepends the previous question
for retrieval, and the last three turns go into the prompt as plain context with their
citation markers stripped. Retrieval stays per-turn, so every source list still comes from
that turn's search; nothing old can be cited by accident.

**How does "chat with this PDF" work?**
The document id is already in every chunk record, so `--doc` ranks only that PDF's rows of
the matrix — no second index and no re-embedding. `python -m src.library add` puts a user's
PDF into the same hash-named cache and records its path in `index/library.json`, so imported
documents behave exactly like corpus documents.

**What happens when the answer is not in the documents?**
The prompt requires "not in the documents", and the `not-in-docs` tag measures how often
that actually happens instead of the model inventing an answer.

**Is this just a wrapper around a model?**
No: document parsing, page-anchored chunking, margin removal, table handling, hashed
indexing, and a two-retriever design are all project code. The model only writes the final
sentence from text we chose.

**Why a GPU-less laptop is enough?**
Embedding 800-character chunks and searching 6,000 vectors is cheap. Only the page-image
retriever is heavy, and that indexing can run once on a free Colab/Kaggle GPU.

**Why are settings not saved next to the program?**
Because after installation that folder is read-only for a normal user account, so the file
would silently never persist. `%LOCALAPPDATA%` is writable and per user. The index is the
opposite case: it has to travel to the demo laptop, so it stays with the project.

**How do you know the loader and chunker still work after a change?**
396 automated checks run in about a minute: `python -m unittest discover -s tests`. They
build their own PDFs, so they do not depend on the corpus, and they pin the rules the
report claims — page numbering, no cross-page chunks, table pages kept whole, ranking by
cosine, BM25 and the repeated-term gate, citations mapped back to pages, page expansion
deduping by page, document scoping, follow-up retrieval, and both answer profiles.

**Why cache vectors on disk instead of embedding at startup?**
Embedding 5,789 chunks takes minutes; the corpus does not change between questions. The
cache key is the chunk file's hash, the model name and the document prefix, so the vectors
are reused only while they are still correct.

**What happens if the embedding server dies halfway?**
Each batch is retried, then split; finished files are already on disk and every file is
written atomically, so a rerun resumes instead of starting over. That is not theoretical:
it happened on the first full build of the earlier Ollama backend, when its GPU runner dropped.

## 10. How it was built

Python 3.14, PyMuPDF, and LM Studio for text embedding and answers by default, with Ollama,
OpenVINO Model Server or a custom OpenAI-compatible server selectable locally and a hosted
answer-only route (Ollama Cloud or generic OpenAI-compatible API) opt-in. The optional
page-image retriever uses PyTorch/torchvision with ColSmol-500M locally and is user-managed:
`scripts/setup-vision.bat` installs it into a source checkout's `.venv`, while the installed
base app carries only `src/vision_worker.py` as data and launches it under the interpreter
with PyTorch chosen in Settings; the base installer does not bundle the vision runtime, the
ColSmol cache or demo page-image vectors. Code written with an AI coding agent acting as pair
programmer; every file was run locally against the real PDFs, and the numbers in this
document come from those runs, not from estimates. The loader, chunker, paths, settings,
vector cache, search, page expansion, page-image retrieval, worker protocol, provider routes
and answer prompt are covered by 396 automated tests (standard-library `unittest`).
