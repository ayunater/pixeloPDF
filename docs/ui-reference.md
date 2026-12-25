# UI reference: what to borrow

![Stratify web app](ui/reference-stratify.png)

Screenshot of the Stratify web app (<https://stratify.com>), kept as a layout reference for the
December–January UI work. Reference only: no assets, fonts, icons or copy are reused, and the
finished app should not look like a copy of this.

The notes below belong to the 26–28 Dec pass, which borrowed Stratify's structure and depth. The
29 Dec pixeloPDF reskin replaced the cream/Inter look with a terminal theme; it keeps the three
zones and the rule that every source row carries its own state.

## What is worth taking

- **Three zones.** Narrow left nav, one wide work column, nothing else. No dashboard tiles and
  no chart furniture.
- **The greeting asks one question.** "How can I help you today?" with a single input below it,
  and the input is the same component inside a conversation.
- **Suggestions instead of empty space.** Two small cards above the task list: a recently
  viewed file and a suggested next action. For us that becomes recently asked PDFs and three
  sample questions drawn from the corpus.
- **Every list row carries its state.** Owner, priority, due, status as small pills on the row
  itself, not in a separate column of badges.
- **Quiet borders.** Hairline outlines, white cards, one accent colour. The screenshot's warm
  cream panel behind "Previously viewed files" is the only filled block on the page.
- **Input with an attachment affordance.** "@ to tag a file or collection" in the placeholder is
  the same idea as our `--doc` scope: the scope lives in the input, not in a settings dialog.

## What does not carry over

- The upgrade banner and "Only 5 AI reports left" counter. Our app has no quota.
- The task board, meetings, task prioritisation. Ours is a question-answering app, not a
  project tool.
- The emoji in the heading and the marketing chips in the top strip.

## Mapping to our app

| Reference element | Ours |
| --- | --- |
| Left nav (Home, New Chat, Saved Files, Settings) | Documents, Ask, History, Settings |
| "Welcome, Sam" heading + question | "Ask your PDFs" heading + question, no name |
| Previously viewed files card | Recently used documents, with page counts |
| Suggested task cards | Three sample questions, one per tag (definition, figure, table) |
| Task rows with pills | Source rows: document, page, and the page-image thumbnail |
| Input placeholder with @ | Input placeholder: "Ask, or type @doc to scope one PDF" |

## Where the page image goes

The reference has no answer pane, so this is the one place we depart: an answer keeps its text
in the main column and the cited page image opens in a side panel, with the `[n]` markers
clickable and the pane swapping to that page. Clicking the page itself opens it enlarged over
the window, because a 300 px column is a preview, not a reading surface. That is the feature
the plan calls "page image beside the answer", and it is built: the renderer, the pane, the
markers and the enlarged view.

## Where the window is now (31 Dec)

![First screen: terminal-style greeting, indexed documents and the sample questions](web-empty-29-dec.png)

![A real answer: cited pages first, retrieved-but-uncited pages marked](web-answer-29-dec.png)

![History: the saved conversation with its turn count, sources and reopen/delete actions](web-history-31-dec.png)

![Stopped: the partial answer stays on screen with a note that it is not saved and has no citations](web-stopped-31-dec.png)

![Uploading: a live progress bar, chunks embedded and a Cancel button](web-upload-progress-31-dec.png)

![The icon at 16 to 128 px on the dark and the white theme](icon-sizes-31-dec.png)

![First run: LM Studio is unreachable, so the banner names the dead URL and offers a re-check](web-first-run-31-dec.png)

![Documents: upload and remove your own PDF above the bundled demo library](web-documents-29-dec.png)

![The cited page opened enlarged over the window](web-page-zoom-29-dec.png)

The shell moved from PySide6 to React + Vite in a pywebview/WebView2 window on 26 Dec, got the
loopback API and the installer on 27 Dec, and on 29 Dec was reskinned as **pixeloPDF**. The
reason for React was iteration cost: CSS made the remaining layout work cheaper, while the
Python pipeline stayed exactly where it was. The Qt window was deleted, not kept as a second
path.

What the 29 and 30 Dec passes changed:

- **Look.** The window is a terminal: JetBrains Mono for text, Space Mono for headings, a deep
  slate ground, one lime accent, 2px panes whose title sits on the border, a `$` prompt and
  a block cursor. Active edges carry a soft lime glow driven by `--glow-*` tokens; the white
  theme sets them to `none`, and deleting the last block of `styles.css` removes it everywhere.
- **Themes.** `black` is the default; `white` is a high-contrast projector theme. `T` or the
  sidebar chip switches, and the choice is kept in `localStorage`.
- **Citations.** Cited pages come first (`2/5`), and pages that were retrieved but not cited
  carry a `retrieved` pill; an answer with no citations says so.
- **Recent questions.** The empty state lists the last eight questions from `localStorage`, so
  one can be run again after a restart.
- **Uploads.** The Documents page can add and remove a user PDF; indexing runs in a
  background job and the page shows a progress bar, percentage and chunks embedded beside a
  **Cancel** button that stops after the current batch and removes the saved copy. Removal
  calls `DELETE /api/documents` and leaves the demo library intact.
- **Name and icon.** The window, installer and exe are `pixeloPDF`. The mark is a glowing
  lime rounded tile with a folded corner, code brackets around a pixel `P` and a magnifier
  over the `P`; the bold shapes are kept simple so they still read at 16-32 px in the
  window title bar and taskbar. It is rendered at 1024 px and exported to the 512-px tile,
  a multi-size `.ico` (16-256 px), the 64-px favicon and the inline `Logo.jsx` used beside
  the wordmark. `icon-sizes-31-dec.png` shows 16, 24, 32, 48, 64 and 128 px on both themes.

| Reference element | 29 Dec window | Next |
| --- | --- | --- |
| Left nav: Home, New Chat, Saved Files, Settings | brand, New chat, Ask, Documents, History, Settings; all four are real pages | the endgame before the 31 Dec planned final date adds the installer check and settles the composer |
| Greeting with one question | "Ask your PDFs" with a block cursor | — |
| Suggestion cards with one idea each | three real questions from `data/questions.jsonl`, one per tag; clicking sets that PDF's scope and fills the input | — |
| Bento of a large card and small cards | Indexed documents card, three suggestion cards and a recent-questions panel | — |
| Recently viewed files card, with page counts | "Recent questions" from `localStorage`, plus the indexed list in the nav and a History page that reopens a saved conversation | ? |
| Every list row carries its state | source rows: marker, document, page pill, `retrieved`/`image` pills, 40×52 thumbnail | — |
| Tag icons | definition, figure and table icons on the cards | — |
| Floating composer with scope inside it | detached composer with the scope select inside it | endgame before 31 Dec, once typing `@doc` replaces the select |
| Answer text with the cited page beside it | done; `[n]` markers and source rows swap the pane, and the page opens enlarged | — |
| Add a file from the input row | plus in the nav and on the documents card, plus an Add PDF button on Documents; a picked PDF is copied to `index/uploads`, embedded on this machine and listed under **Your PDFs** above the demo library; uploaded rows have a remove button, with a live progress bar and a Cancel button while indexing | — |

Three things the screenshots hide: long conversations scroll inside the work column, the page
pane scrolls a tall page rather than shrinking it, and the upload progress percentage was
measured on a synthetic 120-page PDF (360 chunks), not a real 500-page file; Cancel is checked
between embedding batches, not inside the in-flight request. Those need a HiDPI and a
large-file check later.

The gap is narrower than it was, but it is still a gap. History and Settings are real pages and
history survives a reload, but the composer still uses a select rather than `@doc`, and the native
WebView2 window has not been captured ? the screenshots are the same build in Edge. The installer
was last built before the pixeloPDF rename and needs one rebuild before it matches the new exe
name; running it on a clean machine is part of the endgame before the 31 Dec planned final
date (the author reports the installer works on the college system and installs the Python
packages; a clean-VM check is open). The ColSmol page-image retriever is the final feature
(`src/visual.py`; a 256M run indexed four OSTEP chapters, 59 pages, with a partial 11-question
score in `docs/eval/visual-eval.md`; default switched to 500M and full build running), so the
rendered pane and the image ranker are both part of the page-image stage.

> **Later status:** the installer was rebuilt after the pixeloPDF rename, including v1.0.2,
> which removed the four OSTEP chapters, their 11 questions and all OSTEP-derived index files
> from the corpus. The 256M OSTEP-subset run mentioned above is kept as history in
> `docs/eval/visual-eval.md`; the current repo visual index covers the four remaining documents
> (1,653 pages). A clean-VM installer check is still open.
