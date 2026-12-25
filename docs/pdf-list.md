# PDF list

Goal: 5 to 10 documents, a few hundred pages of the useful parts, mixing plain text,
tables and figures. Everything here is free to use; the licence column is what goes into
the report's references.

PDFs live in `data/pdfs/` and are **not committed** (git-ignored). This file is committed,
so it doubles as the bibliography.

The installer ships the four corpus documents (Lessons In Electric Circuits I and IV,
Computer Networks, RP2040 datasheet). `data/sources.json` is the manifest; the packaged app
leaves out any entry marked `"bundle": false` together with its PDF, chunks and vectors.

## Documents

| # | Document | File | Pages | Licence | Role in the test set | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Lessons In Electric Circuits, Vol. I (DC) | `liec-dc.pdf` | 557 | CC BY | circuit diagrams, formulas, worked examples | added |
| 2 | Lessons In Electric Circuits, Vol. IV (Digital) | `liec-digital.pdf` | 516 | CC BY | diagrams, truth tables | added |
| 3 | Computer Networks: A Systems Approach, v6.1 | `cn-systems-approach.pdf` | 489 | CC BY 4.0 | protocol questions, layered diagrams | added |
| 4 | RP2040 Datasheet (pages 9-60, 195-215, 583-600 indexed) | `rp2040-datasheet.pdf` | 615 (91 indexed) | CC BY-ND 4.0 | table + figure questions: pinouts, registers, electrical specs | added |

Total: 2,177 pages on disk, 1,653 selected, 1,652 with text, 5,789 chunks.

The four OSTEP chapters used during development are not part of the current corpus: they were
removed in v1.0.2 together with their 11 questions and all OSTEP-derived index files.

## Sources and attribution

Paste these into the report's references.

- **RP2040 Datasheet** — Raspberry Pi Ltd, *RP2040 Datasheet*, CC BY-ND 4.0.
  <https://datasheets.raspberrypi.com/rp2040/rp2040-datasheet.pdf>
  ND: the file must stay unmodified. Do not cut pages out of it and redistribute;
  limit what gets indexed in code instead.
- **Lessons In Electric Circuits** — Kuphaldt, T. R., *Lessons In Electric Circuits*,
  CC BY. <https://www.ibiblio.org/kuphaldt/electricCircuits/>
  (moved from the Design Science License to CC BY in 2021).
- **Computer Networks: A Systems Approach** — Peterson, L. and Davie, B., CC BY 4.0.
  Read: <https://book.systemsapproach.org/>. PDF asset: the `book.pdf` attached to the
  project's `v6.1` release at <https://github.com/SystemsApproach/book/releases>.
  Prefer that over third-party copies floating around course sites.

## Measured

`python -m src.corpus --list` loads every file, reports text layer and chunk counts:

| File | Pages | Indexed | Characters | Chunks | Empty pages |
| --- | --- | --- | --- | --- | --- |
| `liec-dc.pdf` | 557 | 557 | 1,174,769 | 1,641 | 0 |
| `liec-digital.pdf` | 516 | 516 | 1,057,984 | 1,407 | 0 |
| `cn-systems-approach.pdf` | 489 | 489 | 1,457,885 | 2,506 | 1 |
| `rp2040-datasheet.pdf` | 615 | 91 | 1,938,952 | 235 | 0 |

These are printed pages, so a citation is the number you would type into a PDF viewer.

## Decisions taken

1. **Whole books, not chapters.** LISC and the networking book only ship as one PDF and
   only ship one subject each, so all of it is indexed. If retrieval on 19 Dec shows
   questions clustering in a few chapters, trim with the `pages` field in
   `data/sources.json` — no code change.
2. **Datasheet is page-ranged.** 91 of 615 pages are indexed: intro and pinouts (9-60),
   a register-cluster sample (195-215), and the electrical specs (583-600). This keeps the
   table-heavy pages without 500 pages of peripheral registers nobody asks about, and it
   keeps the CC BY-ND file unmodified.
3. Datasheet "figure" questions have diagrams that are vector and carry no text of their own.
   The ColSmol page-image retriever finds pages by their picture once its image index is
   built (`src/visual.py`, `scripts/build_visual_index.py`); the default is ColSmol-500M.
   The rendered cited page still shows the diagram. No OCR: a figure is ranked as an image,
   not quoted as text.
