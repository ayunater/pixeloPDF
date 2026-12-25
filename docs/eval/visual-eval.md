# Phase 2 scores: page-image retrieval (ColSmol-500M), full corpus

> **Historical record:** this run used the earlier eight-document corpus and 24-question
> answerable set, which included the four OSTEP chapters removed in v1.0.2 along with their 11
> questions and derived index files. The current corpus has four documents and
> `data/questions.jsonl` has 18 questions (13 answerable, 5 refusal). The scores below are kept
> as originally recorded and were not re-run on the reduced corpus.

Retriever for this recorded run: ColSmol-500M (`vidore/colSmol-500M`) on the Intel Arc 140V XPU
(`torch 2.16.0+xpu`, bfloat16, batch 2), with each rendered page at 120 DPI encoded to ~871 patch
vectors of 128 dims and ranked by MaxSim. Scoring is retrieval only, with the same expected-page
rule as `src/evaluate.py`: a question counts as a hit when any expected page appears in the ranked
list. Raw results: `docs/eval/visual-eval.json`
(`python scripts/eval_visual.py --out docs/eval/visual-eval.json`).

All eight corpus documents are indexed: 1,712 selected pages from `cn-systems-approach` (489),
`liec-dc` (557), `liec-digital` (516), `rp2040-datasheet` (91 selected pages), and the four OSTEP
chapters (59 pages). The full 24 answerable questions were scored; 0 skipped. The index build on
the XPU took 26.0 min for 1,481 new pages (the remaining 231 were already present), averaging
~0.85–0.90 s per page after the first model load.

| Metric | Result |
| --- | --- |
| Answerable questions scored | 24 / 24 (0 skipped) |
| Hit@1 | 13/24 (54%) |
| Hit@5 | 23/24 (96%) |
| MRR | 0.73 |
| Figure questions in top 5 | 3/3; q08 rank 1, q09 rank 1, q22 rank 3 |
| Warm query time | 0.73 s mean, 0.70–0.82 s range (query encode + MaxSim over 1,712 pages) |
| Corpus for ranking | 1,712 pages, ~284 KB per page matrix |

| Tag | Questions | Hit@1 | Hit@5 | MRR |
| --- | --- | --- | --- | --- |
| compare | 4 | 3 | 4 | 0.88 |
| definition | 7 | 3 | 6 | 0.64 |
| figure | 3 | 2 | 3 | 0.78 |
| mechanism | 4 | 2 | 4 | 0.67 |
| procedure | 3 | 1 | 3 | 0.67 |
| table | 3 | 2 | 3 | 0.83 |

| Question | Tag | Expected page(s) | Rank | Top 5 pages |
| --- | --- | --- | --- | --- |
| q01 What is a process? | definition | ostep-cpu-intro p1, p10 | 1 | ostep-cpu-intro p10, p6, p13, p4; liec-dc p175 |
| q02 What is a thread? | definition | ostep-threads-intro p1 | 6 | ostep-threads-intro p5, p6, p10, p15, p3 |
| q03 What is a protocol? | definition | cn-systems-approach p27 | 3 | cn-systems-approach p28, p27, p78, p29; liec-digital p458 |
| q04 What is a page table? | definition | ostep-vm-paging p3, p6 | 1 | ostep-vm-paging p3, p6, p5, p8, p11 |
| q05 What does the operating system do to get a program running? | procedure | ostep-cpu-intro p4, p5 | 2 | ostep-cpu-intro p1, p4, p2, p5, p9 |
| q06 Why does the operating system save registers when switching processes? | mechanism | ostep-cpu-intro p8 | 1 | ostep-cpu-intro p8, p2; ostep-threads-intro p1; rp2040-datasheet p32, p198 |
| q07 Which registers set the output level of a GPIO pin? | table | rp2040-datasheet p30 | 1 | rp2040-datasheet p30, p48, p51, p41, p50 |
| q08 What are the seven layers of the OSI model? | figure | cn-systems-approach p32, p33 | 1 | cn-systems-approach p33, p31, p32, p34, p109 |
| q09 What transitions are possible between process states? | figure | ostep-cpu-intro p6 | 1 | ostep-cpu-intro p6, p12, p5, p7; cn-systems-approach p243 |
| q10 What is the difference between fork and exec? | compare | ostep-cpu-api p11 | 1 | ostep-cpu-api p11, p6, p7, p1, p14 |
| q11 How are components connected in a series circuit versus a parallel circuit? | compare | liec-dc p142 | 1 | liec-dc p142, p140, p141, p207, p149 |
| q12 What is the difference between TCP and UDP? | compare | cn-systems-approach p34 | 2 | cn-systems-approach p237, p34, p462, p33, p263 |
| q13 How does paging translate a virtual address into a physical address? | mechanism | ostep-vm-paging p4, p5 | 3 | ostep-vm-paging p8, p9, p4, p3, p10 |
| q16 What is a race condition? | definition | ostep-threads-intro p10, p13 | 2 | liec-digital p313, p314, p514; ostep-threads-intro p13, p10 |
| q17 What is a linear page table? | definition | ostep-vm-paging p6 | 2 | ostep-vm-paging p14, p6, p3, p5, p8 |
| q18 What does the wait() system call do? | procedure | ostep-cpu-api p4 | 2 | ostep-cpu-api p11, p4, p14, p15, p8 |
| q19 How do the two NOR gates in an S-R latch store one bit? | mechanism | liec-digital p312 | 1 | liec-digital p312, p325, p318, p76, p322 |
| q20 Which input combination is invalid for an S-R latch? | table | liec-digital p312 | 2 | liec-digital p315, p312, p323, p316, p318 |
| q21 How does TCP establish a connection? | procedure | cn-systems-approach p242, p243 | 1 | cn-systems-approach p242, p243, p245, p238, p241 |
| q22 What states does a TCP connection pass through while it is opened and closed? | figure | cn-systems-approach p244, p243 | 3 | cn-systems-approach p245, p431, p243, p242, p241 |
| q23 What is a hardware spinlock? | definition | rp2040-datasheet p31, p43 | 1 | rp2040-datasheet p31, p29, p54, p42, p45 |
| q24 Which register reads the current level of the GPIO pins? | table | rp2040-datasheet p48 | 1 | rp2040-datasheet p48, p30, p51, p14, p195 |
| q25 How does a voltage divider split the supply voltage between resistors? | mechanism | liec-dc p182, p183 | 3 | liec-dc p201, p184, p183, p181, p187 |
| q26 What is the difference between a latch and a flip-flop? | compare | liec-digital p319, p320 | 1 | liec-digital p319, p324, p323, p325, p320 |

**Reading the misses.** q02 is the only expected page outside the top 5: it ranked 6th, with five
other `ostep-threads-intro` pages above it, so the right chapter was retrieved even though the
expected page fell just short. The other rank >1 questions (q03, q05, q12, q13, q16, q17, q18, q20,
q22, q25) all have the expected page or an accepted alternate page inside the top 3.

**Earlier partial run (256M, OSTEP subset).** Before the default was switched to ColSmol-500M, a
256M CPU run indexed only the four OSTEP chapters (59 pages) and scored the 11 questions whose
expected document was built: Hit@1 5/11 (45%), Hit@5 9/11 (82%), MRR 0.58, mean warm query
0.19 s. It is not comparable to the full 500M result above (different model, smaller ranking pool
of 59 pages, 13 questions skipped) and is kept only as history in git.

**Caveats.** This is a retrieval-only score: no answer was generated, cited or hand-scored. The
question sheet (29 questions, 24 answerable) is not blind and this is one run on one machine.
MaxSim scores are raw and only comparable within the same model and dtype. The XPU/CPU vector
compatibility check for the same model measured cosine >= 0.99955 and MaxSim differences <= 0.0225
on a small sample; no XPU-vs-CPU full-corpus rank comparison was run. The NVIDIA CUDA path is
implemented and auto-detected but was not measured on NVIDIA hardware here. No OCR is involved:
pages are ranked from their rendered pixels, never turned into text.
