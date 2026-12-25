# qwen3.5-9b short performance check (3 questions)

> **Historical record:** this check used questions from the earlier eight-document corpus,
> which included the OSTEP chapters removed in v1.0.2; q01 and q09 are no longer in
> `data/questions.jsonl` (current sheet: 18 questions, 13 answerable).

This is a short latency check of the larger local model, not a benchmark and not a hand-scored
answer-quality baseline. The 4B model remains the measured baseline (`docs/eval/hand-score-31-dec.md`).

| Setting | Value |
| --- | --- |
| Answer model | `qwen/qwen3.5-9b`, Q4_K_M, listed at 6.10 GiB in LM Studio |
| Backend | LM Studio, OpenAI-compatible API at `http://127.0.0.1:1234/v1` |
| Embedding model / retrieval | `text-embedding-nomic-embed-text-v1.5`, top 5 pages, hybrid |
| State | Model already loaded and warm; retrieval + first streamed piece + total answer time only |
| Questions | 3 (`q01`, `q07`, `q09`) |
| Raw timings and answers | `docs/eval/qwen-9b-perf.json` |

**Caveats.** The model was preloaded before timing, so no load time was recorded. Only three
questions were run, on one warm process, without blind or independent scoring. Before the timed
pass one unrecorded `q01` call hit a script-side refusal-check bug, so the timings below start
after that run. These numbers do not compare like-for-like with the 24-answer 4B hand-score run.

## Timings and observed answers

| Question | Tag | Retrieval | First piece | Total | Cited pages | Observed quality |
| --- | --- | --- | --- | --- | --- | --- |
| q01: What is a process? | definition | 445.3 ms | 0.63 s | 10.43 s | `ostep-cpu-intro` p10, p9, p4 | Correct: defines a process as a running program and lists its state. |
| q07: Which registers set the output level of a GPIO pin? | table | 57.2 ms | 13.52 s | 39.96 s | `rp2040-datasheet` p30, p48, p51, p52 | Correct: names `GPIO_OUT` and `GPIO_HI_OUT` and their roles, with additional detail from adjacent register pages. |
| q09: What transitions are possible between process states? | figure | 177.0 ms | 14.31 s | 50.84 s | `cn-systems-approach` p245, p243, `ostep-cpu-intro` p6, p10 | Right state transitions but imprecise wording (`Running/Ready to Blocked`), plus irrelevant TCP-state transitions from the networking sources. |

Mean total answer time across these three questions was 33.75 s (range 10.43–50.84 s). Retrieval
was 57–445 ms and first-piece latency was 0.63–14.31 s; the long totals are mostly generation
time, especially on q09, where the model kept writing after listing the process states.
