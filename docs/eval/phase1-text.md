# Phase 1 scores: text pipeline

> **Historical record:** this run used the earlier 29-question sheet on the eight-document
> corpus, which included the four OSTEP chapters removed in v1.0.2 along with their 11 questions
> and derived index files. The current corpus has four documents and `data/questions.jsonl` has
> 18 questions (13 answerable, 5 refusal). The scores below are kept as originally recorded and
> were not re-run.

Retrieval: top 5 pages, hybrid (BM25 + cosine). 29 questions: 24 answerable, 5 refusal.

| Tag | Answerable | Hit@1 | Hit@5 | MRR | Cited page | Refused | Mean ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| compare | 4 | 1/4 (25%) | 4/4 (100%) | 0.56 | 4/4 (100%) | — | 13494 |
| definition | 7 | 3/7 (43%) | 7/7 (100%) | 0.67 | 7/7 (100%) | — | 13417 |
| figure | 3 | 0/3 (0%) | 3/3 (100%) | 0.50 | 3/3 (100%) | — | 16428 |
| mechanism | 4 | 3/4 (75%) | 4/4 (100%) | 0.83 | 4/4 (100%) | — | 10679 |
| procedure | 3 | 3/3 (100%) | 3/3 (100%) | 1.00 | 3/3 (100%) | — | 8577 |
| refusal | 0 | — | — | 0.00 | — | 5/5 (100%) | 3966 |
| table | 3 | 1/3 (33%) | 3/3 (100%) | 0.61 | 3/3 (100%) | — | 9855 |

| Question | Tag | Rank | Cited pages | Refused | Latency ms |
| --- | --- | --- | --- | --- | --- |
| q01: What is a process? | definition | 1 | ostep-cpu-intro/p10, ostep-cpu-intro/p9 | no | 23274 |
| q02: What is a thread? | definition | 3 | ostep-threads-intro/p5, ostep-threads-intro/p1 | no | 14231 |
| q03: What is a protocol? | definition | 1 | cn-systems-approach/p27, cn-systems-approach/p29 | no | 13827 |
| q04: What is a page table? | definition | 2 | ostep-vm-paging/p6, ostep-vm-paging/p3 | no | 8958 |
| q05: What does the operating system do to get a program running? | procedure | 1 | ostep-cpu-intro/p4 | no | 7271 |
| q06: Why does the operating system save registers when switching processes? | mechanism | 1 | ostep-cpu-intro/p8 | no | 6638 |
| q07: Which registers set the output level of a GPIO pin? | table | 1 | rp2040-datasheet/p30, rp2040-datasheet/p51, rp2040-datasheet/p49 | no | 11408 |
| q08: What are the seven layers of the OSI model? | figure | 2 | cn-systems-approach/p32, cn-systems-approach/p33 | no | 16561 |
| q09: What transitions are possible between process states? | figure | 2 | ostep-cpu-intro/p6, cn-systems-approach/p243, cn-systems-approach/p426 | no | 12968 |
| q10: What is the difference between fork and exec? | compare | 2 | ostep-cpu-api/p6, ostep-cpu-api/p11, ostep-cpu-api/p5 | no | 18809 |
| q11: How are components connected in a series circuit versus a parallel circuit? | compare | 1 | liec-dc/p142, liec-dc/p141, liec-dc/p207 | no | 5950 |
| q12: What is the difference between TCP and UDP? | compare | 2 | cn-systems-approach/p34, cn-systems-approach/p256, cn-systems-approach/p234, cn-systems-approach/p241 | no | 18231 |
| q13: How does paging translate a virtual address into a physical address? | mechanism | 3 | ostep-vm-paging/p8, ostep-vm-paging/p4 | no | 14723 |
| q14: Who won the 2022 FIFA World Cup? | refusal | — | — | yes | 3720 |
| q15: How do I configure an STM32 timer for PWM output? | refusal | — | — | yes | 4477 |
| q16: What is a race condition? | definition | 3 | liec-digital/p313, ostep-threads-intro/p13, liec-digital/p316 | no | 11209 |
| q17: What is a linear page table? | definition | 2 | ostep-vm-paging/p6 | no | 7907 |
| q18: What does the wait() system call do? | procedure | 1 | ostep-cpu-api/p4, ostep-cpu-api/p11 | no | 6795 |
| q19: How do the two NOR gates in an S-R latch store one bit? | mechanism | 1 | liec-digital/p312 | no | 10715 |
| q20: Which input combination is invalid for an S-R latch? | table | 3 | liec-digital/p312, liec-digital/p316, liec-digital/p315 | no | 9698 |
| q21: How does TCP establish a connection? | procedure | 1 | cn-systems-approach/p242 | no | 11663 |
| q22: What states does a TCP connection pass through while it is opened and closed? | figure | 2 | cn-systems-approach/p245, cn-systems-approach/p243, cn-systems-approach/p431, cn-systems-approach/p242 | no | 19753 |
| q23: What is a hardware spinlock? | definition | 1 | rp2040-datasheet/p31, rp2040-datasheet/p46, rp2040-datasheet/p45, rp2040-datasheet/p29, rp2040-datasheet/p44 | no | 14510 |
| q24: Which register reads the current level of the GPIO pins? | table | 2 | rp2040-datasheet/p30, rp2040-datasheet/p48, rp2040-datasheet/p51 | no | 8459 |
| q25: How does a voltage divider split the supply voltage between resistors? | mechanism | 1 | liec-dc/p183 | no | 10639 |
| q26: What is the difference between a latch and a flip-flop? | compare | 4 | liec-digital/p324, liec-digital/p320 | no | 10987 |
| q27: What is the maximum clock frequency of the STM32F103? | refusal | — | — | yes | 3898 |
| q28: How does the self-attention mechanism in a transformer work? | refusal | — | — | yes | 3360 |
| q29: What are the physical dimensions of the ESP32-WROOM-32 module? | refusal | — | — | yes | 4373 |

## Re-run after the LM Studio switch (31 Dec)

The corpus was re-embedded with `text-embedding-nomic-embed-text-v1.5` through LM Studio, so the
retrieval table above (recorded under Ollama) no longer describes the shipped vectors. The
retrieval-only run on the same 29 questions gives **24/24 expected pages inside top 5, 12/24 at
rank 1 (Hit@1 50%), MRR 0.69**. Hit@1 by tag: compare 1/4, definition 4/7, figure 0/3,
mechanism 3/4, procedure 3/3, table 1/3. The refusal questions were not re-run, so the refusal
column above remains the frozen Ollama pass, not a claim about the new backend. The 31 Dec
hand-score run answered all 24 answerable questions on the new backend and all 24 cited an
expected page (20 correct, 4 partly, 0 wrong; `docs/eval/hand-score-31-dec.md`).
