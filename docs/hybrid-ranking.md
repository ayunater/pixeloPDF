# Hybrid ranking: cosine + BM25, with a repeated-term gate

Status: implemented 9 Dec (`src/lexical.py`, `src/search.py`). Numbers below were recorded on
the earlier eight-document corpus (5,988 pages, including the four OSTEP chapters removed in
v1.0.2) and from the test suite, not from a prototype. The ranking code is unchanged; the
current corpus has four documents and 5,789 chunks, and these measurements were not re-run.

## 1. The failure that started this

The question

> list all the steps the process goes through in it execution. refer process states to all
> the requied info and explain in detail and draw an ascii diagram to explain it better

retrieved `liec-digital` p349 (a sequential-circuit state machine) as source [4], and the
model cited it for the running/ready definitions. `ostep-cpu-intro` p6 — the page with
Figure 4.2 and the definition of the blocked state — ranked 30, so the answer said that
definition was missing.

Two properties of cosine ranking cause this:

- **Cosine scores are compressed.** For that query the top twelve chunks span 0.765 to 0.735.
  A page about the wrong thing can sit 0.016 below the right one.
- **Embeddings do not weight words.** p349 contains "process" 0 times, "state" 20 times and
  "diagram" 5 times; the question repeats "process" twice. Cosine cannot see that the
  repeated word is the topic.

## 2. Measured result

Rank of each target page after the change, among all pages (`k=5` shown where relevant):

| Query | p5 | p6 | p349 | Retrieved pages (top 5) |
| --- | --- | --- | --- | --- |
| as typed (A) | **1** | **3** | gone | p5, p2, p6, api p8, api p11 |
| cleaned + diagram (B) | **1** | **4** | gone | p5, p2, api p8, p6, cn p243 |
| cleaned, no diagram (C) | **1** | 9 | gone | p5, p2, api p8, api p11, p10 |
| "what states can a process be in" | — | 4 | — | p8, p10, p5, p6, threads p1 |
| "what does the OS do to run a program" | — | — | — | p4, p3, p1, p9, p2 |
| GPIO output registers | — | — | — | datasheet p30, p48, p51, p31, p49 |
| OSI seven layers | — | — | — | cn p31, p32, p33, p34, p109 |
| fork vs exec | — | — | — | api p6, p11, p4, p5, p14 |

A and B now answer the original question from p6: the blocked definition is present and the
ASCII diagram's transitions are cited to p6, which is the page that holds Figure 4.2.

C is a recorded miss, not a hidden one: without the word "diagram", p6's lexical rank falls
below several legitimate process pages (the process API chapter, threads) and it lands at 9,
outside `k=5`. The answer still gets p5/p2/p10 and can list the states, but not Figure 4.2.
Page-neighbour expansion is **not** applied around citations: a source is exactly a page
retrieval ranked, never a ±1 window. If a neighbour page matters, it must be retrieved and
cited as its own page. That leaves C as a real miss for the tagged set to price, not a
silent padding rule.

Latency: 28–264 ms per query (first query includes the one-off 0.2–0.3 s index build, 5,988
pages). Cosine alone was 20–40 ms. The tokenised index is built from chunk records that
search already reads, so no new file or cache.

## 3. What the design got wrong, and what replaced it

The prototype in this file originally specified two things that the implementation did not
keep, both for measured reasons:

**Query coverage was removed.** Coverage (fraction of query terms present on the page) was
implemented, tested, and then dropped: it rewards pages that match generic words ("step",
"information") and cost rank for the page that matters.

| Config | A: p6 | B: p6 | C: p6 |
| --- | --- | --- | --- |
| BM25 × coverage | 5 | 5 | 10 |
| BM25 only | **3** | **4** | 9 |

Coverage's job — "is this page about more of the question" — is already done by summing term
contributions in BM25; multiplying by a ratio double-counted it.

**Page-level fusion replaced chunk-level fusion.** The prototype fused chunk rank lists and
then deduped pages, which inflates pages that happen to have several chunks near the top.
The implemented version ranks pages directly: cosine page score is the best chunk on the
page, BM25 is computed over the page's combined tokens. That made A's p6 rank 3 a property
of the page, not of duplicate chunk slots.

**The gate fallback changed.** The prototype ignored the gate when fewer than `POOL` pages
survived. On a small corpus, or under `--doc`, that silently disables the gate for exactly
the scoped searches it is meant to help. Implemented rule: ignore the gate only when it
leaves **no** page; a partial result is kept, because padding with pages that lack the
repeated word is the bug.

## 4. How it works

### 4.1 Tokenizer (`src/lexical.py`)

- Lowercase `[a-z0-9]+` runs: keeps `gpio4`, `i2c0`, `0x40014000`.
- Drops English stopwords and **instruction words** (`explain`, `detail`, `draw`, `list`,
  `describe`, `show`, `write`, `make`, `give`, `refer`, `info`). Instruction words are not
  topic evidence; leaving them in is how "diagram" outvoted "process".
- Minimal plural stemmer, not Porter: `states → state`, `processes → process`,
  `entries → entry`, while `processor`, `status` and `analysis` stay whole. Porter would
  merge "processor" into "process", which these documents cannot afford.

### 4.2 BM25 (`LexicalIndex.scores`)

Per page, `k1=1.2`, `b=0.75`, and query-term frequency capped at 3 (textbook BM25 ignores
how often a word appears in the question, which is the signal here):

```
score(page) = Σ_t min(qtf(t), 3) · idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·dl/avgdl))
idf(t)      = ln(1 + (N − df + 0.5) / (df + 0.5))
```

Page, not chunk: the prompt is built from pages, and chunking never crosses a page.

### 4.3 The repeated-term gate

> If the question repeats a content word, a page without that word is not a candidate.

`focus = {t : qtf(t) = max qtf, max qtf >= 2, df(t) >= 3}`. A candidate page must contain
every focus term. For query A the focus set is `{process}`; p349 fails, and the gate is why
it disappears rather than merely sinking.

This is the search-engine behaviour people expect (an implicit AND), it is explainable in
one sentence, and it is deliberately conservative:

- one occurrence in the question (the normal case) never triggers it;
- instruction words are stripped before counting, so "explain … explain" cannot gate;
- `df >= 3` stops a typo from emptying the result set;
- if the gate would leave no page at all, it is ignored for that query, and that fallback
  has a test.

The known risk is a repeated synonym ("processor" when the pages say "process"); a term
that appears once — the common case — cannot gate at all.

### 4.4 Fusion

Reciprocal Rank Fusion over the top 50 pages of each list:

```
score(page) = 1/(60 + rank_cos) + 1.5/(60 + rank_bm25)
```

RRF, not a weighted sum of scores: cosine spans ~0.03 on a query and BM25 spans tens, so a
sum needs per-query calibration and one outlier can dominate. RRF uses ranks and one
constant. The cost is that it ignores how far ahead the best cosine hit is, which is
acceptable because both lists are cut to the same 50 candidates and cosine breaks ties.

`LEXICAL_WEIGHT = 1.5` was chosen on the table below, not by taste:

| Weight | A: p6 | B: p6 | C: p6 |
| --- | --- | --- | --- |
| 1.0 | 6 | 4 | 6 |
| 1.5 | **3** | **4** | 9 |
| 2.0 | 3 | 3 | 9 |

Equal weight misses A by one place; 1.5 buys A and costs C. C is already a documented miss
for a different reason (§2), so the weight follows the queries that the user actually asked.

### 4.5 Code

- `src/lexical.py`: tokenizer, stemmer, `LexicalIndex.build`, `scores`, `focus`, `contains`.
- `src/search.py`: `SearchIndex.lexical_index()` (lazy, cached on the instance),
  `page_scores`, `hybrid_pages`, and `search_pages(..., hybrid=None)`.
- `src/settings.py`: `"hybrid": true`, env `PIXELOPDF_HYBRID`.
- `src/answer.py`, `src/chat.py`: `--no-hybrid` reproduces the old cosine ranking for an
  A/B comparison at the viva.
- `ask()` forwards `hybrid`; the chat session stores it.

## 5. Tests

`tests/test_lexical.py` (16 checks): identifiers survive tokenisation; stop and instruction
words are dropped; the stemmer's four cases plus the words it must not merge; chunk records
aggregate per page; pinned page order; a page with the term beats one without it; more
occurrences score higher; an unknown term scores zero everywhere; qtf is capped, not
ignored; the gate fires only on a repeated word, never on an instruction word or a typo; a
gate with no surviving page is a test; `contains` is a per-page mask.

`tests/test_search.py` (`HybridRankingTest`, 7 checks): the cosine winner is not
automatically first; `hybrid=False` reproduces the cosine order; a repeated term removes a
page without it; a page with several chunks appears once; `--doc` scoping applies before
both rankings; an unknown document still raises; the all-pages-survive fallback keeps
results.

Suite total: **127 checks**, about 1 s.

## 6. What this does not fix, and the layout question

"Info is weirdly placed" is real, and it is a different layer. p6's text opens with the
extracted remains of a figure (`Descheduled / Running Ready / Scheduled …`) before any
prose; its embedding is an average of fragments and definitions. BM25 sees through that
because it counts words, but the page still reads badly, and a model given it must tell
fragments from sentences.

Do not change layout yet. First measure it: for each of the 25–30 tagged questions, record
the page, the chunk ordinal of the sentence that answers it, and whether that chunk is prose
or figure fragment. If the misses cluster in figure-adjacent pages, the next levers are:

1. **Page-neighbour expansion was rejected as a default.** It would silently widen every
   citation to a ±1 window, so "source [3]" would no longer name one page and the prompt
   would grow by 40–60%. A cited page stays exactly the page retrieval ranked. If a
   neighbour genuinely answers the question it has to be retrieved and cited on its own;
   keeping the C miss visible is preferable to a rule that hides which page the model saw.
2. **Figure-text flag.** Mark pages whose text is mostly short lines and keep that fragment
   out of the page embedding while keeping it in the prompt. Vectors change: a rebuild.
3. **Reading order.** Two-column documents produce interleaved text. This is a loader change
   and a full rebuild; it needs evidence from the tagged set, not intuition.
4. **Page-image retrieval** (built as the final feature, `src/visual.py`; a 256M run indexed the
   four OSTEP chapters, 59 pages, and its partial 11-question score is in
   `docs/eval/visual-eval.md`; the default is now ColSmol-500M and the full-corpus build is
   pending). p6's figure is already in the text index as fragments, so image retrieval is not
   needed for this case; it is justified by diagrams that extract to nothing, which the
   figure-flag diagnostic should name. It ranks pages by MaxSim over ColSmol patch vectors
   and stays a separate ranker: its score is not a cosine and is not comparable across models.

Record every one of these as a tagged `figure` or `table` question, with the expected page,
so the claim is measurable rather than a story about layout.
