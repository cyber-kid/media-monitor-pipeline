# Mini Media-Monitoring Pipeline

An end-to-end media-monitoring pipeline for **one configurable brand/topic** over the last
~7 days. It pulls mentions from **two source types** (news RSS + Telegram web preview) with **no
paid APIs**, then runs five file-to-file stages:

```
collect → normalize → dedup → sentiment → report
```

Each stage reads a file and writes a new file (JSONL), so every stage is independently
re-runnable and debuggable. Everything brand-, source-, and threshold-specific lives in
`config.yaml` — no hardcoded values in module code.

> ### Note on the demo topic (please read)
> The original test-task target was **"Нова пошта"**. When I ran live collection, its coverage
> in the 7-day window was **~0 mentions**: it simply was not in the news cycle that week, its own
> Telegram channel exposes no public `t.me/s/` web preview, and naive substring matching on the
> short keyword "НП" produced only false positives (it matches inside words like "при**нп**ринципі").
> With ~0 real mentions it was impossible to hit the required ~100–200 volume or produce a 30-item
> sentiment evaluation.
>
> Because the pipeline is fully config-driven, the committed demo run instead monitors
> **"Зеленський"** — a distinctive, well-covered topic that yields real volume with genuine
> cross-outlet reprints (to exercise dedup) and varied sentiment. **The code is identical; only
> `config.yaml` changed.** To monitor any other brand/topic, edit only `config.yaml`.
>
> This run collected **251 mentions** (25 news + 226 Telegram) across ≥7 days.

---

## How to run

Requires **Python 3.11+**.

```bash
python -m venv .venv && source .venv/bin/activate
make install                 # pip install -r requirements.txt
# edit config.yaml to set the brand/topic, keywords, feeds, channels
make run                     # = python -m monitor.cli all
open reports/report.html
```

`make run` executes the whole pipeline: collect → normalize → dedup → sentiment → eval → report.
Because handoff is file-based, you can also run a **single stage** against existing intermediate
files:

```bash
python -m monitor.cli collect      # or: normalize | dedup | sentiment | eval | report
```

Run the tests with `make test` (`python -m pytest -q`). Use `make clean` to clear
`data/` and `cache/` before a fresh run — `normalize` globs all of `data/raw/*.jsonl`, so a
re-run on a new day (or after a topic switch) should start clean to avoid mixing old and new dumps.

**Reproducibility of the committed artifacts.** `reports/report.html` and `eval/agreement.json`
are a **snapshot** of the live Зеленський run (2026-07-18). A fresh `make run` collects *new* live
data whose content-hash `id`s won't match the committed `eval/gold.csv`, so the eval stage will
report "skipped" until you regenerate and re-label a gold set. The committed snapshot is the graded
artifact; the code reproduces the *process*, not the exact same day's news.

**Sentiment backend.** The default backend is a local HuggingFace model (offline, reproducible).
An LLM backend is also implemented behind the same interface and is selectable with **no code
change** via `sentiment.backend: "llm"` in `config.yaml`; it reads an API key from `.env`
(`cp .env.example .env`) and requires you to wire a provider in `monitor/llm_client.py`.

**Environment note.** On some Python builds (e.g. the python.org macOS framework build) `feedparser`
uses a `urllib` that ships without a CA bundle and RSS fetches fail TLS verification. If you see
`CERTIFICATE_VERIFY_FAILED`, point Python at certifi's bundle:
`export SSL_CERT_FILE=$(python -m certifi)`. Most system Python installs don't need this.

---

## Schema design

Every record after normalization speaks one unified schema — a single `Record` dataclass
(`monitor/models.py`). Fields are added as the pipeline progresses and **earlier fields are never
dropped**, so each stage's output is a strict superset of its input:

| set by | fields |
|---|---|
| collect | `source_type`, `source_name`, `platform`, `author_or_channel`, `title`, `text`, `url`, `collected_at`, `raw` |
| normalize | `id` (stable content hash), `published_at` (UTC ISO-8601), `lang` (uk/ru/other) |
| dedup | `cluster_id`, `is_representative`, `cluster_size` |
| sentiment | `sentiment`, `sentiment_score`, `sentiment_model` |

**Why this shape.** One dataclass with safe defaults means every stage can read and write the same
type, an RSS article and a Telegram post become structurally identical after normalization, and the
original source payload is preserved verbatim under `raw` for provenance. **`text` is immutable
after collect** — dedup and sentiment build separate comparison strings and never mutate the stored
text. JSONL is written with `ensure_ascii=False` so Cyrillic stays human-readable on disk.

---

## Dedup solution

Dedup is **additive** — it never deletes a record, only annotates it, so
`deduped.jsonl` has exactly the same count as `normalized.jsonl` (251 → 251 here). It clusters
copies of the same story and marks one representative per cluster.

**Comparison text.** All matching runs on a comparison-only string (lowercased, URLs/emoji/
punctuation/whitespace and common boilerplate stripped) built by `monitor/textnorm.py`. The stored
`text` is never touched.

**Three tiers:**
1. **Exact** — same canonical URL (drop `utm_*`, fragment, trailing slash) or SHA-256 of the
   comparison text.
2. **Near-duplicate** — TF-IDF vectorize → cosine similarity; pairs at or above
   `dedup.similarity_threshold` (**0.8**) are "the same story" and collapse into one cluster.
3. **Same event, independently written** — different wording, low similarity → kept in **separate**
   clusters (never merged).

Clustering uses **union-find / connected components** so A≈B≈C group together. The representative is
the earliest `published_at` (tiebreak: longest text).

**Threshold justification (0.8).** Tuned empirically with `python -m monitor.tune_threshold`, which
prints borderline pairs around the threshold. In this run, pairs **above** 0.8 are genuine reprints,
e.g. two outlets running the near-identical line *"Прем'єр-міністр Польщі Дональд Туск привітав
рішення президента Володимира Зеленського…"* (cosine ≈ 0.90), or the same channel reposting
*"Доручив Євгенію Хмарі виконувати обовʼязки міністра оборони"* (≈ 0.94). Pairs that drift below
~0.8 are typically different stories that merely share the subject's name, so 0.8 cleanly separates
"reprint" from "same topic, different story."

**Multi-source policy.** *Within* a source type, near-duplicates merge aggressively into one cluster
(this run produced 15 such **merged** clusters — e.g. a size-4 cluster of one Telegram channel
reposting the same Kabmin-reshuffle item four times). *Across* source types (a news article and a
Telegram post about the same story) the design **links them with a shared `cluster_id` but does not
treat them as duplicates of each other** — each platform stays its own mention. A helper
`cluster_link_type()` classifies each cluster as `single` / `merged` / `linked` (used in tests and
ad-hoc analysis rather than surfaced in the report). In *this* run no cross-source pair cleared the
threshold (RSS summaries and Telegram phrasing differed too much), so there were 0 `linked` clusters;
the linking behavior is covered by the unit test
`tests/test_dedup.py::test_cross_source_pair_is_linked_not_merged`.

**Known limitation — connected-components chaining.** Naive transitive clustering can drift (A≈B,
B≈C, but A and C dissimilar). The pipeline mitigates this with a **chaining guard**: a member stays
in a cluster only if it also clears the threshold against the cluster **representative**, otherwise
it splits into its own singleton. This caps drift but does not eliminate all pathological chains;
`tests/test_dedup.py::test_chaining_guard_splits_transitively_linked_but_dissimilar_member` locks the
behavior in. Embedding-based event clustering (below) would be the more robust long-term fix.

**This run:** 251 mentions → **232 unique stories** (clusters). The gap (19 collapsed reprints) is
the headline "amplification" signal.

---

## Sentiment

**Backend used:** local HuggingFace **`cardiffnlp/twitter-xlm-roberta-base-sentiment`** — a
multilingual XLM-RoBERTa model with native 3-class output (positive/neutral/negative) that covers
Ukrainian/Russian. English-only models are deliberately avoided (they silently fail on uk/ru). The
model is loaded lazily so the rest of the pipeline runs without `torch`/`transformers` installed.

**Distribution (251 mentions):** 220 neutral / 17 positive / 14 negative (raw); 208 / 12 / 12 per
cluster. News headlines are overwhelmingly factual, so neutral dominates — expected.

**Evaluation.** 30 mentions were hand-labeled as a gold set (`eval/gold.csv`), sampled **stratified
across the classifier's predicted labels** (10/10/10) so the confusion matrix and kappa are
informative despite the neutral-heavy population. Metrics (`eval/agreement.json`):

- **Agreement (accuracy): 66.7%**
- **Cohen's κ: 0.50** (moderate)
- Confusion matrix (rows = gold, cols = predicted):

  |            | pred pos | pred neu | pred neg |
  |------------|:--------:|:--------:|:--------:|
  | **gold pos** |   6      |   0      |   4      |
  | **gold neu** |   4      |   9      |   1      |
  | **gold neg** |   0      |   1      |   5      |

The most systematic disagreement: **4 of the gold "positive" items were called "negative"** by the
model. These are Ukrainian military-success posts (e.g. "СБУ knocked out a Russian Tu-95 bomber") —
a human reads them as a positive result, but a tweet-trained model keys on the violent/war
vocabulary and scores them negative. This is a real, explainable domain gap, not random error.

> **Caveat on the gold labels.** The task originally intended a *human* to hand-label the gold set;
> in this session the user delegated that to the AI assistant, so the 30 gold labels were produced
> by Claude reading each text (independently of the classifier's output, not by copying its
> predictions). Because both the gold set and the classifier are now AI systems (different models,
> different criteria), the eval is a **cross-model agreement**, which is weaker than a human gold
> standard. A production eval should use independent human annotators.

---

## AI usage (mandatory disclosure)

This project was built with an AI coding assistant (Claude) under a structured workflow:
brainstorm → written spec → written plan → per-task implementation, each task reviewed by a separate
adversarial AI reviewer before acceptance. What the AI produced and **what had to be fixed or
verified by hand** during the real run:

- **Design/plan/code drafting** — the AI drafted the spec, the task plan, and each module's code and
  tests. Most modules were faithful transcriptions of the plan.
- **Real bugs the review/run caught and fixed** (not hypothetical):
  - **HTML injection in the report** — the Jinja2 environment used `select_autoescape(["html"])`,
    which does *not* match the template filename `report.html.j2` (ends in `.j2`), so autoescaping
    was silently **off** and scraped text was rendered raw. Fixed to `autoescape=True` with a
    regression test.
  - **Missing tokenizer dependencies** — the XLM-R sentiment model needs `sentencepiece` and
    `protobuf`; the first pinned `requirements.txt` omitted both and the local backend could not
    load until they were added.
  - **Collector resilience** — the RSS and Telegram collectors originally let a single malformed
    entry/post abort the whole run; widened to per-item error handling.
  - **Cache staleness** — the Telegram HTML cache keyed the "latest" page with no date, so a new-day
    re-run served stale HTML; fixed to a per-day cache key.
  - **Keyword false positives** — naive substring matching matched short keywords inside unrelated
    words ("НП" in "принципі", "дія" in "подія"); replaced with Unicode word-boundary matching, and
    keyword filtering was added to the Telegram collector so topic monitoring works across general
    news channels.
- **Judgment calls made by hand / with the user:** the target-topic switch (Нова пошта → Зеленський)
  after live data showed ~0 real mentions; choosing the source channels; the stratified gold-sampling
  decision; and the 30 gold sentiment labels themselves (see the caveat above).
- **Verified by running, not just by reading:** the live collection counts, the sentiment model's
  label scheme, the dedup cluster invariants, and the final report were all checked against the
  actual generated data.

---

## Limitations & what I'd do next

- **Volume is source-limited for niche brands.** A brand not in the weekly news cycle (Нова пошта)
  yields ~0 public mentions; real monitoring of such a brand needs its owned channels or paid
  social APIs. This is why the demo runs on a higher-coverage topic.
- **Sentiment domain gap.** A tweet-trained model mislabels war-success framing (κ = 0.50). A model
  fine-tuned on Ukrainian news, or an LLM backend with a domain-aware prompt, would likely do better.
  There is also a `transformers` 5.x tokenizer warning for this specific model ("incorrect regex");
  results are sensible but a pinned older `transformers` or an alternative uk model would remove it.
- **Gold labels should be human.** See the eval caveat — the current gold set is AI-produced.
- **Storage & scale:** JSONL files are fine at this size; a real deployment would use SQLite/a DB,
  **MinHash + LSH** for near-dup at scale (instead of O(n²) TF-IDF cosine), and
  **embedding-based event clustering** to group independently-written articles about the same event
  (deliberately out of scope here — the current dedup keeps those separate by design).
- **Richer signals:** engagement/reach weighting beyond cluster size, more source types (Twitter/X,
  forums), and per-cluster cross-source linking surfaced in the report.

---

## Project layout

```
monitor/            # pipeline stages (one file per responsibility)
  models.py         # Record dataclass + JSONL helpers
  config.py         # load + validate config.yaml
  collect_rss.py    # RSS collector          collect_telegram.py  # Telegram collector
  textnorm.py       # comparison text, URL canonicalization, keyword matching
  normalize.py  dedup.py  sentiment.py  evaluate.py  report.py
  tune_threshold.py # helper to justify the dedup threshold
  cli.py            # orchestrates the pipeline
tests/              # unit tests per module
config.yaml  requirements.txt  .env.example  Makefile
data/{raw,processed}/   # generated (gitignored)
reports/report.html     # committed
eval/                   # gold labels + agreement report (committed)
```
