# Design — Mini Media-Monitoring Pipeline

**Date:** 2026-07-18
**Source spec:** `media-monitor-SPEC.md` (USCC test task)
**Status:** Approved for planning

## Purpose

An end-to-end media-monitoring pipeline for **one configurable brand/topic** over the last
~7 days, pulling **~100–200 mentions** from **two source types** (news RSS + Telegram web
preview), using **no paid APIs**. Five file-to-file stages: collect → normalize → dedup →
sentiment → report. Deliverables: git repo, README, generated `reports/report.html`.

This design ratifies the source spec and records the decisions made during brainstorming,
plus the concrete choices that resolve the spec's open points.

## Locked decisions (from brainstorming)

1. **Brand = "Нова пошта"**, shipped as a *default value in `config.yaml`*, not a code
   constant. Fully configurable (see "Configurability" below).
2. **Sentiment default = local HuggingFace model** (offline, reproducible, produces the
   graded eval numbers). The **LLM backend is still implemented** behind the same interface
   so `config.sentiment.backend` remains switchable with no code edits, per the spec.
3. **Live collection is run by the implementer** at the M1 checkpoint; sources are tuned to
   hit ~100–200 real mentions, and real data + `report.html` are committed.
4. **Gold labels are hand-labeled by the user.** The pipeline generates a 30-item CSV
   template from real data; the user fills in labels; the tool computes agreement metrics.
   Keeps the eval independent for the mandatory AI-usage writeup.
5. `git init` happens in M0.

## Configurability (hard rule)

`config.yaml` is the **single source of truth**. No module imports a literal feed URL,
channel handle, brand string, or threshold. All of the following are config-driven and
validated at load time by `config.py`:

- `brand` (str), `keywords` (list[str])
- `since_days` (int, default 7)
- `rss.feeds` (list[str])
- `telegram.channels` (list[str])
- `dedup.similarity_threshold` (float, default 0.8)
- `sentiment.backend` (`"local"` | `"llm"`, default `"local"`)

Swapping to a different brand or editing the source lists means editing only `config.yaml`.
The collectors iterate the config's feed/channel lists; keyword matching reads
`config.keywords`; the report title reads `config.brand`.

## Architecture & data flow

Filesystem is the interface — every stage reads a file and writes a new file, nothing passed
in memory across stages. Each stage is independently re-runnable.

```
collect    ─►  data/raw/*.jsonl
normalize  ─►  data/processed/normalized.jsonl
dedup      ─►  data/processed/deduped.jsonl
sentiment  ─►  data/processed/scored.jsonl
report     ─►  reports/report.html
```

Wire format is **JSONL**, always written with `ensure_ascii=False` so Cyrillic stays
readable. Dedup is **additive** — records are annotated, never deleted (output count ==
input count).

### Project structure

```
media-monitor/
├── README.md
├── requirements.txt
├── config.yaml
├── .env.example
├── Makefile
├── data/{raw,processed}/
├── reports/report.html
├── eval/                  # gold_template.csv, gold.csv, agreement.json
├── monitor/
│   ├── __init__.py
│   ├── models.py          # Record dataclass + read_jsonl/write_jsonl
│   ├── config.py          # load + validate config.yaml → typed object
│   ├── collect_rss.py
│   ├── collect_telegram.py
│   ├── normalize.py
│   ├── dedup.py
│   ├── sentiment.py       # SentimentBackend interface + local/llm impls
│   ├── report.py
│   ├── tune_threshold.py  # helper for justifying similarity_threshold
│   └── cli.py
└── tests/
```

## Data contract (unified schema)

Defined once in `monitor/models.py` as the `Record` dataclass. Fields are added as the
pipeline progresses; earlier fields are never dropped.

| field | type | set by | notes |
|---|---|---|---|
| `id` | str | normalize | stable hash of `platform + url + text` |
| `source_type` | str | collect | `news` \| `telegram` |
| `source_name` | str | collect | e.g. `pravda.com.ua`, `@novaposhta` |
| `platform` | str | collect | `rss` \| `telegram` |
| `published_at` | str | normalize | UTC ISO-8601 |
| `author_or_channel` | str | collect | article author or channel handle |
| `title` | str | collect | may be empty for Telegram |
| `text` | str | collect | full body/post text (**never mutated after this**) |
| `url` | str | collect | canonical link |
| `lang` | str | normalize | `uk` \| `ru` \| other (langdetect) |
| `collected_at` | str | collect | UTC ISO-8601 fetch timestamp |
| `raw` | object | collect | original source payload |
| `cluster_id` | str | dedup | shared by all copies of one story |
| `is_representative` | bool | dedup | exactly one True per cluster |
| `cluster_size` | int | dedup | number of records in the cluster |
| `sentiment` | str | sentiment | `positive` \| `neutral` \| `negative` |
| `sentiment_score` | float? | sentiment | optional confidence |
| `sentiment_model` | str | sentiment | which backend produced the label |

## Module design

### M0 — Scaffold, config, data model
Directory structure, `requirements.txt`, `.env.example`, `git init`. `models.py` with the
`Record` dataclass and JSONL helpers (`ensure_ascii=False`). `config.py` loads/validates
`config.yaml` into a typed object with required-key checks.

**Acceptance:** `load_config()` prints a valid config; JSONL round-trip preserves records and
Cyrillic exactly.

### M1 — Collectors (Stage 1: raw)
- **RSS** (`feedparser`): iterate `config.rss.feeds`; keep entries whose title/summary match
  `config.keywords` and fall within `since_days`; dump native fields + `collected_at`,
  `source_name`, `source_type=news`, `platform=rss` to `data/raw/rss_<date>.jsonl`.
- **Telegram** (`requests` + `bs4` on `https://t.me/s/<channel>`): parse
  `.tgme_widget_message` blocks (post text, timestamp, channel, message URL). **Paginate
  backwards** via `?before=<message_id>` until past the `since_days` window. Set a
  User-Agent, rate-limit between requests, **cache raw HTML to disk** so re-runs don't re-hit
  the network. Write to `data/raw/telegram_<channel>_<date>.jsonl`.
- **Volume expectation:** general news feeds contribute few brand-specific hits; most of the
  100–200 mentions come from Telegram. If live collection is thin at this checkpoint, add
  brand-adjacent public Telegram channels rather than loosen the keyword filter; report
  actual counts.

**Acceptance:** both collectors produce `data/raw/*.jsonl` totalling ~100–200 items across ≥7
days; raw files keep native shape; re-runs use cache; manual spot-check of one file per source.

### M2 — Normalize (Stage 2)
Read all `data/raw/*.jsonl`; map native → schema fields; convert all timestamps to **UTC
ISO-8601**; assign stable content-hash `id`; detect `lang` (uk/ru/other via langdetect);
preserve original payload under `raw`. Output `data/processed/normalized.jsonl`.

**Acceptance:** every record validates against the dataclass; `published_at` uniformly UTC
ISO-8601; same input → same `id`; an RSS and a Telegram record are structurally identical.

### M3 — Deduplication (Stage 3, graded)
Build a **comparison-only** normalized text (lowercase, strip URLs/emoji/punctuation/
whitespace + common site boilerplate) — the stored `text` is never mutated. Passes:
1. **Exact** — canonical-URL match (drop `utm_*`, fragments, trailing slash) or SHA-256 of
   normalized text.
2. **Near-dup** — TF-IDF vectorize → cosine similarity; pairs ≥ `similarity_threshold` are
   "same story."
3. **Cluster** — union-find / connected components so A≈B≈C group together.

Annotate each record with `cluster_id`, `is_representative` (earliest `published_at` wins,
tiebreak longest text), `cluster_size`.

**Multi-source rule:** *within* a source type, dedup aggressively and merge into one cluster.
*Across* source types (news article vs. Telegram post about it), **share the same
`cluster_id` but flag the pair as `linked`, not merged** — each platform stays its own
mention. A guard enforces that cross-`source_type` pairs are never both collapsed.

**Chaining guard:** a candidate joins a cluster only if it also clears the threshold against
the cluster **representative** (not just a transitive neighbor), capping A→B→C→D drift.
Residual risk documented in the README.

**Helper:** `tune_threshold.py` prints borderline pairs around the threshold so the 0.8 value
is justified with real examples.

**Acceptance:** output count == input count; exactly one `is_representative=True` per cluster;
a known reprint collapses to `cluster_size > 1`; two independent articles about the same event
stay in separate clusters; cross-source pairs share a `cluster_id` without both being dropped;
README explains near-dup definition, threshold, and multi-source policy with concrete examples.

### M4 — Sentiment + evaluation (Stage 4)
Interface `SentimentBackend` with `classify(text, lang) -> (label, score)`. Two swappable
implementations selected by `config.sentiment.backend` with no code edits:
- **Local (default)** — HuggingFace multilingual model. Primary choice:
  `cardiffnlp/twitter-xlm-roberta-base-sentiment` (XLM-R, native 3-class
  positive/neutral/negative, covers uk/ru, tweet-trained → fits short Telegram posts).
  Verified to load and behave sensibly on uk/ru during implementation; if it disappoints, swap
  to another multilingual/Ukrainian model and note the substitution. English-only models are
  explicitly excluded (they silently fail on uk/ru).
- **LLM** — fixed 3-label prompt, key from `.env`; selectable but not the default.

Each record gains `sentiment`, optional `sentiment_score`, `sentiment_model`. Output
`data/processed/scored.jsonl`.

**Evaluation (mandatory):** generate `eval/gold_template.csv` (id + text + blank label) from
real data → **user hand-labels ~30** into `eval/gold.csv` → tool computes **agreement %**,
**Cohen's kappa**, and a **3×3 confusion matrix** into `eval/agreement.json` for the report.

**Acceptance:** every record has a valid label; `eval/` holds 30 gold labels + computed
agreement report; backend switchable via config.

### M5 — Report (Stage 5)
`report.py` (`jinja2` + `pandas`) reads `scored.jsonl` and produces standalone
`reports/report.html` — inline CSS + inline SVG/CSS-bar charts, **no external CDN** required to
view. Read-only, no data mutation. Sections:
- Mentions by day (raw volume).
- Mentions by source.
- **Sentiment distribution computed per cluster** (one story = one vote) so reprints don't
  skew it, shown alongside raw volume; the report states this explicitly.
- **Total mentions vs. unique stories** (cluster count) side by side.
- **Top-5 clusters** ranked by `cluster_size`.
- Brief note on the sentiment eval agreement number.

**Acceptance:** renders standalone; per-cluster sentiment stated explicitly; both totals shown;
top-5 reflects actual highest-spread clusters.

### M6 — Orchestration (CLI)
`monitor/cli.py` chains collect → normalize → dedup → sentiment → report, and supports running
a single stage (`python -m monitor.cli dedup`) since files persist between stages. `Makefile`
with `make run` (= `python -m monitor.cli all`).

**Acceptance:** fresh checkout + `pip install -r requirements.txt` + `make run` produces
`reports/report.html` from scratch; any single stage re-runs against existing intermediate
files.

### M7 — README (graded deliverable)
Sections: How to run; Schema design rationale; Dedup solution (near-dup definition, threshold
justification, multi-source policy, chaining limitation); Sentiment (backend used, eval
results — agreement % + kappa); **AI usage** (exactly how AI assistants were used and what was
fixed/verified by hand); Limitations & "what I'd do next."

**Acceptance:** every bullet present and specific.

## Testing strategy

`pytest` unit tests per module against small fixtures:
- JSONL round-trip preserving Cyrillic (models).
- Config validation: missing/malformed keys rejected (config).
- URL canonicalization; text-hash exact match (dedup).
- Dedup tiers: reprint collapses; two independent articles stay separate; cross-source pair
  linked-not-merged; one representative per cluster; count preserved.
- Normalize determinism (same input → same `id`) and UTC conversion.
- `SentimentBackend` interface contract (both backends return a valid label triple).

## Error handling

- Collectors: per-feed / per-channel try/except so one bad source doesn't abort the run;
  network failures fall back to cache where available; rate-limit + User-Agent to be a good
  citizen.
- Config: fail fast with a clear message on missing/invalid keys.
- Sentiment: LLM backend guards on missing `.env` key with an actionable error; local backend
  degrades gracefully (records the model used).

## Non-goals (future work, stated in README)

Persistent DB (SQLite) instead of JSONL; MinHash + LSH for near-dup at scale; embedding-based
**event** clustering; engagement/reach weighting beyond cluster size.

## Build order

M0 → M1 → M2 → M3 → M4 → M5 → M6 → M7. Verify each module's Acceptance before starting the
next; because handoff is file-based, intermediate JSONL can always be inspected to confirm a
stage did its job.
