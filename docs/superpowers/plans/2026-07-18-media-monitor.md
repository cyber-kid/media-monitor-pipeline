# Mini Media-Monitoring Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an end-to-end media-monitoring pipeline that collects ~100–200 mentions of a configurable brand from news RSS + Telegram over ~7 days, then normalizes → dedups → scores sentiment → emits a standalone HTML report.

**Architecture:** Five file-to-file stages joined by the filesystem (JSONL). Each stage reads a file and writes a new file, so every stage is independently re-runnable and debuggable. A unified `Record` dataclass is the schema every post-normalize stage speaks. Everything brand-, source-, and threshold-specific lives in `config.yaml`.

**Tech Stack:** Python 3.11+, `feedparser`, `requests`, `beautifulsoup4`, `scikit-learn`, `pandas`, `jinja2`, `PyYAML`, `langdetect`, `transformers`+`torch` (local sentiment), `python-dotenv` + an LLM client (optional LLM backend), `pytest`.

## Global Constraints

- Python **3.11+**. (Dev machine has 3.12; code must not use 3.13-only syntax.)
- **File-based handoff only** — no stage passes data to another in memory. Each stage reads a file, writes a new file.
- **Wire format is JSONL**, always written with `ensure_ascii=False` (Cyrillic must stay human-readable in the files).
- **Dedup is additive** — never delete a record; only annotate. `deduped.jsonl` count MUST equal `normalized.jsonl` count.
- **Config-driven** — no hardcoded feed URL, Telegram channel, brand string, keyword, or threshold in any module. All come from `config.yaml`.
- **Good scraping citizen** — set a `User-Agent`, rate-limit between requests, cache raw HTML responses to disk so re-runs don't re-hit the network.
- **`text` is immutable after collect** — dedup/sentiment build separate comparison strings; they never mutate the stored `text`.
- Default sentiment backend is **`local`** (offline). The **`llm`** backend must exist and be selectable via `config.sentiment.backend` with no code edits.
- Brand default is **"Нова пошта"** — a config value, not a constant.

---

## File Structure

| File | Responsibility |
|---|---|
| `requirements.txt` | Pinned dependencies |
| `config.yaml` | Single source of truth: brand, keywords, feeds, channels, thresholds, backend |
| `.env.example` | `LLM_API_KEY=` placeholder for the optional LLM backend |
| `Makefile` | `make run`, `make test`, `make install` |
| `monitor/models.py` | `Record` dataclass + JSONL read/write helpers |
| `monitor/config.py` | Load + validate `config.yaml` → typed `Config` object |
| `monitor/collect_rss.py` | RSS collector → `data/raw/rss_<date>.jsonl` |
| `monitor/collect_telegram.py` | Telegram web-preview collector (paginated, cached) → `data/raw/telegram_<channel>_<date>.jsonl` |
| `monitor/normalize.py` | Raw dicts → unified `Record` → `data/processed/normalized.jsonl` |
| `monitor/textnorm.py` | Comparison-text + canonical-URL + text-hash helpers (shared by dedup) |
| `monitor/dedup.py` | Exact + near-dup clustering, annotation → `data/processed/deduped.jsonl` |
| `monitor/tune_threshold.py` | Prints borderline similarity pairs to justify the threshold |
| `monitor/sentiment.py` | `SentimentBackend` interface + `local` + `llm` backends → `data/processed/scored.jsonl` |
| `monitor/evaluate.py` | Gold-template generation + agreement/kappa/confusion → `eval/agreement.json` |
| `monitor/report.py` | `scored.jsonl` → standalone `reports/report.html` |
| `monitor/cli.py` | Orchestrates stages; runs one stage or `all` |
| `tests/*` | One test module per component |

---

## Task 1: Scaffold, config, and data model (M0)

**Files:**
- Create: `requirements.txt`, `config.yaml`, `.env.example`, `monitor/__init__.py`, `monitor/models.py`, `monitor/config.py`
- Test: `tests/test_models.py`, `tests/test_config.py`

**Interfaces:**
- Produces:
  - `monitor/models.py`: `@dataclass Record` with all schema fields; `write_jsonl(path: str, rows: Iterable[Record | dict]) -> None`; `read_jsonl(path: str) -> list[dict]`; `read_records(path: str) -> list[Record]`.
  - `monitor/config.py`: `Config` dataclass (`brand: str`, `keywords: list[str]`, `since_days: int`, `rss_feeds: list[str]`, `telegram_channels: list[str]`, `similarity_threshold: float`, `sentiment_backend: str`); `load_config(path: str = "config.yaml") -> Config`.

- [ ] **Step 1: Create `requirements.txt`**

```
feedparser==6.0.11
requests==2.32.3
beautifulsoup4==4.12.3
scikit-learn==1.5.2
pandas==2.2.3
jinja2==3.1.4
PyYAML==6.0.2
langdetect==1.0.9
transformers==4.44.2
torch==2.4.1
python-dotenv==1.0.1
pytest==8.3.3
```

- [ ] **Step 2: Create `config.yaml`**

```yaml
brand: "Нова пошта"
keywords: ["Нова пошта", "Nova Poshta", "новапошта", "НП", "Нової пошти", "Новою поштою"]
since_days: 7

rss:
  feeds:
    - "https://www.pravda.com.ua/rss/"
    - "https://www.epravda.com.ua/rss/"
    - "https://nv.ua/ukr/rss/all.xml"
    - "https://tsn.ua/rss"
    - "https://www.unian.ua/rss"

telegram:
  channels:
    - "novaposhta"

dedup:
  similarity_threshold: 0.8

sentiment:
  backend: "local"
```

- [ ] **Step 3: Create `.env.example`**

```
# Only needed when sentiment.backend == "llm"
LLM_API_KEY=
```

- [ ] **Step 4: Create `monitor/__init__.py`** (empty file)

- [ ] **Step 5: Write the failing test for models** — `tests/test_models.py`

```python
from monitor.models import Record, write_jsonl, read_jsonl, read_records


def test_record_jsonl_roundtrip_preserves_cyrillic(tmp_path):
    path = tmp_path / "rec.jsonl"
    recs = [
        Record(source_type="news", source_name="pravda.com.ua", platform="rss",
               author_or_channel="Автор", title="Нова пошта відкрила", text="Текст українською",
               url="https://x.ua/a", collected_at="2026-07-18T00:00:00+00:00"),
        Record(source_type="telegram", source_name="@novaposhta", platform="telegram",
               author_or_channel="@novaposhta", title="", text="Пост №2 із НП",
               url="https://t.me/novaposhta/1", collected_at="2026-07-18T00:00:00+00:00"),
    ]
    write_jsonl(str(path), recs)
    # Raw file bytes keep Cyrillic (not \uXXXX escaped)
    assert "Нова пошта" in path.read_text(encoding="utf-8")
    back = read_records(str(path))
    assert back == recs


def test_write_jsonl_accepts_plain_dicts(tmp_path):
    path = tmp_path / "raw.jsonl"
    write_jsonl(str(path), [{"a": "б", "n": 1}])
    rows = read_jsonl(str(path))
    assert rows == [{"a": "б", "n": 1}]
```

- [ ] **Step 6: Run it to confirm it fails**

Run: `python -m pytest tests/test_models.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'monitor.models'`

- [ ] **Step 7: Implement `monitor/models.py`**

```python
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, is_dataclass, field
from typing import Iterable, Optional


@dataclass
class Record:
    # set by collect
    source_type: str = ""          # "news" | "telegram"
    source_name: str = ""          # e.g. "pravda.com.ua", "@novaposhta"
    platform: str = ""             # "rss" | "telegram"
    author_or_channel: str = ""
    title: str = ""
    text: str = ""                 # never mutated after collect
    url: str = ""
    collected_at: str = ""         # UTC ISO-8601
    raw: dict = field(default_factory=dict)
    # set by normalize
    id: str = ""
    published_at: str = ""         # UTC ISO-8601
    lang: str = ""                 # "uk" | "ru" | "other"
    # set by dedup
    cluster_id: str = ""
    is_representative: bool = False
    cluster_size: int = 0
    # set by sentiment
    sentiment: str = ""            # "positive" | "neutral" | "negative"
    sentiment_score: Optional[float] = None
    sentiment_model: str = ""


def write_jsonl(path: str, rows: Iterable) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            d = asdict(row) if is_dataclass(row) else row
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_records(path: str) -> list[Record]:
    return [Record(**d) for d in read_jsonl(path)]
```

- [ ] **Step 8: Run models test to confirm pass**

Run: `python -m pytest tests/test_models.py -v`
Expected: PASS (2 passed)

- [ ] **Step 9: Write the failing test for config** — `tests/test_config.py`

```python
import pytest
from monitor.config import load_config


def test_load_config_reads_defaults():
    cfg = load_config("config.yaml")
    assert cfg.brand == "Нова пошта"
    assert "Нова пошта" in cfg.keywords
    assert cfg.since_days == 7
    assert cfg.rss_feeds and all(u.startswith("http") for u in cfg.rss_feeds)
    assert cfg.telegram_channels == ["novaposhta"]
    assert 0.0 < cfg.similarity_threshold <= 1.0
    assert cfg.sentiment_backend in ("local", "llm")


def test_load_config_rejects_missing_key(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("brand: X\n", encoding="utf-8")
    with pytest.raises(ValueError) as e:
        load_config(str(bad))
    assert "keywords" in str(e.value)
```

- [ ] **Step 10: Run it to confirm it fails**

Run: `python -m pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'monitor.config'`

- [ ] **Step 11: Implement `monitor/config.py`**

```python
from __future__ import annotations

from dataclasses import dataclass
import yaml


@dataclass
class Config:
    brand: str
    keywords: list[str]
    since_days: int
    rss_feeds: list[str]
    telegram_channels: list[str]
    similarity_threshold: float
    sentiment_backend: str


def _require(d: dict, key: str):
    if key not in d or d[key] in (None, "", [], {}):
        raise ValueError(f"config: missing or empty required key: {key}")
    return d[key]


def load_config(path: str = "config.yaml") -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    brand = _require(raw, "brand")
    keywords = _require(raw, "keywords")
    since_days = _require(raw, "since_days")
    rss = _require(raw, "rss")
    telegram = _require(raw, "telegram")
    dedup = _require(raw, "dedup")
    sentiment = _require(raw, "sentiment")

    feeds = _require(rss, "feeds")
    channels = _require(telegram, "channels")
    threshold = _require(dedup, "similarity_threshold")
    backend = _require(sentiment, "backend")
    if backend not in ("local", "llm"):
        raise ValueError(f"config: sentiment.backend must be 'local' or 'llm', got {backend!r}")

    return Config(
        brand=str(brand),
        keywords=list(keywords),
        since_days=int(since_days),
        rss_feeds=list(feeds),
        telegram_channels=list(channels),
        similarity_threshold=float(threshold),
        sentiment_backend=str(backend),
    )
```

- [ ] **Step 12: Run config test to confirm pass**

Run: `python -m pytest tests/test_config.py -v`
Expected: PASS (2 passed)

- [ ] **Step 13: Verify the M0 acceptance one-liner**

Run: `python -c "from monitor.config import load_config; print(load_config())"`
Expected: prints a `Config(...)` line with brand `Нова пошта`.

- [ ] **Step 14: Commit**

```bash
git add requirements.txt config.yaml .env.example monitor/__init__.py monitor/models.py monitor/config.py tests/test_models.py tests/test_config.py
git commit -m "feat(m0): scaffold, config loader, and Record data model"
```

---

## Task 2: RSS collector (M1a)

**Files:**
- Create: `monitor/collect_rss.py`
- Test: `tests/test_collect_rss.py`

**Interfaces:**
- Consumes: `Config` (`brand`, `keywords`, `since_days`, `rss_feeds`), `write_jsonl`.
- Produces: `collect_rss(cfg: Config, out_dir: str = "data/raw", now: datetime | None = None) -> str` (writes `rss_<date>.jsonl`, returns the path); helpers `matches_keywords(text: str, keywords: list[str]) -> bool` and `entry_to_raw(entry, feed_url, now) -> dict`.

- [ ] **Step 1: Write the failing test** — `tests/test_collect_rss.py`

```python
from datetime import datetime, timezone
from monitor.collect_rss import matches_keywords, entry_to_raw


def test_matches_keywords_case_insensitive():
    kw = ["Нова пошта", "НП"]
    assert matches_keywords("Сьогодні нова ПОШТА оголосила", kw)
    assert matches_keywords("Коротко: НП розширює мережу", kw)
    assert not matches_keywords("Погода в Києві сонячна", kw)


def test_entry_to_raw_shapes_native_fields():
    now = datetime(2026, 7, 18, tzinfo=timezone.utc)

    class E(dict):
        __getattr__ = dict.get

    entry = E(title="Нова пошта", summary="s", link="https://pravda.com.ua/a?utm_source=x",
              published="Wed, 16 Jul 2026 10:00:00 +0300", author="Ред")
    raw = entry_to_raw(entry, "https://www.pravda.com.ua/rss/", now)
    assert raw["source_type"] == "news"
    assert raw["platform"] == "rss"
    assert raw["source_name"] == "pravda.com.ua"
    assert raw["url"].startswith("https://pravda.com.ua/a")
    assert raw["collected_at"] == "2026-07-18T00:00:00+00:00"
    assert raw["title"] == "Нова пошта"
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `python -m pytest tests/test_collect_rss.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'monitor.collect_rss'`

- [ ] **Step 3: Implement `monitor/collect_rss.py`**

```python
from __future__ import annotations

import os
from datetime import datetime, timezone
from urllib.parse import urlparse
from calendar import timegm

import feedparser

from monitor.config import Config
from monitor.models import write_jsonl


def matches_keywords(text: str, keywords: list[str]) -> bool:
    hay = (text or "").casefold()
    return any(k.casefold() in hay for k in keywords)


def _source_name(feed_url: str) -> str:
    return urlparse(feed_url).netloc.replace("www.", "")


def _entry_dt(entry) -> datetime | None:
    st = getattr(entry, "published_parsed", None) or getattr(entry, "updated_parsed", None)
    if st is None:
        return None
    return datetime.fromtimestamp(timegm(st), tz=timezone.utc)


def entry_to_raw(entry, feed_url: str, now: datetime) -> dict:
    published = _entry_dt(entry)
    return {
        "source_type": "news",
        "platform": "rss",
        "source_name": _source_name(feed_url),
        "author_or_channel": getattr(entry, "author", "") or "",
        "title": getattr(entry, "title", "") or "",
        "text": getattr(entry, "summary", "") or "",
        "url": getattr(entry, "link", "") or "",
        "published_raw": getattr(entry, "published", "") or getattr(entry, "updated", "") or "",
        "published_at_utc": published.isoformat() if published else "",
        "collected_at": now.isoformat(),
        "feed_url": feed_url,
    }


def collect_rss(cfg: Config, out_dir: str = "data/raw", now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    cutoff = now.timestamp() - cfg.since_days * 86400
    rows: list[dict] = []
    for feed_url in cfg.rss_feeds:
        try:
            parsed = feedparser.parse(feed_url)
        except Exception as exc:  # one bad feed must not abort the run
            print(f"[rss] WARN failed to parse {feed_url}: {exc}")
            continue
        for entry in parsed.entries:
            dt = _entry_dt(entry)
            if dt is not None and dt.timestamp() < cutoff:
                continue
            blob = f"{getattr(entry, 'title', '')} {getattr(entry, 'summary', '')}"
            if not matches_keywords(blob, cfg.keywords):
                continue
            rows.append(entry_to_raw(entry, feed_url, now))

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"rss_{now:%Y-%m-%d}.jsonl")
    write_jsonl(path, rows)
    print(f"[rss] wrote {len(rows)} entries -> {path}")
    return path
```

- [ ] **Step 4: Run the test to confirm pass**

Run: `python -m pytest tests/test_collect_rss.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add monitor/collect_rss.py tests/test_collect_rss.py
git commit -m "feat(m1): RSS collector with keyword + date filtering"
```

---

## Task 3: Telegram collector (M1b)

**Files:**
- Create: `monitor/collect_telegram.py`
- Test: `tests/test_collect_telegram.py`, `tests/fixtures/tg_page.html`

**Interfaces:**
- Consumes: `Config` (`telegram_channels`, `since_days`), `write_jsonl`.
- Produces: `parse_tg_page(html: str, channel: str) -> list[dict]`; `oldest_message_id(posts: list[dict]) -> int | None`; `collect_telegram(cfg: Config, out_dir="data/raw", cache_dir="cache/telegram", now=None) -> list[str]`.
- Each parsed post dict: `{source_type:"telegram", platform:"telegram", source_name:"@<channel>", author_or_channel:"@<channel>", title:"", text, url, message_id:int, published_at_utc, collected_at}`.

- [ ] **Step 1: Create the HTML fixture** — `tests/fixtures/tg_page.html`

```html
<div class="tgme_widget_message" data-post="novaposhta/1201">
  <div class="tgme_widget_message_text">Нова пошта запускає нову послугу №1201</div>
  <a class="tgme_widget_message_date" href="https://t.me/novaposhta/1201">
    <time datetime="2026-07-16T09:00:00+00:00"></time>
  </a>
</div>
<div class="tgme_widget_message" data-post="novaposhta/1202">
  <div class="tgme_widget_message_text">Оновлення тарифів НП №1202</div>
  <a class="tgme_widget_message_date" href="https://t.me/novaposhta/1202">
    <time datetime="2026-07-17T12:30:00+00:00"></time>
  </a>
</div>
```

- [ ] **Step 2: Write the failing test** — `tests/test_collect_telegram.py`

```python
from pathlib import Path
from monitor.collect_telegram import parse_tg_page, oldest_message_id

FIX = Path(__file__).parent / "fixtures" / "tg_page.html"


def test_parse_tg_page_extracts_posts():
    posts = parse_tg_page(FIX.read_text(encoding="utf-8"), "novaposhta")
    assert len(posts) == 2
    p = posts[0]
    assert p["source_type"] == "telegram"
    assert p["platform"] == "telegram"
    assert p["source_name"] == "@novaposhta"
    assert p["message_id"] == 1201
    assert p["url"] == "https://t.me/novaposhta/1201"
    assert p["published_at_utc"] == "2026-07-16T09:00:00+00:00"
    assert "Нова пошта" in p["text"]


def test_oldest_message_id():
    posts = parse_tg_page(FIX.read_text(encoding="utf-8"), "novaposhta")
    assert oldest_message_id(posts) == 1201
```

- [ ] **Step 3: Run it to confirm it fails**

Run: `python -m pytest tests/test_collect_telegram.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'monitor.collect_telegram'`

- [ ] **Step 4: Implement `monitor/collect_telegram.py`**

```python
from __future__ import annotations

import hashlib
import os
import time
from datetime import datetime, timezone

import requests
from bs4 import BeautifulSoup

from monitor.config import Config
from monitor.models import write_jsonl

USER_AGENT = "media-monitor/1.0 (+https://example.org; research)"
RATE_LIMIT_SECONDS = 1.5


def parse_tg_page(html: str, channel: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    posts: list[dict] = []
    for msg in soup.select(".tgme_widget_message"):
        data_post = msg.get("data-post", "")
        if "/" not in data_post:
            continue
        message_id = int(data_post.split("/")[-1])
        text_el = msg.select_one(".tgme_widget_message_text")
        text = text_el.get_text(" ", strip=True) if text_el else ""
        time_el = msg.select_one("time")
        published = time_el.get("datetime", "") if time_el else ""
        posts.append({
            "source_type": "telegram",
            "platform": "telegram",
            "source_name": f"@{channel}",
            "author_or_channel": f"@{channel}",
            "title": "",
            "text": text,
            "url": f"https://t.me/{channel}/{message_id}",
            "message_id": message_id,
            "published_at_utc": published,
            "collected_at": "",  # filled by collect_telegram
        })
    posts.sort(key=lambda p: p["message_id"])
    return posts


def oldest_message_id(posts: list[dict]) -> int | None:
    return min((p["message_id"] for p in posts), default=None)


def _cache_path(cache_dir: str, channel: str, before: int | None) -> str:
    key = f"{channel}_{before or 'latest'}"
    return os.path.join(cache_dir, hashlib.sha256(key.encode()).hexdigest() + ".html")


def _fetch_page(channel: str, before: int | None, cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = _cache_path(cache_dir, channel, before)
    if os.path.exists(cache_file):
        return open(cache_file, "r", encoding="utf-8").read()
    url = f"https://t.me/s/{channel}"
    params = {"before": before} if before else None
    resp = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=30)
    resp.raise_for_status()
    time.sleep(RATE_LIMIT_SECONDS)
    with open(cache_file, "w", encoding="utf-8") as f:
        f.write(resp.text)
    return resp.text


def collect_telegram(cfg: Config, out_dir: str = "data/raw",
                     cache_dir: str = "cache/telegram", now: datetime | None = None) -> list[str]:
    now = now or datetime.now(timezone.utc)
    cutoff = now.timestamp() - cfg.since_days * 86400
    written: list[str] = []
    os.makedirs(out_dir, exist_ok=True)

    for channel in cfg.telegram_channels:
        collected: dict[int, dict] = {}
        before: int | None = None
        for _ in range(50):  # hard page cap safety net
            try:
                html = _fetch_page(channel, before, cache_dir)
            except Exception as exc:
                print(f"[tg] WARN fetch failed {channel} before={before}: {exc}")
                break
            posts = parse_tg_page(html, channel)
            if not posts:
                break
            for p in posts:
                p["collected_at"] = now.isoformat()
                collected[p["message_id"]] = p
            oldest = oldest_message_id(posts)
            oldest_post = collected[oldest]
            # stop once the oldest post on the page is past the window
            if oldest_post["published_at_utc"]:
                dt = datetime.fromisoformat(oldest_post["published_at_utc"])
                if dt.timestamp() < cutoff:
                    break
            if before is not None and oldest >= before:
                break  # no progress -> stop
            before = oldest

        rows = [p for p in collected.values()
                if not p["published_at_utc"]
                or datetime.fromisoformat(p["published_at_utc"]).timestamp() >= cutoff]
        rows.sort(key=lambda p: p["message_id"])
        path = os.path.join(out_dir, f"telegram_{channel}_{now:%Y-%m-%d}.jsonl")
        write_jsonl(path, rows)
        written.append(path)
        print(f"[tg] {channel}: wrote {len(rows)} posts -> {path}")
    return written
```

- [ ] **Step 5: Run the test to confirm pass**

Run: `python -m pytest tests/test_collect_telegram.py -v`
Expected: PASS (2 passed)

- [ ] **Step 6: Commit**

```bash
git add monitor/collect_telegram.py tests/test_collect_telegram.py tests/fixtures/tg_page.html
git commit -m "feat(m1): Telegram web-preview collector with pagination and disk cache"
```

- [ ] **Step 7: Live-collection checkpoint (manual, network required)**

Run: `python -c "from monitor.config import load_config; from monitor.collect_rss import collect_rss; from monitor.collect_telegram import collect_telegram; c=load_config(); collect_rss(c); collect_telegram(c)"`
Expected: `data/raw/*.jsonl` files appear. Count total lines: `wc -l data/raw/*.jsonl`.
- If total is far below ~100, add 1–2 brand-adjacent public Telegram channels to `config.yaml` (do NOT loosen keywords) and re-run. The cache means already-fetched pages won't re-hit the network.
- Record the final counts; they feed the README. Open one RSS and one Telegram file and eyeball text + timestamps.

---

## Task 4: Normalize (M2)

**Files:**
- Create: `monitor/normalize.py`
- Test: `tests/test_normalize.py`

**Interfaces:**
- Consumes: raw dicts from `data/raw/*.jsonl` (both shapes from Tasks 2–3), `Record`, `write_jsonl`, `read_jsonl`.
- Produces: `stable_id(platform, url, text) -> str`; `detect_lang(text) -> str`; `raw_to_record(raw: dict) -> Record`; `normalize(raw_dir="data/raw", out_path="data/processed/normalized.jsonl") -> str`.

- [ ] **Step 1: Write the failing test** — `tests/test_normalize.py`

```python
from monitor.normalize import stable_id, detect_lang, raw_to_record


def test_stable_id_is_deterministic():
    a = stable_id("rss", "https://x.ua/a", "текст")
    b = stable_id("rss", "https://x.ua/a", "текст")
    c = stable_id("rss", "https://x.ua/a", "інший")
    assert a == b and a != c and len(a) == 16


def test_detect_lang_uk_vs_other():
    assert detect_lang("Нова пошта відкрила нове відділення у Львові сьогодні") == "uk"
    assert detect_lang("hello world this is english text here") == "other"


def test_raw_to_record_unifies_rss_and_telegram():
    rss = {"source_type": "news", "platform": "rss", "source_name": "pravda.com.ua",
           "author_or_channel": "Ред", "title": "Нова пошта", "text": "довгий текст про НП",
           "url": "https://pravda.com.ua/a?utm_source=x#frag",
           "published_at_utc": "2026-07-16T07:00:00+00:00", "collected_at": "2026-07-18T00:00:00+00:00"}
    tg = {"source_type": "telegram", "platform": "telegram", "source_name": "@novaposhta",
          "author_or_channel": "@novaposhta", "title": "", "text": "пост про НП",
          "url": "https://t.me/novaposhta/1", "message_id": 1,
          "published_at_utc": "2026-07-16T09:00:00+00:00", "collected_at": "2026-07-18T00:00:00+00:00"}
    r1, r2 = raw_to_record(rss), raw_to_record(tg)
    assert r1.published_at == "2026-07-16T07:00:00+00:00"
    assert r1.id and r2.id and r1.id != r2.id
    assert r1.lang in ("uk", "ru", "other") and r2.lang in ("uk", "ru", "other")
    # structurally identical field sets
    assert set(vars(r1).keys()) == set(vars(r2).keys())
    assert r1.raw["url"].endswith("#frag")  # original payload preserved
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `python -m pytest tests/test_normalize.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'monitor.normalize'`

- [ ] **Step 3: Implement `monitor/normalize.py`**

```python
from __future__ import annotations

import glob
import hashlib
import os
from datetime import datetime, timezone

from langdetect import detect, DetectorFactory, LangDetectException

from monitor.models import Record, read_jsonl, write_jsonl

DetectorFactory.seed = 0  # deterministic langdetect


def stable_id(platform: str, url: str, text: str) -> str:
    h = hashlib.sha256(f"{platform}|{url}|{text}".encode("utf-8")).hexdigest()
    return h[:16]


def detect_lang(text: str) -> str:
    try:
        code = detect(text or "")
    except LangDetectException:
        return "other"
    return code if code in ("uk", "ru") else "other"


def _to_utc_iso(value: str) -> str:
    if not value:
        return ""
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def raw_to_record(raw: dict) -> Record:
    url = raw.get("url", "")
    text = raw.get("text", "")
    platform = raw.get("platform", "")
    return Record(
        source_type=raw.get("source_type", ""),
        source_name=raw.get("source_name", ""),
        platform=platform,
        author_or_channel=raw.get("author_or_channel", ""),
        title=raw.get("title", ""),
        text=text,
        url=url,
        collected_at=raw.get("collected_at", ""),
        raw=raw,
        id=stable_id(platform, url, text),
        published_at=_to_utc_iso(raw.get("published_at_utc", "")),
        lang=detect_lang(f"{raw.get('title','')} {text}"),
    )


def normalize(raw_dir: str = "data/raw",
              out_path: str = "data/processed/normalized.jsonl") -> str:
    records: list[Record] = []
    for path in sorted(glob.glob(os.path.join(raw_dir, "*.jsonl"))):
        for raw in read_jsonl(path):
            records.append(raw_to_record(raw))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    write_jsonl(out_path, records)
    print(f"[normalize] wrote {len(records)} records -> {out_path}")
    return out_path
```

- [ ] **Step 4: Run the test to confirm pass**

Run: `python -m pytest tests/test_normalize.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add monitor/normalize.py tests/test_normalize.py
git commit -m "feat(m2): normalize raw dumps to unified Record schema"
```

---

## Task 5: Dedup text helpers — compare-text, canonical URL, exact pass (M3a)

**Files:**
- Create: `monitor/textnorm.py`
- Test: `tests/test_textnorm.py`

**Interfaces:**
- Produces: `canonical_url(url: str) -> str`; `comparison_text(text: str) -> str`; `text_hash(text: str) -> str`; `exact_pairs(records: list[Record]) -> list[tuple[int, int]]` (index pairs that are exact dups: same canonical URL or same comparison-text hash).

- [ ] **Step 1: Write the failing test** — `tests/test_textnorm.py`

```python
from monitor.models import Record
from monitor.textnorm import canonical_url, comparison_text, text_hash, exact_pairs


def test_canonical_url_strips_utm_fragment_slash():
    a = canonical_url("https://x.ua/news/a/?utm_source=fb&id=7#top")
    b = canonical_url("https://x.ua/news/a?id=7")
    assert a == b


def test_comparison_text_lowercases_and_strips_noise():
    out = comparison_text("Нова ПОШТА!!! 🚚 https://t.me/x  Читайте також: підпишись")
    assert "🚚" not in out and "https" not in out
    assert out == out.lower()
    assert "нова пошта" in out


def test_exact_pairs_by_url_and_hash():
    recs = [
        Record(url="https://x.ua/a?utm_source=fb", text="Нова пошта відкрила відділення"),
        Record(url="https://x.ua/a", text="інший зовсім текст тут"),          # same URL as [0]
        Record(url="https://y.ua/b", text="Нова пошта  відкрила  відділення"),  # same text as [0]
        Record(url="https://z.ua/c", text="геть інша новина про щось"),
    ]
    pairs = exact_pairs(recs)
    assert (0, 1) in pairs   # url match
    assert (0, 2) in pairs   # text-hash match
    assert (0, 3) not in pairs and (2, 3) not in pairs
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `python -m pytest tests/test_textnorm.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'monitor.textnorm'`

- [ ] **Step 3: Implement `monitor/textnorm.py`**

```python
from __future__ import annotations

import hashlib
import re
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode

from monitor.models import Record

_URL_RE = re.compile(r"https?://\S+")
_EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]")
_NONWORD_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")
_BOILERPLATE = ["читайте також", "підпишись", "підписуйтесь", "джерело", "читати далі", "реклама"]


def canonical_url(url: str) -> str:
    if not url:
        return ""
    p = urlparse(url)
    query = [(k, v) for k, v in parse_qsl(p.query) if not k.lower().startswith("utm_")]
    path = p.path.rstrip("/")
    return urlunparse((p.scheme, p.netloc.lower(), path, "", urlencode(query), ""))


def comparison_text(text: str) -> str:
    t = (text or "").lower()
    t = _URL_RE.sub(" ", t)
    t = _EMOJI_RE.sub(" ", t)
    for phrase in _BOILERPLATE:
        t = t.replace(phrase, " ")
    t = _NONWORD_RE.sub(" ", t)
    t = _WS_RE.sub(" ", t).strip()
    return t


def text_hash(text: str) -> str:
    return hashlib.sha256(comparison_text(text).encode("utf-8")).hexdigest()


def exact_pairs(records: list[Record]) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    by_url: dict[str, list[int]] = {}
    by_hash: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        cu = canonical_url(r.url)
        if cu:
            by_url.setdefault(cu, []).append(i)
        by_hash.setdefault(text_hash(r.text), []).append(i)
    for group in list(by_url.values()) + list(by_hash.values()):
        for a in range(len(group)):
            for b in range(a + 1, len(group)):
                pairs.append((group[a], group[b]))
    return sorted(set(pairs))
```

- [ ] **Step 4: Run the test to confirm pass**

Run: `python -m pytest tests/test_textnorm.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add monitor/textnorm.py tests/test_textnorm.py
git commit -m "feat(m3): comparison-text, canonical-URL, and exact-dup helpers"
```

---

## Task 6: Dedup clustering + multi-source policy (M3b)

**Files:**
- Create: `monitor/dedup.py`, `monitor/tune_threshold.py`
- Test: `tests/test_dedup.py`

**Interfaces:**
- Consumes: `Record`, `read_records`, `write_jsonl`, `Config`, and from `textnorm`: `comparison_text`, `exact_pairs`.
- Produces:
  - `near_dup_pairs(records, threshold) -> list[tuple[int,int]]` — TF-IDF cosine pairs ≥ threshold.
  - `cluster(records, threshold) -> list[Record]` — annotates `cluster_id`, `is_representative`, `cluster_size`; applies the chaining guard; returns a NEW list, same length/order, `text` untouched.
  - `cluster_link_type(records_in_cluster: list[Record]) -> str` — `"single" | "merged" | "linked"`.
  - `dedup(cfg, in_path="data/processed/normalized.jsonl", out_path="data/processed/deduped.jsonl") -> str`.

Design notes the implementer must honor:
- One union-find over BOTH exact and near-dup pairs, across source types → similar cross-source items share a `cluster_id` (the "link"). Nothing is deleted (additive).
- **Chaining guard:** after components form, a member stays in its cluster only if its cosine similarity to the cluster **representative** ≥ threshold; failing members split into their own singleton cluster. This caps A→B→C→D drift.
- Representative = earliest `published_at`; tiebreak longest `text`.
- `cluster_link_type`: `single` (size 1), `linked` (>1 record spanning ≥2 source types), `merged` (>1 record all one source type). This is the observable "linked vs merged" flag; the report and README use it.

- [ ] **Step 1: Write the failing test** — `tests/test_dedup.py`

```python
from monitor.config import Config
from monitor.models import Record
from monitor.dedup import cluster, cluster_link_type

CFG_T = 0.5


def _r(**kw):
    base = dict(source_type="news", platform="rss", published_at="2026-07-16T07:00:00+00:00")
    base.update(kw)
    return Record(**base)


def test_reprint_collapses_into_one_cluster():
    recs = [
        _r(text="Нова пошта відкрила нове відділення у Львові цього тижня", url="https://a.ua/1",
           published_at="2026-07-16T07:00:00+00:00"),
        _r(text="Нова пошта відкрила нове відділення у Львові цього тижня.", url="https://b.ua/1",
           published_at="2026-07-16T09:00:00+00:00"),
    ]
    out = cluster(recs, CFG_T)
    assert out[0].cluster_id == out[1].cluster_id
    assert out[0].cluster_size == 2 and out[1].cluster_size == 2
    assert sum(r.is_representative for r in out) == 1
    assert out[0].is_representative  # earliest published wins


def test_independent_articles_same_event_stay_separate():
    recs = [
        _r(text="Нова пошта відкрила відділення у Львові", url="https://a.ua/1"),
        _r(text="Укрпошта підвищила зарплати працівникам столиці", url="https://b.ua/2"),
    ]
    out = cluster(recs, 0.8)
    assert out[0].cluster_id != out[1].cluster_id
    assert out[0].cluster_size == 1 and out[1].cluster_size == 1


def test_cross_source_pair_is_linked_not_merged():
    recs = [
        _r(source_type="news", platform="rss",
           text="Нова пошта відкрила нове відділення у Львові цього тижня", url="https://a.ua/1"),
        _r(source_type="telegram", platform="telegram",
           text="Нова пошта відкрила нове відділення у Львові цього тижня", url="https://t.me/x/1"),
    ]
    out = cluster(recs, CFG_T)
    assert out[0].cluster_id == out[1].cluster_id            # shared cluster_id
    assert len(out) == 2                                     # both present, none dropped
    assert cluster_link_type(out) == "linked"


def test_two_same_source_dups_are_merged():
    recs = [
        _r(source_type="news", text="Нова пошта відкрила відділення у Львові цього тижня", url="https://a.ua/1"),
        _r(source_type="news", text="Нова пошта відкрила відділення у Львові цього тижня", url="https://b.ua/2"),
    ]
    out = cluster(recs, CFG_T)
    assert cluster_link_type(out) == "merged"


def test_output_count_equals_input_count():
    recs = [_r(text=f"унікальний текст номер {i} про щось інше", url=f"https://a.ua/{i}") for i in range(5)]
    out = cluster(recs, 0.8)
    assert len(out) == len(recs)
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `python -m pytest tests/test_dedup.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'monitor.dedup'`

- [ ] **Step 3: Implement `monitor/dedup.py`**

```python
from __future__ import annotations

import os
from dataclasses import replace

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from monitor.config import Config
from monitor.models import Record, read_records, write_jsonl
from monitor.textnorm import comparison_text, exact_pairs


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def _tfidf_matrix(records: list[Record]):
    texts = [comparison_text(r.text) for r in records]
    vec = TfidfVectorizer()
    return vec.fit_transform(texts)


def near_dup_pairs(records: list[Record], threshold: float) -> list[tuple[int, int]]:
    if len(records) < 2:
        return []
    matrix = _tfidf_matrix(records)
    sims = cosine_similarity(matrix)
    pairs: list[tuple[int, int]] = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if sims[i, j] >= threshold:
                pairs.append((i, j))
    return pairs


def _representative_index(records: list[Record], idxs: list[int]) -> int:
    return sorted(idxs, key=lambda i: (records[i].published_at, -len(records[i].text)))[0]


def cluster(records: list[Record], threshold: float) -> list[Record]:
    n = len(records)
    out = [replace(r) for r in records]  # copy; never mutate input or text
    if n == 0:
        return out

    uf = _UnionFind(n)
    for a, b in exact_pairs(records):
        uf.union(a, b)
    matrix = _tfidf_matrix(records) if n > 1 else None
    sims = cosine_similarity(matrix) if matrix is not None else None
    if sims is not None:
        for i in range(n):
            for j in range(i + 1, n):
                if sims[i, j] >= threshold:
                    uf.union(i, j)

    # gather components
    comps: dict[int, list[int]] = {}
    for i in range(n):
        comps.setdefault(uf.find(i), []).append(i)

    # chaining guard: keep only members similar to the component representative
    final_clusters: list[list[int]] = []
    for members in comps.values():
        if len(members) == 1:
            final_clusters.append(members)
            continue
        rep = _representative_index(records, members)
        kept, dropped = [rep], []
        for m in members:
            if m == rep:
                continue
            exact = (min(m, rep), max(m, rep)) in set(exact_pairs(records))
            if exact or (sims is not None and sims[m, rep] >= threshold):
                kept.append(m)
            else:
                dropped.append(m)
        final_clusters.append(kept)
        for d in dropped:
            final_clusters.append([d])

    for cnum, members in enumerate(sorted(final_clusters, key=min)):
        rep = _representative_index(records, members)
        cid = f"c{cnum:04d}"
        for m in members:
            out[m].cluster_id = cid
            out[m].cluster_size = len(members)
            out[m].is_representative = (m == rep)
    return out


def cluster_link_type(records_in_cluster: list[Record]) -> str:
    if len(records_in_cluster) == 1:
        return "single"
    source_types = {r.source_type for r in records_in_cluster}
    return "linked" if len(source_types) > 1 else "merged"


def dedup(cfg: Config, in_path: str = "data/processed/normalized.jsonl",
          out_path: str = "data/processed/deduped.jsonl") -> str:
    records = read_records(in_path)
    annotated = cluster(records, cfg.similarity_threshold)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    write_jsonl(out_path, annotated)
    n_clusters = len({r.cluster_id for r in annotated})
    print(f"[dedup] {len(annotated)} records -> {n_clusters} clusters -> {out_path}")
    return out_path
```

- [ ] **Step 4: Run the test to confirm pass**

Run: `python -m pytest tests/test_dedup.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Implement `monitor/tune_threshold.py`**

```python
"""Print borderline near-dup pairs around the configured threshold to justify it."""
from __future__ import annotations

from monitor.config import load_config
from monitor.models import read_records
from monitor.dedup import _tfidf_matrix
from sklearn.metrics.pairwise import cosine_similarity


def main(in_path: str = "data/processed/normalized.jsonl", window: float = 0.15) -> None:
    cfg = load_config()
    records = read_records(in_path)
    if len(records) < 2:
        print("not enough records")
        return
    sims = cosine_similarity(_tfidf_matrix(records))
    t = cfg.similarity_threshold
    rows = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            s = sims[i, j]
            if t - window <= s <= t + window:
                rows.append((s, i, j))
    rows.sort(reverse=True)
    print(f"threshold={t}  borderline pairs (±{window}):")
    for s, i, j in rows[:40]:
        print(f"\n  sim={s:.3f}  [{records[i].source_type}] {records[i].text[:80]!r}")
        print(f"            [{records[j].source_type}] {records[j].text[:80]!r}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Commit**

```bash
git add monitor/dedup.py monitor/tune_threshold.py tests/test_dedup.py
git commit -m "feat(m3): near-dup clustering, chaining guard, multi-source link policy"
```

---

## Task 7: Sentiment interface + local + LLM backends (M4a)

**Files:**
- Create: `monitor/sentiment.py`
- Test: `tests/test_sentiment.py`

**Interfaces:**
- Consumes: `Config` (`sentiment_backend`), `Record`, `read_records`, `write_jsonl`.
- Produces:
  - `class SentimentBackend` with `name: str` and `classify(text: str, lang: str) -> tuple[str, float | None]` returning a label in `{"positive","neutral","negative"}`.
  - `LocalBackend` (HF `cardiffnlp/twitter-xlm-roberta-base-sentiment`, lazy-loaded), `LLMBackend` (reads `LLM_API_KEY`).
  - `get_backend(cfg: Config) -> SentimentBackend`.
  - `score(cfg, in_path="data/processed/deduped.jsonl", out_path="data/processed/scored.jsonl", backend=None) -> str`.

- [ ] **Step 1: Write the failing test** — `tests/test_sentiment.py`

```python
from monitor.config import Config
from monitor.models import Record
from monitor.sentiment import SentimentBackend, score

CFG = Config(brand="B", keywords=["k"], since_days=7, rss_feeds=["u"],
             telegram_channels=["c"], similarity_threshold=0.8, sentiment_backend="local")


class FakeBackend(SentimentBackend):
    name = "fake-v1"

    def classify(self, text, lang):
        return ("negative" if "погано" in text else "neutral", 0.9)


def test_score_annotates_every_record(tmp_path):
    from monitor.models import write_jsonl
    in_path = tmp_path / "deduped.jsonl"
    out_path = tmp_path / "scored.jsonl"
    write_jsonl(str(in_path), [
        Record(text="все погано з доставкою", cluster_id="c0", id="1"),
        Record(text="нормальний сервіс", cluster_id="c1", id="2"),
    ])
    score(CFG, in_path=str(in_path), out_path=str(out_path), backend=FakeBackend())
    from monitor.models import read_records
    out = read_records(str(out_path))
    assert all(r.sentiment in ("positive", "neutral", "negative") for r in out)
    assert out[0].sentiment == "negative" and out[1].sentiment == "neutral"
    assert all(r.sentiment_model == "fake-v1" for r in out)
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `python -m pytest tests/test_sentiment.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'monitor.sentiment'`

- [ ] **Step 3: Implement `monitor/sentiment.py`**

```python
from __future__ import annotations

import os

from monitor.config import Config
from monitor.models import Record, read_records, write_jsonl

LABELS = ("positive", "neutral", "negative")


class SentimentBackend:
    name: str = "base"

    def classify(self, text: str, lang: str) -> tuple[str, float | None]:
        raise NotImplementedError


class LocalBackend(SentimentBackend):
    name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
    _MAP = {"positive": "positive", "neutral": "neutral", "negative": "negative"}

    def __init__(self) -> None:
        self._pipe = None

    def _ensure(self):
        if self._pipe is None:
            from transformers import pipeline
            self._pipe = pipeline("sentiment-analysis", model=self.name,
                                  tokenizer=self.name, truncation=True, max_length=512)
        return self._pipe

    def classify(self, text: str, lang: str) -> tuple[str, float | None]:
        if not (text or "").strip():
            return ("neutral", None)
        res = self._ensure()(text[:2000])[0]
        label = self._MAP.get(res["label"].lower(), "neutral")
        return (label, float(res["score"]))


class LLMBackend(SentimentBackend):
    name = "llm"

    def __init__(self) -> None:
        self.api_key = os.environ.get("LLM_API_KEY", "")

    def classify(self, text: str, lang: str) -> tuple[str, float | None]:
        if not self.api_key:
            raise RuntimeError("LLM backend selected but LLM_API_KEY is not set in the environment/.env")
        # Fixed 3-label prompt. Implementer wires the concrete client here;
        # it MUST return exactly one of LABELS. Kept minimal by design.
        from monitor.llm_client import classify_sentiment  # thin wrapper the implementer adds
        label = classify_sentiment(self.api_key, text)
        return (label if label in LABELS else "neutral", None)


def get_backend(cfg: Config) -> SentimentBackend:
    if cfg.sentiment_backend == "llm":
        return LLMBackend()
    return LocalBackend()


def score(cfg: Config, in_path: str = "data/processed/deduped.jsonl",
          out_path: str = "data/processed/scored.jsonl",
          backend: SentimentBackend | None = None) -> str:
    backend = backend or get_backend(cfg)
    records = read_records(in_path)
    for r in records:
        label, conf = backend.classify(r.text, r.lang)
        r.sentiment = label
        r.sentiment_score = conf
        r.sentiment_model = backend.name
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    write_jsonl(out_path, records)
    print(f"[sentiment] scored {len(records)} records with {backend.name} -> {out_path}")
    return out_path
```

Note: `monitor/llm_client.py` is only imported when the LLM backend is actually used. Create a minimal stub so the import resolves when someone selects it:

```python
# monitor/llm_client.py
def classify_sentiment(api_key: str, text: str) -> str:
    """Return one of: positive | neutral | negative.
    Wire your LLM provider here. Fixed prompt: classify the sentiment of the
    given Ukrainian/Russian text toward the brand; answer with exactly one word."""
    raise NotImplementedError("Wire an LLM provider to use the 'llm' backend; default is 'local'.")
```

- [ ] **Step 4: Run the test to confirm pass**

Run: `python -m pytest tests/test_sentiment.py -v`
Expected: PASS (1 passed) — uses `FakeBackend`, so no model download in tests.

- [ ] **Step 5: Manual smoke test of the local model (network/download required)**

Run: `python -c "from monitor.sentiment import LocalBackend; b=LocalBackend(); print(b.classify('Нова пошта знову втратила мою посилку, жахливий сервіс','uk')); print(b.classify('Дякую Новій пошті за швидку доставку!','uk'))"`
Expected: first prints a `negative` label, second a `positive` label (scores vary). If Ukrainian output looks wrong, swap the model constant to another multilingual/uk model and note it in the README.

- [ ] **Step 6: Commit**

```bash
git add monitor/sentiment.py monitor/llm_client.py tests/test_sentiment.py
git commit -m "feat(m4): pluggable sentiment with local HF default and LLM backend"
```

---

## Task 8: Sentiment evaluation — gold template + agreement (M4b)

**Files:**
- Create: `monitor/evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `read_records`, scored records, `csv`.
- Produces:
  - `make_gold_template(scored_path, out_csv, n=30, seed=0) -> str` — writes `id,text,gold_label` (blank labels) sampling representatives.
  - `agreement(gold_csv, scored_path) -> dict` — returns `{"n","accuracy","cohen_kappa","confusion":{...},"labels":[...]}`.
  - `run_eval(scored_path="data/processed/scored.jsonl", gold_csv="eval/gold.csv", out_json="eval/agreement.json") -> str`.

- [ ] **Step 1: Write the failing test** — `tests/test_evaluate.py`

```python
import csv
from monitor.models import Record, write_jsonl
from monitor.evaluate import make_gold_template, agreement


def test_make_gold_template_writes_blank_labels(tmp_path):
    scored = tmp_path / "scored.jsonl"
    write_jsonl(str(scored), [Record(id=str(i), text=f"текст {i}", sentiment="neutral",
                                     cluster_id=f"c{i}", is_representative=True) for i in range(10)])
    out = tmp_path / "gold_template.csv"
    make_gold_template(str(scored), str(out), n=5, seed=0)
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert len(rows) == 5
    assert set(rows[0].keys()) == {"id", "text", "gold_label"}
    assert all(r["gold_label"] == "" for r in rows)


def test_agreement_computes_accuracy_and_kappa(tmp_path):
    scored = tmp_path / "scored.jsonl"
    write_jsonl(str(scored), [
        Record(id="1", text="a", sentiment="positive"),
        Record(id="2", text="b", sentiment="negative"),
        Record(id="3", text="c", sentiment="neutral"),
        Record(id="4", text="d", sentiment="positive"),
    ])
    gold = tmp_path / "gold.csv"
    with open(gold, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "gold_label"])
        w.writeheader()
        for i, lab in [("1", "positive"), ("2", "negative"), ("3", "positive"), ("4", "positive")]:
            w.writerow({"id": i, "text": "x", "gold_label": lab})
    res = agreement(str(gold), str(scored))
    assert res["n"] == 4
    assert abs(res["accuracy"] - 0.75) < 1e-9
    assert "cohen_kappa" in res and "confusion" in res
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `python -m pytest tests/test_evaluate.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'monitor.evaluate'`

- [ ] **Step 3: Implement `monitor/evaluate.py`**

```python
from __future__ import annotations

import csv
import json
import os
import random

from sklearn.metrics import cohen_kappa_score, confusion_matrix

from monitor.models import read_records

LABELS = ["positive", "neutral", "negative"]


def make_gold_template(scored_path: str, out_csv: str, n: int = 30, seed: int = 0) -> str:
    records = read_records(scored_path)
    reps = [r for r in records if r.is_representative] or records
    rng = random.Random(seed)
    sample = rng.sample(reps, min(n, len(reps)))
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "gold_label"])
        w.writeheader()
        for r in sample:
            w.writerow({"id": r.id, "text": r.text.replace("\n", " "), "gold_label": ""})
    print(f"[eval] wrote {len(sample)} rows to label -> {out_csv}")
    return out_csv


def agreement(gold_csv: str, scored_path: str) -> dict:
    pred_by_id = {r.id: r.sentiment for r in read_records(scored_path)}
    gold, pred = [], []
    for row in csv.DictReader(open(gold_csv, encoding="utf-8")):
        label = (row.get("gold_label") or "").strip()
        rid = row["id"]
        if label in LABELS and rid in pred_by_id:
            gold.append(label)
            pred.append(pred_by_id[rid])
    n = len(gold)
    if n == 0:
        raise ValueError("no labeled gold rows matched scored records")
    acc = sum(g == p for g, p in zip(gold, pred)) / n
    kappa = float(cohen_kappa_score(gold, pred, labels=LABELS))
    cm = confusion_matrix(gold, pred, labels=LABELS).tolist()
    return {
        "n": n,
        "accuracy": acc,
        "cohen_kappa": kappa,
        "labels": LABELS,
        "confusion": {"rows_gold": LABELS, "cols_pred": LABELS, "matrix": cm},
    }


def run_eval(scored_path: str = "data/processed/scored.jsonl",
             gold_csv: str = "eval/gold.csv",
             out_json: str = "eval/agreement.json") -> str:
    res = agreement(gold_csv, scored_path)
    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"[eval] n={res['n']} acc={res['accuracy']:.3f} kappa={res['cohen_kappa']:.3f} -> {out_json}")
    return out_json
```

- [ ] **Step 4: Run the test to confirm pass**

Run: `python -m pytest tests/test_evaluate.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Generate the gold template from real scored data, then hand off for labeling (manual)**

Run: `python -c "from monitor.evaluate import make_gold_template; make_gold_template('data/processed/scored.jsonl','eval/gold_template.csv', n=30)"`
Then: copy `eval/gold_template.csv` → `eval/gold.csv` and the **user fills the `gold_label` column by hand** with `positive`/`neutral`/`negative`. After labeling:
Run: `python -c "from monitor.evaluate import run_eval; run_eval()"`
Expected: `eval/agreement.json` with `n≈30`, accuracy, kappa, confusion matrix.

- [ ] **Step 6: Commit** (commit code now; gold labels + agreement.json are committed after the user labels)

```bash
git add monitor/evaluate.py tests/test_evaluate.py
git commit -m "feat(m4): sentiment eval — gold template, accuracy, Cohen's kappa, confusion"
```

---

## Task 9: Report (M5)

**Files:**
- Create: `monitor/report.py`, `monitor/templates/report.html.j2`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `read_records` (scored), `Config` (`brand`), `cluster_link_type`, `eval/agreement.json`, `pandas`, `jinja2`.
- Produces: `build_context(records, brand, agreement=None) -> dict`; `render_report(cfg, scored_path="data/processed/scored.jsonl", agreement_path="eval/agreement.json", out_path="reports/report.html") -> str`.
- `build_context` returns keys: `brand`, `total_mentions`, `unique_stories`, `by_day` (list of `{day,count}`), `by_source` (list of `{source,count}`), `sentiment_per_cluster` (dict label→count), `sentiment_raw` (dict label→count), `top5` (list of `{text,cluster_size,source_type,sentiment,url}`), `agreement`.

- [ ] **Step 1: Write the failing test** — `tests/test_report.py`

```python
from monitor.models import Record
from monitor.report import build_context


def _r(**kw):
    base = dict(published_at="2026-07-16T07:00:00+00:00", source_type="news",
                sentiment="neutral", cluster_id="c0", cluster_size=1, is_representative=True)
    base.update(kw)
    return Record(**base)


def test_build_context_counts_and_per_cluster_sentiment():
    recs = [
        _r(cluster_id="c0", cluster_size=2, is_representative=True, sentiment="positive",
           source_type="news", text="rep of story A", url="https://a/1"),
        _r(cluster_id="c0", cluster_size=2, is_representative=False, sentiment="negative",
           source_type="telegram", text="dup of story A"),
        _r(cluster_id="c1", cluster_size=1, is_representative=True, sentiment="negative",
           source_type="telegram", published_at="2026-07-17T07:00:00+00:00", text="story B", url="https://b/1"),
    ]
    ctx = build_context(recs, brand="Нова пошта")
    assert ctx["total_mentions"] == 3
    assert ctx["unique_stories"] == 2
    # per-cluster uses representative's label: c0->positive, c1->negative
    assert ctx["sentiment_per_cluster"] == {"positive": 1, "neutral": 0, "negative": 1}
    # raw counts all records
    assert ctx["sentiment_raw"] == {"positive": 1, "neutral": 0, "negative": 2}
    assert ctx["by_source"] == [{"source": "news", "count": 1}, {"source": "telegram", "count": 2}] \
        or {"source": "telegram", "count": 2} in ctx["by_source"]
    assert ctx["top5"][0]["cluster_size"] == 2  # highest-spread first
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `python -m pytest tests/test_report.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'monitor.report'`

- [ ] **Step 3: Implement `monitor/report.py`**

```python
from __future__ import annotations

import json
import os
from collections import Counter

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from monitor.config import Config
from monitor.models import Record, read_records

LABELS = ["positive", "neutral", "negative"]
_TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "templates")


def build_context(records: list[Record], brand: str, agreement: dict | None = None) -> dict:
    total = len(records)
    reps = [r for r in records if r.is_representative]
    unique_stories = len({r.cluster_id for r in records})

    by_day = Counter((r.published_at or "")[:10] for r in records if r.published_at)
    by_source = Counter(r.source_type for r in records)

    per_cluster = Counter(r.sentiment for r in reps if r.sentiment in LABELS)
    raw = Counter(r.sentiment for r in records if r.sentiment in LABELS)

    top5 = sorted(reps, key=lambda r: r.cluster_size, reverse=True)[:5]

    return {
        "brand": brand,
        "total_mentions": total,
        "unique_stories": unique_stories,
        "by_day": [{"day": d, "count": c} for d, c in sorted(by_day.items())],
        "by_source": [{"source": s, "count": c} for s, c in sorted(by_source.items())],
        "sentiment_per_cluster": {l: per_cluster.get(l, 0) for l in LABELS},
        "sentiment_raw": {l: raw.get(l, 0) for l in LABELS},
        "top5": [{"text": r.text[:240], "cluster_size": r.cluster_size,
                  "source_type": r.source_type, "sentiment": r.sentiment, "url": r.url}
                 for r in top5],
        "agreement": agreement,
    }


def render_report(cfg: Config, scored_path: str = "data/processed/scored.jsonl",
                  agreement_path: str = "eval/agreement.json",
                  out_path: str = "reports/report.html") -> str:
    records = read_records(scored_path)
    agreement = None
    if os.path.exists(agreement_path):
        agreement = json.load(open(agreement_path, encoding="utf-8"))
    ctx = build_context(records, cfg.brand, agreement)

    env = Environment(loader=FileSystemLoader(_TEMPLATE_DIR),
                      autoescape=select_autoescape(["html"]))
    html = env.get_template("report.html.j2").render(**ctx)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[report] wrote {out_path}")
    return out_path
```

- [ ] **Step 4: Create the standalone template** — `monitor/templates/report.html.j2`

```html
<!doctype html>
<html lang="uk">
<head>
<meta charset="utf-8">
<title>Media Monitor — {{ brand }}</title>
<style>
  body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 2rem; color: #1a1a1a; }
  h1 { margin-bottom: 0; } .sub { color: #666; margin-top: .2rem; }
  .cards { display: flex; gap: 1rem; margin: 1.5rem 0; }
  .card { border: 1px solid #ddd; border-radius: 8px; padding: 1rem 1.5rem; }
  .card .n { font-size: 2rem; font-weight: 700; }
  .bar { height: 14px; background: #4a7; display: inline-block; border-radius: 3px; }
  .bar.neg { background: #d55; } .bar.neu { background: #bbb; } .bar.pos { background: #4a7; }
  table { border-collapse: collapse; width: 100%; margin: .5rem 0 2rem; }
  th, td { text-align: left; padding: .4rem .6rem; border-bottom: 1px solid #eee; vertical-align: top; }
  section { margin-bottom: 2rem; } .note { color: #666; font-size: .9rem; }
</style>
</head>
<body>
  <h1>Media Monitor — {{ brand }}</h1>
  <p class="sub">Total mentions vs. unique stories, per-cluster sentiment, and top spread.</p>

  <div class="cards">
    <div class="card"><div class="n">{{ total_mentions }}</div><div>total mentions</div></div>
    <div class="card"><div class="n">{{ unique_stories }}</div><div>unique stories (clusters)</div></div>
  </div>

  <section>
    <h2>Mentions by day</h2>
    <table><tr><th>Day</th><th>Count</th><th></th></tr>
    {% for row in by_day %}
      <tr><td>{{ row.day }}</td><td>{{ row.count }}</td>
      <td><span class="bar" style="width: {{ row.count * 12 }}px"></span></td></tr>
    {% endfor %}
    </table>
  </section>

  <section>
    <h2>Mentions by source</h2>
    <table><tr><th>Source</th><th>Count</th></tr>
    {% for row in by_source %}<tr><td>{{ row.source }}</td><td>{{ row.count }}</td></tr>{% endfor %}
    </table>
  </section>

  <section>
    <h2>Sentiment distribution</h2>
    <p class="note">Primary chart is <strong>per cluster</strong> (one story = one vote), so reprints don't skew it. Raw per-mention counts shown alongside.</p>
    <table>
      <tr><th>Label</th><th>Per cluster</th><th>Raw (per mention)</th></tr>
      {% for label in ["positive", "neutral", "negative"] %}
      <tr>
        <td>{{ label }}</td>
        <td><span class="bar {{ 'pos' if label=='positive' else 'neg' if label=='negative' else 'neu' }}"
             style="width: {{ sentiment_per_cluster[label] * 16 }}px"></span> {{ sentiment_per_cluster[label] }}</td>
        <td>{{ sentiment_raw[label] }}</td>
      </tr>
      {% endfor %}
    </table>
  </section>

  <section>
    <h2>Top 5 most notable (by cluster spread)</h2>
    <table><tr><th>Spread</th><th>Source</th><th>Sentiment</th><th>Text</th></tr>
    {% for m in top5 %}
      <tr><td>{{ m.cluster_size }}</td><td>{{ m.source_type }}</td><td>{{ m.sentiment }}</td>
      <td>{% if m.url %}<a href="{{ m.url }}">{{ m.text }}</a>{% else %}{{ m.text }}{% endif %}</td></tr>
    {% endfor %}
    </table>
  </section>

  <section>
    <h2>Sentiment evaluation</h2>
    {% if agreement %}
      <p>Classifier vs. {{ agreement.n }} hand-labeled gold mentions:
         <strong>{{ '%.0f' | format(agreement.accuracy * 100) }}%</strong> agreement,
         Cohen's κ = <strong>{{ '%.2f' | format(agreement.cohen_kappa) }}</strong>.</p>
    {% else %}
      <p class="note">No eval file found (run the eval stage after hand-labeling gold).</p>
    {% endif %}
  </section>
</body>
</html>
```

- [ ] **Step 5: Run the test to confirm pass**

Run: `python -m pytest tests/test_report.py -v`
Expected: PASS (1 passed)

- [ ] **Step 6: Commit**

```bash
git add monitor/report.py monitor/templates/report.html.j2 tests/test_report.py
git commit -m "feat(m5): standalone HTML report with per-cluster sentiment"
```

---

## Task 10: Orchestration CLI + Makefile (M6)

**Files:**
- Create: `monitor/cli.py`, `Makefile`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `load_config`, `collect_rss`, `collect_telegram`, `normalize`, `dedup`, `score`, `run_eval`, `render_report`.
- Produces: `main(argv: list[str] | None = None) -> int`; stages `collect | normalize | dedup | sentiment | eval | report | all`.

- [ ] **Step 1: Write the failing test** — `tests/test_cli.py`

```python
from monitor.cli import STAGES


def test_stages_registry_covers_pipeline():
    for name in ["collect", "normalize", "dedup", "sentiment", "eval", "report", "all"]:
        assert name in STAGES
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `python -m pytest tests/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'monitor.cli'`

- [ ] **Step 3: Implement `monitor/cli.py`**

```python
from __future__ import annotations

import sys

from monitor.config import load_config
from monitor.collect_rss import collect_rss
from monitor.collect_telegram import collect_telegram
from monitor.normalize import normalize
from monitor.dedup import dedup
from monitor.sentiment import score
from monitor.evaluate import run_eval
from monitor.report import render_report


def _collect(cfg):
    collect_rss(cfg)
    collect_telegram(cfg)


def _eval(cfg):
    try:
        run_eval()
    except (FileNotFoundError, ValueError) as exc:
        print(f"[eval] skipped: {exc} (hand-label eval/gold.csv first)")


STAGES = {
    "collect": _collect,
    "normalize": lambda cfg: normalize(),
    "dedup": lambda cfg: dedup(cfg),
    "sentiment": lambda cfg: score(cfg),
    "eval": _eval,
    "report": lambda cfg: render_report(cfg),
}
STAGES["all"] = None  # sentinel; handled in main


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    stage = argv[0] if argv else "all"
    if stage not in STAGES:
        print(f"unknown stage {stage!r}; choose from {sorted(STAGES)}")
        return 2
    cfg = load_config()
    order = ["collect", "normalize", "dedup", "sentiment", "eval", "report"]
    to_run = order if stage == "all" else [stage]
    for name in to_run:
        STAGES[name](cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the test to confirm pass**

Run: `python -m pytest tests/test_cli.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Create `Makefile`**

```makefile
.PHONY: install test run
install:
	pip install -r requirements.txt

test:
	python -m pytest -q

run:
	python -m monitor.cli all
```

(Note: use a real TAB before each recipe line.)

- [ ] **Step 6: Run the full test suite**

Run: `python -m pytest -q`
Expected: all tests pass.

- [ ] **Step 7: Commit**

```bash
git add monitor/cli.py Makefile tests/test_cli.py
git commit -m "feat(m6): CLI orchestration and Makefile"
```

- [ ] **Step 8: End-to-end verification on real data (manual)**

Run each stage against the real collected data (already fetched in Task 3/7/8):
`python -m monitor.cli normalize && python -m monitor.cli dedup && python -m monitor.cli sentiment && python -m monitor.cli report`
Expected: `reports/report.html` is produced. Confirm any single stage re-runs standalone against existing intermediate files. Force-add the committed report despite `.gitignore`:
`git add -f reports/report.html data/processed/deduped.jsonl` (optional data evidence) `&& git commit -m "chore: generated report from real run"`

---

## Task 11: README + finalize (M7)

**Files:**
- Create: `README.md`
- Test: none (documentation) — verify by checklist.

- [ ] **Step 1: Write `README.md`** covering every graded bullet. Use the real numbers produced by the run (mention counts, threshold, accuracy, kappa). Required sections:
  - **How to run** — `python -m venv .venv && source .venv/bin/activate`, `make install`, edit `config.yaml`, `make run`; note the LLM backend needs `.env` (`cp .env.example .env`).
  - **Schema design** — why one unified `Record`, progressive field population, file-based handoff rationale.
  - **Dedup solution** — near-dup definition (TF-IDF cosine ≥ threshold on comparison text), threshold justification with concrete borderline examples from `tune_threshold.py`, multi-source policy (within-source merged, cross-source linked with shared `cluster_id`; explain `cluster_link_type`), and the connected-components chaining limitation + the representative-similarity guard that mitigates it.
  - **Sentiment** — backend used (`cardiffnlp/twitter-xlm-roberta-base-sentiment`, multilingual, why not English-only), and eval results: agreement % + Cohen's kappa + confusion matrix (from `eval/agreement.json`).
  - **AI usage (mandatory)** — exactly how AI assistants were used and what had to be fixed/verified by hand (e.g., verified the Telegram HTML selectors against live pages, confirmed the HF model behaves on Ukrainian, hand-labeled the 30 gold mentions).
  - **Limitations & what I'd do next** — SQLite storage, MinHash+LSH at scale, embedding-based event clustering, engagement/reach weighting, more sources.

- [ ] **Step 2: Verify the README checklist** — every bullet above present and specific (no filler), numbers match the actual run.

- [ ] **Step 3: Run the full suite once more**

Run: `python -m pytest -q`
Expected: all pass.

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs(m7): README — run guide, dedup + sentiment writeups, AI usage, limitations"
```

---

## Self-Review (completed during planning)

- **Spec coverage:** M0→Task 1; M1→Tasks 2–3; M2→Task 4; M3→Tasks 5–6 (exact, near-dup, union-find, chaining guard, multi-source policy, `tune_threshold.py`); M4→Tasks 7–8 (pluggable backends, switchable via config, gold + agreement + kappa + confusion); M5→Task 9 (per-cluster + raw sentiment, totals side-by-side, top-5 by spread, eval note, standalone HTML); M6→Task 10 (per-stage + `all`, Makefile); M7→Task 11. All acceptance criteria mapped.
- **Configurability:** brand, keywords, feeds, channels, threshold, backend all read from `config.yaml`; no literals in modules.
- **Placeholder scan:** no TBD/TODO; the one intentional stub (`monitor/llm_client.py`) is documented, off the default path, and raises a clear error only if the `llm` backend is selected without wiring — the graded run uses `local`.
- **Type consistency:** `Record` field names are consistent across normalize/dedup/sentiment/report; `classify()` returns `(label, score)` everywhere; `cluster_link_type` / `build_context` keys match their tests.
- **Note on immutability:** dedup copies records via `dataclasses.replace` and only ever reads `text`; comparison strings are built separately — stored `text` is never mutated.
