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
        "published_at_utc": published.isoformat() if published else "",  # derived helper for normalize stage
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
            try:
                dt = _entry_dt(entry)
                if dt is not None and dt.timestamp() < cutoff:
                    continue
                blob = f"{(getattr(entry, 'title', '') or '')} {(getattr(entry, 'summary', '') or '')}"
                if not matches_keywords(blob, cfg.keywords):
                    continue
                rows.append(entry_to_raw(entry, feed_url, now))
            except Exception as exc:  # one bad entry must not abort the run
                print(f"[rss] WARN failed to process entry from {feed_url}: {exc}")
                continue

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"rss_{now:%Y-%m-%d}.jsonl")
    write_jsonl(path, rows)
    print(f"[rss] wrote {len(rows)} entries -> {path}")
    return path
