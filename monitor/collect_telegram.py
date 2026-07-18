from __future__ import annotations

import hashlib
import os
import time
from datetime import datetime, timezone

import requests
from bs4 import BeautifulSoup

from monitor.config import Config
from monitor.models import write_jsonl
from monitor.textnorm import matches_keywords

USER_AGENT = "media-monitor/1.0 (+https://example.org; research)"
RATE_LIMIT_SECONDS = 1.5


def parse_tg_page(html: str, channel: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    posts: list[dict] = []
    for msg in soup.select(".tgme_widget_message"):
        data_post = msg.get("data-post", "")
        if "/" not in data_post:
            continue
        last = data_post.split("/")[-1]
        if not last.isdigit():
            continue
        message_id = int(last)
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


def select_posts(posts, keywords, cutoff_ts):
    kept = []
    for p in posts:
        pub = p.get("published_at_utc", "")
        if pub:
            try:
                if datetime.fromisoformat(pub).timestamp() < cutoff_ts:
                    continue
            except ValueError:
                pass
        if matches_keywords(p.get("text", ""), keywords):
            kept.append(p)
    return kept


def _cache_path(cache_dir: str, channel: str, day: str, before: int | None) -> str:
    key = f"{channel}_{day}_{before or 'latest'}"
    return os.path.join(cache_dir, hashlib.sha256(key.encode()).hexdigest() + ".html")


def _fetch_page(channel: str, before: int | None, cache_dir: str, day: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = _cache_path(cache_dir, channel, day, before)
    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            return f.read()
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
    day = f"{now:%Y-%m-%d}"
    cutoff = now.timestamp() - cfg.since_days * 86400
    written: list[str] = []
    os.makedirs(out_dir, exist_ok=True)

    for channel in cfg.telegram_channels:
        collected: dict[int, dict] = {}
        before: int | None = None
        for _ in range(50):  # hard page cap safety net
            try:
                html = _fetch_page(channel, before, cache_dir, day)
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

        rows = select_posts(list(collected.values()), cfg.keywords, cutoff)
        rows.sort(key=lambda p: p["message_id"])
        path = os.path.join(out_dir, f"telegram_{channel}_{now:%Y-%m-%d}.jsonl")
        write_jsonl(path, rows)
        written.append(path)
        print(f"[tg] {channel}: wrote {len(rows)} posts -> {path}")
    return written
