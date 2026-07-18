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
