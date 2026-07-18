from datetime import datetime, timezone
from monitor.collect_rss import matches_keywords, entry_to_raw, collect_rss
from monitor.config import Config
import pytest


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


def test_collect_rss_per_entry_resilience(monkeypatch, tmp_path, capsys):
    """Verify that a bad entry in feed1 does not abort; feed2's valid entry is still collected."""
    now = datetime(2026, 7, 18, tzinfo=timezone.utc)

    class E(dict):
        __getattr__ = dict.get

    # Entry from feed1 that will raise when processed (malformed published_parsed)
    bad_entry = E(title="Bad Entry", summary="will fail",
                  published_parsed="NOT_A_TIME_TUPLE")  # triggers error in _entry_dt

    # Valid entry from feed2
    good_entry = E(title="Нова пошта", summary="good news",
                   link="https://example.com/news",
                   published_parsed=(2026, 7, 17, 10, 0, 0, 0, 0, 0))

    # Mock feedparser.parse to return different feeds
    def mock_parse(url):
        class ParseResult:
            entries = []
        result = ParseResult()
        if "feed1" in url:
            result.entries = [bad_entry]
        else:
            result.entries = [good_entry]
        return result

    monkeypatch.setattr("feedparser.parse", mock_parse)

    cfg = Config(
        brand="Test",
        keywords=["Нова пошта"],
        since_days=1,
        rss_feeds=["http://example.com/feed1", "http://example.com/feed2"],
        telegram_channels=[],
        similarity_threshold=0.8,
        sentiment_backend="local"
    )

    out_dir = str(tmp_path)
    path = collect_rss(cfg, out_dir=out_dir, now=now)

    # Verify collect_rss completed without raising
    captured = capsys.readouterr()
    assert "WARN failed to process entry" in captured.out
    assert f"wrote 1 entries" in captured.out

    # Verify the good entry was written to output
    import json
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == 1
    assert rows[0]["title"] == "Нова пошта"
