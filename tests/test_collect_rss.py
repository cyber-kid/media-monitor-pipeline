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
