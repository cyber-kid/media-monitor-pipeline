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
