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
