from pathlib import Path
import tempfile
from monitor.collect_telegram import parse_tg_page, oldest_message_id, _cache_path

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


def test_parse_tg_page_skips_malformed_message():
    """Test that parse_tg_page skips messages with non-numeric post IDs."""
    html = """
    <div class="tgme_widget_message" data-post="novaposhta/500">
      <div class="tgme_widget_message_text">Valid message</div>
      <a class="tgme_widget_message_date" href="https://t.me/novaposhta/500">
        <time datetime="2026-07-16T09:00:00+00:00"></time>
      </a>
    </div>
    <div class="tgme_widget_message" data-post="novaposhta/notanumber">
      <div class="tgme_widget_message_text">Malformed message</div>
      <a class="tgme_widget_message_date" href="https://t.me/novaposhta/notanumber">
        <time datetime="2026-07-16T10:00:00+00:00"></time>
      </a>
    </div>
    """
    posts = parse_tg_page(html, "novaposhta")
    assert len(posts) == 1
    assert posts[0]["message_id"] == 500
    assert posts[0]["text"] == "Valid message"


def test_cache_path_varies_by_day():
    """Test that cache paths differ for different days."""
    with tempfile.TemporaryDirectory() as cache_dir:
        path_day1 = _cache_path(cache_dir, "novaposhta", "2026-07-18", None)
        path_day2 = _cache_path(cache_dir, "novaposhta", "2026-07-19", None)
        assert path_day1 != path_day2
