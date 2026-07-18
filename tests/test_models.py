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
