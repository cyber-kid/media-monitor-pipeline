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
