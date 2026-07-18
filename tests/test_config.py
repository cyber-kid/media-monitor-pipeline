import pytest
from monitor.config import load_config


def test_load_config_reads_defaults():
    # Asserts structural validity rather than a specific brand, so switching the
    # configured topic in config.yaml does not break the test.
    cfg = load_config("config.yaml")
    assert isinstance(cfg.brand, str) and cfg.brand.strip()
    assert cfg.keywords and all(isinstance(k, str) and k.strip() for k in cfg.keywords)
    assert isinstance(cfg.since_days, int) and cfg.since_days > 0
    assert cfg.rss_feeds and all(u.startswith("http") for u in cfg.rss_feeds)
    assert cfg.telegram_channels and all(isinstance(c, str) and c.strip()
                                         for c in cfg.telegram_channels)
    assert 0.0 < cfg.similarity_threshold <= 1.0
    assert cfg.sentiment_backend in ("local", "llm")


def test_load_config_rejects_missing_key(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("brand: X\n", encoding="utf-8")
    with pytest.raises(ValueError) as e:
        load_config(str(bad))
    assert "keywords" in str(e.value)
