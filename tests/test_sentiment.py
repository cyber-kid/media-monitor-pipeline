from monitor.config import Config
from monitor.models import Record
from monitor.sentiment import SentimentBackend, score

CFG = Config(brand="B", keywords=["k"], since_days=7, rss_feeds=["u"],
             telegram_channels=["c"], similarity_threshold=0.8, sentiment_backend="local")


class FakeBackend(SentimentBackend):
    name = "fake-v1"

    def classify(self, text, lang):
        return ("negative" if "погано" in text else "neutral", 0.9)


def test_score_annotates_every_record(tmp_path):
    from monitor.models import write_jsonl
    in_path = tmp_path / "deduped.jsonl"
    out_path = tmp_path / "scored.jsonl"
    write_jsonl(str(in_path), [
        Record(text="все погано з доставкою", cluster_id="c0", id="1"),
        Record(text="нормальний сервіс", cluster_id="c1", id="2"),
    ])
    score(CFG, in_path=str(in_path), out_path=str(out_path), backend=FakeBackend())
    from monitor.models import read_records
    out = read_records(str(out_path))
    assert all(r.sentiment in ("positive", "neutral", "negative") for r in out)
    assert out[0].sentiment == "negative" and out[1].sentiment == "neutral"
    assert all(r.sentiment_model == "fake-v1" for r in out)
