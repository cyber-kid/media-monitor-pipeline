from monitor.models import Record
from monitor.report import build_context


def _r(**kw):
    base = dict(published_at="2026-07-16T07:00:00+00:00", source_type="news",
                sentiment="neutral", cluster_id="c0", cluster_size=1, is_representative=True)
    base.update(kw)
    return Record(**base)


def test_build_context_counts_and_per_cluster_sentiment():
    recs = [
        _r(cluster_id="c0", cluster_size=2, is_representative=True, sentiment="positive",
           source_type="news", text="rep of story A", url="https://a/1"),
        _r(cluster_id="c0", cluster_size=2, is_representative=False, sentiment="negative",
           source_type="telegram", text="dup of story A"),
        _r(cluster_id="c1", cluster_size=1, is_representative=True, sentiment="negative",
           source_type="telegram", published_at="2026-07-17T07:00:00+00:00", text="story B", url="https://b/1"),
    ]
    ctx = build_context(recs, brand="Нова пошта")
    assert ctx["total_mentions"] == 3
    assert ctx["unique_stories"] == 2
    # per-cluster uses representative's label: c0->positive, c1->negative
    assert ctx["sentiment_per_cluster"] == {"positive": 1, "neutral": 0, "negative": 1}
    # raw counts all records
    assert ctx["sentiment_raw"] == {"positive": 1, "neutral": 0, "negative": 2}
    assert ctx["by_source"] == [{"source": "news", "count": 1}, {"source": "telegram", "count": 2}] \
        or {"source": "telegram", "count": 2} in ctx["by_source"]
    assert ctx["top5"][0]["cluster_size"] == 2  # highest-spread first
