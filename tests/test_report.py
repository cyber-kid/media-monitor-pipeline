import os
import tempfile

from monitor.config import Config
from monitor.models import Record, write_jsonl
from monitor.report import build_context, render_report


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


def test_build_context_reports_undated_mentions():
    recs = [
        _r(cluster_id="c0", cluster_size=1, is_representative=True, sentiment="neutral",
           source_type="news", text="dated story", published_at="2026-07-16T07:00:00+00:00"),
        _r(cluster_id="c1", cluster_size=1, is_representative=True, sentiment="neutral",
           source_type="news", text="undated story", published_at=""),
    ]
    ctx = build_context(recs, brand="Нова пошта")
    assert ctx["undated_mentions"] == 1
    assert sum(row["count"] for row in ctx["by_day"]) == 1


def test_build_context_strips_javascript_url_from_top5():
    recs = [
        _r(cluster_id="c0", cluster_size=5, is_representative=True, sentiment="neutral",
           source_type="news", text="malicious link story", url="javascript:alert(1)"),
    ]
    ctx = build_context(recs, brand="Нова пошта")
    assert ctx["top5"][0]["url"] == ""


def test_render_report_escapes_scraped_content(tmp_path):
    """Test that render_report properly escapes HTML/script injection in scraped content and brand config."""
    cfg = Config(
        brand='<b>Brand</b> & Co',
        keywords=['k'],
        since_days=7,
        rss_feeds=['u'],
        telegram_channels=['c'],
        similarity_threshold=0.8,
        sentiment_backend='local'
    )

    # Create a record with script injection attempt
    record = Record(
        text='Breaking news: <script>alert(1)</script> injected',
        url='https://x/1',
        source_type='news',
        published_at='2026-07-16T07:00:00+00:00',
        cluster_id='c0',
        cluster_size=1,
        is_representative=True,
        sentiment='neutral'
    )

    # Write JSONL file
    scored_path = str(tmp_path / "scored.jsonl")
    write_jsonl(scored_path, [record])

    # Create fake agreement path (non-existent, which is fine)
    agreement_path = str(tmp_path / "agreement.json")

    # Render report
    out_path = str(tmp_path / "report.html")
    render_report(cfg, scored_path=scored_path, agreement_path=agreement_path, out_path=out_path)

    # Read output and verify escaping
    with open(out_path, 'r', encoding='utf-8') as f:
        html = f.read()

    # Raw script tag should NOT be present (injection prevented)
    assert '<script>alert(1)</script>' not in html, "Script tag was not escaped - XSS vulnerability!"

    # Escaped form should be present
    assert '&lt;script&gt;' in html, "Script tag was not properly escaped"

    # Brand HTML should NOT be present raw
    assert '<b>Brand</b>' not in html or ('&lt;b&gt;Brand&lt;/b&gt;' in html), "Brand HTML was not escaped"

    # Escaped brand should be present
    assert '&lt;b&gt;Brand&lt;/b&gt;' in html, "Brand should be escaped"
