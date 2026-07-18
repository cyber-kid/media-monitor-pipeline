from __future__ import annotations

import json
import os
from collections import Counter

from jinja2 import Environment, FileSystemLoader

from monitor.config import Config
from monitor.models import Record, read_records

LABELS = ["positive", "neutral", "negative"]
_TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "templates")


def _safe_url(url: str) -> str:
    if (url or "").lower().startswith(("http://", "https://")):
        return url
    return ""


def build_context(records: list[Record], brand: str, agreement: dict | None = None) -> dict:
    total = len(records)
    reps = [r for r in records if r.is_representative]
    unique_stories = len({r.cluster_id for r in records})

    by_day = Counter((r.published_at or "")[:10] for r in records if r.published_at)
    by_source = Counter(r.source_type for r in records)
    undated_mentions = sum(1 for r in records if not r.published_at)

    per_cluster = Counter(r.sentiment for r in reps if r.sentiment in LABELS)
    raw = Counter(r.sentiment for r in records if r.sentiment in LABELS)

    top5 = sorted(reps, key=lambda r: r.cluster_size, reverse=True)[:5]

    return {
        "brand": brand,
        "total_mentions": total,
        "unique_stories": unique_stories,
        "by_day": [{"day": d, "count": c} for d, c in sorted(by_day.items())],
        "undated_mentions": undated_mentions,
        "by_source": [{"source": s, "count": c} for s, c in sorted(by_source.items())],
        "sentiment_per_cluster": {l: per_cluster.get(l, 0) for l in LABELS},
        "sentiment_raw": {l: raw.get(l, 0) for l in LABELS},
        "top5": [{"text": r.text[:240], "cluster_size": r.cluster_size,
                  "source_type": r.source_type, "sentiment": r.sentiment, "url": _safe_url(r.url)}
                 for r in top5],
        "agreement": agreement,
    }


def render_report(cfg: Config, scored_path: str = "data/processed/scored.jsonl",
                  agreement_path: str = "eval/agreement.json",
                  out_path: str = "reports/report.html") -> str:
    records = read_records(scored_path)
    agreement = None
    if os.path.exists(agreement_path):
        agreement = json.load(open(agreement_path, encoding="utf-8"))
    ctx = build_context(records, cfg.brand, agreement)

    env = Environment(loader=FileSystemLoader(_TEMPLATE_DIR),
                      autoescape=True)
    html = env.get_template("report.html.j2").render(**ctx)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[report] wrote {out_path}")
    return out_path
