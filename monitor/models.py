from __future__ import annotations

import json
from dataclasses import dataclass, asdict, is_dataclass, field
from typing import Iterable, Optional


@dataclass
class Record:
    # set by collect
    source_type: str = ""          # "news" | "telegram"
    source_name: str = ""          # e.g. "pravda.com.ua", "@novaposhta"
    platform: str = ""             # "rss" | "telegram"
    author_or_channel: str = ""
    title: str = ""
    text: str = ""                 # never mutated after collect
    url: str = ""
    collected_at: str = ""         # UTC ISO-8601
    raw: dict = field(default_factory=dict)
    # set by normalize
    id: str = ""
    published_at: str = ""         # UTC ISO-8601
    lang: str = ""                 # "uk" | "ru" | "other"
    # set by dedup
    cluster_id: str = ""
    is_representative: bool = False
    cluster_size: int = 0
    # set by sentiment
    sentiment: str = ""            # "positive" | "neutral" | "negative"
    sentiment_score: Optional[float] = None
    sentiment_model: str = ""


def write_jsonl(path: str, rows: Iterable) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            d = asdict(row) if is_dataclass(row) else row
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_records(path: str) -> list[Record]:
    return [Record(**d) for d in read_jsonl(path)]
