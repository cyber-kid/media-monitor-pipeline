from __future__ import annotations

import glob
import hashlib
import os
from datetime import datetime, timezone

from langdetect import detect, DetectorFactory, LangDetectException

from monitor.models import Record, read_jsonl, write_jsonl

DetectorFactory.seed = 0  # deterministic langdetect


def stable_id(platform: str, url: str, text: str) -> str:
    h = hashlib.sha256(f"{platform}|{url}|{text}".encode("utf-8")).hexdigest()
    return h[:16]


def detect_lang(text: str) -> str:
    try:
        code = detect(text or "")
    except LangDetectException:
        return "other"
    return code if code in ("uk", "ru") else "other"


def _to_utc_iso(value: str) -> str:
    if not value:
        return ""
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def raw_to_record(raw: dict) -> Record:
    url = raw.get("url", "")
    text = raw.get("text", "")
    platform = raw.get("platform", "")
    return Record(
        source_type=raw.get("source_type", ""),
        source_name=raw.get("source_name", ""),
        platform=platform,
        author_or_channel=raw.get("author_or_channel", ""),
        title=raw.get("title", ""),
        text=text,
        url=url,
        collected_at=raw.get("collected_at", ""),
        raw=raw,
        id=stable_id(platform, url, text),
        published_at=_to_utc_iso(raw.get("published_at_utc", "")),
        lang=detect_lang(f"{raw.get('title','')} {text}"),
    )


def normalize(raw_dir: str = "data/raw",
              out_path: str = "data/processed/normalized.jsonl") -> str:
    records: list[Record] = []
    for path in sorted(glob.glob(os.path.join(raw_dir, "*.jsonl"))):
        for raw in read_jsonl(path):
            records.append(raw_to_record(raw))
    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    write_jsonl(out_path, records)
    print(f"[normalize] wrote {len(records)} records -> {out_path}")
    return out_path
