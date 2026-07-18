from __future__ import annotations

import os

from monitor.config import Config
from monitor.models import Record, read_records, write_jsonl

LABELS = ("positive", "neutral", "negative")


class SentimentBackend:
    name: str = "base"

    def classify(self, text: str, lang: str) -> tuple[str, float | None]:
        raise NotImplementedError


class LocalBackend(SentimentBackend):
    name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
    _MAP = {"positive": "positive", "neutral": "neutral", "negative": "negative"}

    def __init__(self) -> None:
        self._pipe = None

    def _ensure(self):
        if self._pipe is None:
            from transformers import pipeline
            self._pipe = pipeline("sentiment-analysis", model=self.name,
                                  tokenizer=self.name, truncation=True, max_length=512)
        return self._pipe

    def classify(self, text: str, lang: str) -> tuple[str, float | None]:
        if not (text or "").strip():
            return ("neutral", None)
        res = self._ensure()(text[:2000])[0]
        label = self._MAP.get(res["label"].lower(), "neutral")
        return (label, float(res["score"]))


class LLMBackend(SentimentBackend):
    name = "llm"

    def __init__(self) -> None:
        self.api_key = os.environ.get("LLM_API_KEY", "")

    def classify(self, text: str, lang: str) -> tuple[str, float | None]:
        if not self.api_key:
            raise RuntimeError("LLM backend selected but LLM_API_KEY is not set in the environment/.env")
        # Fixed 3-label prompt. Implementer wires the concrete client here;
        # it MUST return exactly one of LABELS. Kept minimal by design.
        from monitor.llm_client import classify_sentiment  # thin wrapper the implementer adds
        label = classify_sentiment(self.api_key, text)
        return (label if label in LABELS else "neutral", None)


def get_backend(cfg: Config) -> SentimentBackend:
    if cfg.sentiment_backend == "llm":
        return LLMBackend()
    return LocalBackend()


def score(cfg: Config, in_path: str = "data/processed/deduped.jsonl",
          out_path: str = "data/processed/scored.jsonl",
          backend: SentimentBackend | None = None) -> str:
    backend = backend or get_backend(cfg)
    records = read_records(in_path)
    for r in records:
        label, conf = backend.classify(r.text, r.lang)
        r.sentiment = label
        r.sentiment_score = conf
        r.sentiment_model = backend.name
    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    write_jsonl(out_path, records)
    print(f"[sentiment] scored {len(records)} records with {backend.name} -> {out_path}")
    return out_path
