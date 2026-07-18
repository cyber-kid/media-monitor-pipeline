from __future__ import annotations

import hashlib
import re
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode

from monitor.models import Record

_URL_RE = re.compile(r"https?://\S+")
_EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]")
_NONWORD_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")
_BOILERPLATE = ["читайте також", "підпишись", "підписуйтесь", "джерело", "читати далі", "реклама"]


def canonical_url(url: str) -> str:
    if not url:
        return ""
    p = urlparse(url)
    query = [(k, v) for k, v in parse_qsl(p.query) if not k.lower().startswith("utm_")]
    path = p.path.rstrip("/")
    return urlunparse((p.scheme, p.netloc.lower(), path, "", urlencode(query), ""))


def comparison_text(text: str) -> str:
    t = (text or "").lower()
    t = _URL_RE.sub(" ", t)
    t = _EMOJI_RE.sub(" ", t)
    for phrase in _BOILERPLATE:
        t = t.replace(phrase, " ")
    t = _NONWORD_RE.sub(" ", t)
    t = _WS_RE.sub(" ", t).strip()
    return t


def text_hash(text: str) -> str:
    return hashlib.sha256(comparison_text(text).encode("utf-8")).hexdigest()


def matches_keywords(text: str, keywords: list[str]) -> bool:
    hay = text or ""
    for kw in keywords:
        kw = (kw or "").strip()
        if not kw:
            continue
        # collapse internal whitespace in the keyword into a flexible \s+ matcher
        parts = [re.escape(tok) for tok in kw.split()]
        pattern = r"\s+".join(parts)
        # (?<!\w) / (?!\w) give Unicode-aware word boundaries around the whole keyword
        if re.search(rf"(?<!\w){pattern}(?!\w)", hay, re.IGNORECASE | re.UNICODE):
            return True
    return False


def exact_pairs(records: list[Record]) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    by_url: dict[str, list[int]] = {}
    by_hash: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        cu = canonical_url(r.url)
        if cu:
            by_url.setdefault(cu, []).append(i)
        by_hash.setdefault(text_hash(r.text), []).append(i)
    for group in list(by_url.values()) + list(by_hash.values()):
        for a in range(len(group)):
            for b in range(a + 1, len(group)):
                pairs.append((group[a], group[b]))
    return sorted(set(pairs))
