"""Print borderline near-dup pairs around the configured threshold to justify it."""
from __future__ import annotations

from monitor.config import load_config
from monitor.models import read_records
from monitor.dedup import _tfidf_matrix
from sklearn.metrics.pairwise import cosine_similarity


def main(in_path: str = "data/processed/normalized.jsonl", window: float = 0.15) -> None:
    cfg = load_config()
    records = read_records(in_path)
    if len(records) < 2:
        print("not enough records")
        return
    sims = cosine_similarity(_tfidf_matrix(records))
    t = cfg.similarity_threshold
    rows = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            s = sims[i, j]
            if t - window <= s <= t + window:
                rows.append((s, i, j))
    rows.sort(reverse=True)
    print(f"threshold={t}  borderline pairs (±{window}):")
    for s, i, j in rows[:40]:
        print(f"\n  sim={s:.3f}  [{records[i].source_type}] {records[i].text[:80]!r}")
        print(f"            [{records[j].source_type}] {records[j].text[:80]!r}")


if __name__ == "__main__":
    main()
