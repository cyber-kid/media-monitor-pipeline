from __future__ import annotations

import os
from dataclasses import replace

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from monitor.config import Config
from monitor.models import Record, read_records, write_jsonl
from monitor.textnorm import comparison_text, exact_pairs


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def _tfidf_matrix(records: list[Record]):
    texts = [comparison_text(r.text) for r in records]
    vec = TfidfVectorizer()
    return vec.fit_transform(texts)


def near_dup_pairs(records: list[Record], threshold: float) -> list[tuple[int, int]]:
    if len(records) < 2:
        return []
    matrix = _tfidf_matrix(records)
    sims = cosine_similarity(matrix)
    pairs: list[tuple[int, int]] = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if sims[i, j] >= threshold:
                pairs.append((i, j))
    return pairs


def _representative_index(records: list[Record], idxs: list[int]) -> int:
    return sorted(idxs, key=lambda i: (records[i].published_at, -len(records[i].text)))[0]


def cluster(records: list[Record], threshold: float) -> list[Record]:
    n = len(records)
    out = [replace(r) for r in records]  # copy; never mutate input or text
    if n == 0:
        return out

    uf = _UnionFind(n)
    for a, b in exact_pairs(records):
        uf.union(a, b)
    matrix = _tfidf_matrix(records) if n > 1 else None
    sims = cosine_similarity(matrix) if matrix is not None else None
    if sims is not None:
        for i in range(n):
            for j in range(i + 1, n):
                if sims[i, j] >= threshold:
                    uf.union(i, j)

    # gather components
    comps: dict[int, list[int]] = {}
    for i in range(n):
        comps.setdefault(uf.find(i), []).append(i)

    # chaining guard: keep only members similar to the component representative
    exact_pair_set = set(exact_pairs(records))
    final_clusters: list[list[int]] = []
    for members in comps.values():
        if len(members) == 1:
            final_clusters.append(members)
            continue
        rep = _representative_index(records, members)
        kept, dropped = [rep], []
        for m in members:
            if m == rep:
                continue
            exact = (min(m, rep), max(m, rep)) in exact_pair_set
            if exact or (sims is not None and sims[m, rep] >= threshold):
                kept.append(m)
            else:
                dropped.append(m)
        final_clusters.append(kept)
        for d in dropped:
            final_clusters.append([d])

    for cnum, members in enumerate(sorted(final_clusters, key=min)):
        rep = _representative_index(records, members)
        cid = f"c{cnum:04d}"
        for m in members:
            out[m].cluster_id = cid
            out[m].cluster_size = len(members)
            out[m].is_representative = (m == rep)
    return out


def cluster_link_type(records_in_cluster: list[Record]) -> str:
    if len(records_in_cluster) == 1:
        return "single"
    source_types = {r.source_type for r in records_in_cluster}
    return "linked" if len(source_types) > 1 else "merged"


def dedup(cfg: Config, in_path: str = "data/processed/normalized.jsonl",
          out_path: str = "data/processed/deduped.jsonl") -> str:
    records = read_records(in_path)
    annotated = cluster(records, cfg.similarity_threshold)
    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    write_jsonl(out_path, annotated)
    n_clusters = len({r.cluster_id for r in annotated})
    print(f"[dedup] {len(annotated)} records -> {n_clusters} clusters -> {out_path}")
    return out_path
