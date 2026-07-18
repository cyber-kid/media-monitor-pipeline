from __future__ import annotations

import csv
import json
import math
import os
import random
import warnings

from sklearn.metrics import cohen_kappa_score, confusion_matrix
from sklearn.exceptions import UndefinedMetricWarning

from monitor.models import read_records

LABELS = ["positive", "neutral", "negative"]


def make_gold_template(scored_path: str, out_csv: str, n: int = 30, seed: int = 0) -> str:
    records = read_records(scored_path)
    reps = [r for r in records if r.is_representative] or records
    rng = random.Random(seed)
    buckets = {label: [r for r in reps if r.sentiment == label] for label in LABELS}
    for label in LABELS:
        rng.shuffle(buckets[label])
    sample = []
    total = sum(len(buckets[label]) for label in LABELS)
    while len(sample) < min(n, total):
        for label in LABELS:
            if len(sample) >= n:
                break
            if buckets[label]:
                sample.append(buckets[label].pop(0))
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "gold_label"])
        w.writeheader()
        for r in sample:
            w.writerow({"id": r.id, "text": r.text.replace("\n", " "), "gold_label": ""})
    print(f"[eval] wrote {len(sample)} rows to label -> {out_csv}")
    return out_csv


def agreement(gold_csv: str, scored_path: str) -> dict:
    pred_by_id = {r.id: r.sentiment for r in read_records(scored_path)}
    gold, pred = [], []
    with open(gold_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = (row.get("gold_label") or "").strip()
            rid = row["id"]
            if label in LABELS and rid in pred_by_id:
                gold.append(label)
                pred.append(pred_by_id[rid])
    n = len(gold)
    if n == 0:
        raise ValueError("no labeled gold rows matched scored records")
    acc = sum(g == p for g, p in zip(gold, pred)) / n
    # cohen_kappa is undefined (nan) when gold and pred share only one label; we
    # deliberately map that to 0.0, so silence sklearn's warning for that case.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        kappa = float(cohen_kappa_score(gold, pred, labels=LABELS))
    kappa = 0.0 if math.isnan(kappa) else kappa
    cm = confusion_matrix(gold, pred, labels=LABELS).tolist()
    return {
        "n": n,
        "accuracy": acc,
        "cohen_kappa": kappa,
        "labels": LABELS,
        "confusion": {"rows_gold": LABELS, "cols_pred": LABELS, "matrix": cm},
    }


def run_eval(scored_path: str = "data/processed/scored.jsonl",
             gold_csv: str = "eval/gold.csv",
             out_json: str = "eval/agreement.json") -> str:
    res = agreement(gold_csv, scored_path)
    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"[eval] n={res['n']} acc={res['accuracy']:.3f} kappa={res['cohen_kappa']:.3f} -> {out_json}")
    return out_json
