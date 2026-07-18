import csv
from monitor.models import Record, write_jsonl
from monitor.evaluate import make_gold_template, agreement


def test_make_gold_template_writes_blank_labels(tmp_path):
    scored = tmp_path / "scored.jsonl"
    write_jsonl(str(scored), [Record(id=str(i), text=f"текст {i}", sentiment="neutral",
                                     cluster_id=f"c{i}", is_representative=True) for i in range(10)])
    out = tmp_path / "gold_template.csv"
    make_gold_template(str(scored), str(out), n=5, seed=0)
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert len(rows) == 5
    assert set(rows[0].keys()) == {"id", "text", "gold_label"}
    assert all(r["gold_label"] == "" for r in rows)


def test_agreement_computes_accuracy_and_kappa(tmp_path):
    scored = tmp_path / "scored.jsonl"
    write_jsonl(str(scored), [
        Record(id="1", text="a", sentiment="positive"),
        Record(id="2", text="b", sentiment="negative"),
        Record(id="3", text="c", sentiment="neutral"),
        Record(id="4", text="d", sentiment="positive"),
    ])
    gold = tmp_path / "gold.csv"
    with open(gold, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "gold_label"])
        w.writeheader()
        for i, lab in [("1", "positive"), ("2", "negative"), ("3", "positive"), ("4", "positive")]:
            w.writerow({"id": i, "text": "x", "gold_label": lab})
    res = agreement(str(gold), str(scored))
    assert res["n"] == 4
    assert abs(res["accuracy"] - 0.75) < 1e-9
    assert "cohen_kappa" in res and "confusion" in res
