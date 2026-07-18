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


def test_agreement_kappa_is_finite_when_only_one_label_present(tmp_path):
    import math
    scored = tmp_path / "scored.jsonl"
    write_jsonl(str(scored), [
        Record(id="1", text="a", sentiment="neutral"),
        Record(id="2", text="b", sentiment="neutral"),
        Record(id="3", text="c", sentiment="neutral"),
    ])
    gold = tmp_path / "gold.csv"
    with open(gold, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "gold_label"])
        w.writeheader()
        for i in ["1", "2", "3"]:
            w.writerow({"id": i, "text": "x", "gold_label": "neutral"})
    res = agreement(str(gold), str(scored))
    assert not math.isnan(res["cohen_kappa"])
    assert res["cohen_kappa"] == 0.0


def test_make_gold_template_is_stratified_across_predictions(tmp_path):
    from monitor.models import Record, write_jsonl
    import csv as _csv
    # 20 neutral, 3 positive, 3 negative representatives
    recs = []
    for i in range(20):
        recs.append(Record(id=f"neu{i}", text=f"нейтральний текст {i}", sentiment="neutral",
                            cluster_id=f"cn{i}", is_representative=True))
    for i in range(3):
        recs.append(Record(id=f"pos{i}", text=f"чудова новина {i}", sentiment="positive",
                            cluster_id=f"cp{i}", is_representative=True))
    for i in range(3):
        recs.append(Record(id=f"neg{i}", text=f"жахлива новина {i}", sentiment="negative",
                            cluster_id=f"cg{i}", is_representative=True))
    scored = tmp_path / "scored.jsonl"
    write_jsonl(str(scored), recs)
    out = tmp_path / "gold_template.csv"
    from monitor.evaluate import make_gold_template
    make_gold_template(str(scored), str(out), n=9, seed=0)
    rows = list(_csv.DictReader(open(out, encoding="utf-8")))
    assert len(rows) == 9
    ids = [r["id"] for r in rows]
    # stratified: all 3 positives and all 3 negatives should be pulled in before neutrals dominate
    assert sum(1 for i in ids if i.startswith("pos")) == 3
    assert sum(1 for i in ids if i.startswith("neg")) == 3
    assert sum(1 for i in ids if i.startswith("neu")) == 3
    # determinism
    out2 = tmp_path / "gold_template2.csv"
    make_gold_template(str(scored), str(out2), n=9, seed=0)
    rows2 = list(_csv.DictReader(open(out2, encoding="utf-8")))
    assert [r["id"] for r in rows2] == ids
