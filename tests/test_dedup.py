from monitor.config import Config
from monitor.models import Record
from monitor.dedup import cluster, cluster_link_type

CFG_T = 0.5


def _r(**kw):
    base = dict(source_type="news", platform="rss", published_at="2026-07-16T07:00:00+00:00")
    base.update(kw)
    return Record(**base)


def test_reprint_collapses_into_one_cluster():
    recs = [
        _r(text="Нова пошта відкрила нове відділення у Львові цього тижня", url="https://a.ua/1",
           published_at="2026-07-16T07:00:00+00:00"),
        _r(text="Нова пошта відкрила нове відділення у Львові цього тижня.", url="https://b.ua/1",
           published_at="2026-07-16T09:00:00+00:00"),
    ]
    out = cluster(recs, CFG_T)
    assert out[0].cluster_id == out[1].cluster_id
    assert out[0].cluster_size == 2 and out[1].cluster_size == 2
    assert sum(r.is_representative for r in out) == 1
    assert out[0].is_representative  # earliest published wins


def test_independent_articles_same_event_stay_separate():
    recs = [
        _r(text="Нова пошта відкрила відділення у Львові", url="https://a.ua/1"),
        _r(text="Укрпошта підвищила зарплати працівникам столиці", url="https://b.ua/2"),
    ]
    out = cluster(recs, 0.8)
    assert out[0].cluster_id != out[1].cluster_id
    assert out[0].cluster_size == 1 and out[1].cluster_size == 1


def test_cross_source_pair_is_linked_not_merged():
    recs = [
        _r(source_type="news", platform="rss",
           text="Нова пошта відкрила нове відділення у Львові цього тижня", url="https://a.ua/1"),
        _r(source_type="telegram", platform="telegram",
           text="Нова пошта відкрила нове відділення у Львові цього тижня", url="https://t.me/x/1"),
    ]
    out = cluster(recs, CFG_T)
    assert out[0].cluster_id == out[1].cluster_id            # shared cluster_id
    assert len(out) == 2                                     # both present, none dropped
    assert cluster_link_type(out) == "linked"


def test_two_same_source_dups_are_merged():
    recs = [
        _r(source_type="news", text="Нова пошта відкрила відділення у Львові цього тижня", url="https://a.ua/1"),
        _r(source_type="news", text="Нова пошта відкрила відділення у Львові цього тижня", url="https://b.ua/2"),
    ]
    out = cluster(recs, CFG_T)
    assert cluster_link_type(out) == "merged"


def test_output_count_equals_input_count():
    recs = [_r(text=f"унікальний текст номер {i} про щось інше", url=f"https://a.ua/{i}") for i in range(5)]
    out = cluster(recs, 0.8)
    assert len(out) == len(recs)


def test_chaining_guard_splits_transitively_linked_but_dissimilar_member():
    # A-B and B-C are near-dups (share tokens pairwise) but A-C shares no tokens, so
    # union-find alone would chain all three into one component. The chaining guard
    # must then re-check each non-representative member against the component's
    # REPRESENTATIVE (not its neighbor), splitting C off into its own singleton
    # because sim(C, rep=A) < threshold even though sim(C, B) >= threshold.
    #
    # Empirically verified 3x3 TF-IDF cosine similarity matrix (via
    # monitor.dedup._tfidf_matrix + sklearn cosine_similarity) for these exact texts:
    #   sim(A, B) = 0.35767165
    #   sim(A, C) = 0.0
    #   sim(B, C) = 0.33232073
    # threshold = 0.15 sits comfortably below both A-B and B-C, and comfortably
    # above A-C, so the chain structure (A~B, B~C, A!~C) is not brittle.
    threshold = 0.15
    a = _r(text="Мер міста відкрив новий парк культури і відпочинку вчора",
           url="https://a.ua/1", published_at="2026-07-16T06:00:00+00:00")
    b = _r(text="Мер міста відкрив новий стадіон для футболу спорту цього тижня",
           url="https://b.ua/1", published_at="2026-07-16T08:00:00+00:00")
    c = _r(text="Стадіон для футболу спорту прийме перший матч вже у суботу",
           url="https://c.ua/1", published_at="2026-07-16T10:00:00+00:00")
    recs = [a, b, c]
    out = cluster(recs, threshold)
    out_a, out_b, out_c = out

    assert len(out) == 3  # additivity: nothing dropped or duplicated

    assert out_a.cluster_id == out_b.cluster_id
    assert out_c.cluster_id != out_a.cluster_id

    assert out_a.cluster_size == 2 and out_b.cluster_size == 2
    assert out_c.cluster_size == 1

    for cid in {out_a.cluster_id, out_b.cluster_id, out_c.cluster_id}:
        members = [r for r in out if r.cluster_id == cid]
        assert sum(r.is_representative for r in members) == 1
