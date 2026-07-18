from monitor.models import Record
from monitor.textnorm import canonical_url, comparison_text, text_hash, exact_pairs, matches_keywords


def test_canonical_url_strips_utm_fragment_slash():
    a = canonical_url("https://x.ua/news/a/?utm_source=fb&id=7#top")
    b = canonical_url("https://x.ua/news/a?id=7")
    assert a == b


def test_comparison_text_lowercases_and_strips_noise():
    out = comparison_text("Нова ПОШТА!!! 🚚 https://t.me/x  Читайте також: підпишись")
    assert "🚚" not in out and "https" not in out
    assert out == out.lower()
    assert "нова пошта" in out


def test_exact_pairs_by_url_and_hash():
    recs = [
        Record(url="https://x.ua/a?utm_source=fb", text="Нова пошта відкрила відділення"),
        Record(url="https://x.ua/a", text="інший зовсім текст тут"),          # same URL as [0]
        Record(url="https://y.ua/b", text="Нова пошта  відкрила  відділення"),  # same text as [0]
        Record(url="https://z.ua/c", text="геть інша новина про щось"),
    ]
    pairs = exact_pairs(recs)
    assert (0, 1) in pairs   # url match
    assert (0, 2) in pairs   # text-hash match
    assert (0, 3) not in pairs and (2, 3) not in pairs


def test_matches_keywords_word_boundary_not_substring():
    kw = ["НП", "дія", "Нова пошта"]
    # whole-word / phrase matches
    assert matches_keywords("Коротко: НП розширює мережу", kw)
    assert matches_keywords("завантажте застосунок Дія сьогодні", kw)
    assert matches_keywords("сьогодні Нова   пошта відкрила", kw)  # phrase, extra spaces ok
    # substring NON-matches (the false-positive class)
    assert not matches_keywords("у принципі все добре", kw)     # 'НП' inside 'принципі'
    assert not matches_keywords("це велика подія і надія", kw)  # 'дія' inside 'подія'/'надія'
    assert not matches_keywords("зовсім інша новина", kw)
