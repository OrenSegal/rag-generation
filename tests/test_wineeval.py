from pathlib import Path

import pytest

import wineeval as w

rows = w.load_corpus(Path(__file__).parent / "fixture.csv")


def test_labels_match_all_filters_case_insensitively():
    assert w.relevant(rows, {"region": "argentina"}) == {0, 1}
    assert w.relevant(rows, {"region": "Argentina", "name": "Catena"}) == {0}
    assert w.relevant(rows, {"variety": "Sparkling"}) == {3}
    # labels come from metadata fields, not notes: row 4 mentions Argentina only in its notes
    assert 4 not in w.relevant(rows, {"region": "Argentina"})


def test_a_list_filter_matches_any_of_its_values():
    assert w.relevant(rows, {"region": ["Chile", "Austria"]}) == {2, 4}
    assert w.relevant(rows, {"region": ["Mendoza", "Chile"], "name": "Malbec"}) == {0, 1}
    assert w.query_kind("Maipo reds", {"region": ["Mendoza", "Maipo Valley"]}) == "literal"


def test_independent_groups_joins_queries_that_share_a_row():
    assert w.independent_groups([{1, 2}, {3}, {2, 4}, {5}, {4, 5}]) == 2


def test_query_kind():
    assert w.query_kind("Malbec from Mendoza", {"region": "Mendoza"}) == "literal"
    assert w.query_kind("Argentinian red", {"region": "Argentina", "variety": "Red Wine"}) == "paraphrase"
    assert w.query_kind("bubbly", {"variety": "Sparkling & Champagne"}) == "paraphrase"


def test_recall_is_capped_by_relevant_set_size():
    assert w.recall_at_k([0, 9, 1], {0, 1}, 5) == 1.0
    assert w.recall_at_k([0, 9, 1], {0, 1}, 2) == 0.5
    assert w.recall_at_k(list(range(10)), set(range(100)), 5) == 1.0
    assert w.recall_at_k([7, 8], {0}, 2) == 0.0


def test_reciprocal_rank():
    assert w.reciprocal_rank([5, 3, 1], {1, 3}) == 0.5
    assert w.reciprocal_rank([5, 3, 1], {9}) == 0.0


def test_rrf():
    # b is 1st and 2nd: beats a (1st and 3rd) and c (only in one list)
    assert w.rrf([["a", "b", "c"], ["b", "d", "a"]], k=60) == ["b", "a", "d", "c"]
    assert w.rrf([[2, 1], [1, 2]]) == [1, 2]  # exact tie broken by id


def test_bm25_ranks_the_matching_doc_first():
    bm = w.BM25([w.doc_text(r) for r in rows])
    assert w.rank(bm.scores("Maipo Valley"))[0] == 2
    assert w.rank(bm.scores("brioche"))[0] == 3
    assert not bm.scores("zzz").any()


def test_bootstrap_ci_brackets_the_mean():
    lo, hi = w.bootstrap_ci([0, 1] * 20)
    assert lo < 0.5 < hi
    assert w.bootstrap_ci([0.3] * 10) == pytest.approx((0.3, 0.3))


def test_every_query_in_the_real_set_has_labels():
    import json
    qs = json.loads((w.ROOT / "queries.json").read_text())
    corpus = w.load_corpus()
    assert 40 <= len(qs) <= 60
    assert all(w.relevant(corpus, q["filters"]) for q in qs)


def test_bm25_reproduces_the_published_row():
    # BM25 is deterministic and needs no model, so the README/results.md BM25 numbers can be checked in CI
    import json
    corpus = w.load_corpus()
    qs = json.loads((w.ROOT / "queries.json").read_text())
    bm = w.BM25([w.doc_text(r) for r in corpus])
    runs = [w.rank(bm.scores(q["q"])) for q in qs]
    rels = [w.relevant(corpus, q["filters"]) for q in qs]
    got = {m: round(sum(f(r, rel) for r, rel in zip(runs, rels)) / len(qs), 2) for m, f in w.METRICS.items()}
    assert got == {"capped recall@5": 0.66, "capped recall@10": 0.66, "MRR": 0.71}
    assert "| BM25 | 0.66 (0.55 to 0.77) | 0.66 (0.55 to 0.77) | 0.71 (0.59 to 0.82) |" in (w.ROOT / "results.md").read_text()


def test_results_md_is_rebuilt_from_the_committed_per_query_scores():
    # every row and interval in results.md, dense and hybrid included, without the model
    import json
    saved = json.loads((w.ROOT / "scores.json").read_text())
    assert (w.ROOT / "results.md").read_text() == w.render(saved["header"], saved["kinds"], saved["scores"], saved["ablations"])
    qs = json.loads((w.ROOT / "queries.json").read_text())
    assert saved["queries"] == [q["q"] for q in qs]
    assert saved["kinds"] == [w.query_kind(q["q"], q["filters"]) for q in qs]
    assert set(saved["scores"]) == {"BM25", "dense (all-MiniLM-L6-v2)", "hybrid (RRF, k=60)"}
    assert set(saved["ablations"]) == set(w.ABLATIONS)


def test_ablation_indexes_leave_out_what_they_say():
    row = rows[0]
    assert row["notes"] not in w.ABLATIONS["metadata only (name | region | variety)"](row)
    assert row["region"] not in w.ABLATIONS["notes only"](row)


def test_committed_bm25_scores_match_a_fresh_bm25_run():
    import json
    saved = json.loads((w.ROOT / "scores.json").read_text())
    corpus = w.load_corpus()
    qs = json.loads((w.ROOT / "queries.json").read_text())
    bm = w.BM25([w.doc_text(r) for r in corpus])
    for q, *got in zip(qs, *(saved["scores"]["BM25"][m] for m in w.METRICS)):
        r, rel = w.rank(bm.scores(q["q"])), w.relevant(corpus, q["filters"])
        assert got == [f(r, rel) for f in w.METRICS.values()]


def test_holm_adjusts_and_keeps_order():
    assert w.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert w.holm([0.5, 0.9]) == [1.0, 1.0]


def test_sign_flip_p():
    assert w.sign_flip_p([0.2] * 12) < 0.001  # all twelve queries move the same way
    assert w.sign_flip_p([0.2, -0.2] * 6) == pytest.approx(1.0)
    assert w.sign_flip_p([0.0] * 5) == pytest.approx(1.0)


def test_mde_shrinks_with_more_queries():
    assert w.mde([0.0, 1.0] * 10) > w.mde([0.0, 1.0] * 40)


def test_main_writes_results_only_when_the_dense_model_ran(tmp_path, monkeypatch):
    (tmp_path / "queries.json").write_text((w.ROOT / "queries.json").read_text())
    monkeypatch.setattr(w, "ROOT", tmp_path)  # load_corpus keeps the real CSV as its default path
    monkeypatch.setattr(w, "dense_rankings", lambda docs, queries: None)
    w.main()
    assert {p.name for p in tmp_path.iterdir()} == {"queries.json"}
    monkeypatch.setattr(w, "dense_rankings", lambda docs, queries: [list(range(len(docs)))] * len(queries))
    w.main()
    assert {p.name for p in tmp_path.iterdir()} == {"queries.json", "results.md", "scores.json"}


def test_readme_counts_distinct_label_sets_by_the_rows_they_select():
    # two different filters can select the same rows, so counting filters overstates it
    import json
    from collections import Counter
    corpus = w.load_corpus()
    qs = json.loads((w.ROOT / "queries.json").read_text())
    sets = Counter(frozenset(w.relevant(corpus, q["filters"])) for q in qs)
    twice = sum(c == 2 for c in sets.values())
    readme = " ".join((w.ROOT / "README.md").read_text().split())
    assert f"{len(qs)} queries over {len(sets)} distinct label sets ({twice} sets are queried twice)" in readme
