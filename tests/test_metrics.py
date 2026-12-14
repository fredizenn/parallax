from parallax.evaluation.bootstrap import mean_ci, paired_diff_ci
from parallax.evaluation.metrics import doc_ranking, mrr, ndcg_at, norm_id, recall_at


def test_doc_level_ranking_uses_best_chunk():
    hits = [{"doc_id": "pmc:PMC1"}, {"doc_id": "pmc:PMC1"}, {"doc_id": "ctgov:NCT00000001"}]
    assert doc_ranking(hits) == ["PMC1", "NCT00000001"]
    assert norm_id("NCT00000001") == norm_id("ctgov:NCT00000001")


def test_metrics_by_hand():
    r, g = ["A", "B", "C"], {"B", "C"}
    assert recall_at(r, g, 1) == 0 and recall_at(r, g, 3) == 1
    assert mrr(r, g) == 0.5
    assert round(ndcg_at(r, g, 3), 4) == round((1 / 1.585 + 1 / 2) / (1 + 1 / 1.585), 4)


def test_bootstrap_ci_contains_mean():
    m, lo, hi = mean_ci([0, 1, 1, 0, 1])
    assert lo <= m <= hi and m == 0.6
    d, lo, hi = paired_diff_ci([1, 1, 1], [0, 0, 0])
    assert d == lo == hi == 1