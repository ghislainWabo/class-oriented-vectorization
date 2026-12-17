import numpy as np

from covec.metrics import average_precision_at_n, classification_scores, topn_scores


def test_average_precision():
    assert average_precision_at_n([1, 1, 0]) == 1.0
    assert average_precision_at_n([0, 1]) == 0.5
    assert average_precision_at_n([0, 0]) == 0.0


def test_topn_perfect_ranking():
    y = np.array(["a", "a", "b", "b"])
    proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]])
    s = topn_scores(y, proba, np.array(["a", "b"]), ns=[2])
    assert s["P@2"] == 100 and s["MAP@2"] == 100 and s["F1@2"] == 100


def test_classification_scores():
    s = classification_scores(["a", "b", "b"], ["a", "b", "a"])
    assert round(s["accuracy"], 2) == 66.67
