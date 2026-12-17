"""Vérifie les sélections OC et OWDC de la figure 3 de l'article (K = 2)."""
import random

import numpy as np

from covec.class_documents import build_class_documents, rebalance, round_robin_vocabulary, top_k
from covec.vectorizers import ClassOrientedTfidf

CORPUS = {
    "C1": ["A I B I A K I B", "A A I A I L B L", "B B I I B A A L"],
    "C2": ["C C C I D I D I", "K C I K C I K C", "I D K D I K C I"],
    "C3": ["F F I F F I F F", "L I F L I F K E", "E E I E E I L L", "L I L I F E E L", "E L I I F F F F"],
    "C4": ["X Y X Y I X I Y", "X I X I X I X X", "I Y X X I Y X X", "I K Y I Y X I X", "K Y X X Y Y K I"],
}
DOCS = [d.split() for docs in CORPUS.values() for d in docs]
LABELS = [c for c, docs in CORPUS.items() for _ in docs]


def as_sets(class_docs):
    return {c: set(d) for c, d in class_docs.items()}


def test_oc_matches_figure_3():
    cd = build_class_documents(DOCS, LABELS, "oc", k=2, e=3)
    assert as_sets(cd) == {"C1": {"A", "I"}, "C2": {"I", "C"}, "C3": {"F", "I"}, "C4": {"X", "I"}}


def test_owdc_matches_figure_3():
    cd = build_class_documents(DOCS, LABELS, "owdc", k=2, e=3)
    assert as_sets(cd) == {"C1": {"A", "B"}, "C2": {"C", "D"}, "C3": {"F", "E"}, "C4": {"X", "Y"}}


def test_zipf_selects_b_and_i_for_c1():
    cd = build_class_documents(DOCS, LABELS, "zipf", k=2, e=3)
    assert set(cd["C1"]) == {"B", "I"}


def test_rebalancing_strategies():
    k = 10
    e1 = build_class_documents(DOCS, LABELS, "oc", k=k, e=1)
    assert all(len(d) == k for d in e1.values())
    e2 = build_class_documents(DOCS, LABELS, "oc", k=k, e=2)
    assert len({len(d) for d in e2.values()}) == 1
    e3 = build_class_documents(DOCS, LABELS, "oc", k=k, e=3)
    assert len({len(d) for d in e3.values()}) > 1


def test_round_robin_is_balanced_and_unique():
    cd = build_class_documents(DOCS, LABELS, "owdc", k=2, e=3)
    vocab = round_robin_vocabulary(cd, 4)
    assert len(vocab) == len(set(vocab)) == 4
    assert set(vocab) == {"A", "C", "F", "X"}  # le meilleur mot de chaque classe


def test_class_oriented_tfidf_shape():
    vec = ClassOrientedTfidf(P=8, K=2, strategy="owdc", e=3).fit(DOCS, LABELS)
    X = vec.transform(DOCS)
    assert X.shape == (len(DOCS), 8)
    assert np.isfinite(X.toarray()).all()


def test_top_k_and_rebalance_basics():
    assert top_k({"a": 1, "b": 3, "c": 2}, 2) == ["b", "c"]
    out = rebalance({"x": ["a"], "y": ["a", "b", "c"]}, 3, 1, random.Random(0))
    assert len(out["x"]) == 3
