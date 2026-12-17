"""Une expérience = une vectorisation, puis l'entraînement et l'évaluation d'un modèle."""
from __future__ import annotations

import time
from typing import Optional

from .data import Split
from .metrics import classification_scores, topn_scores
from .models import make_model
from .vectorizers import make_vectorizer

TECH_LABEL = {"tfidf": "TFIDF", "d2v": "D2V"}


def system_name(model: str, technique: str, strategy: str) -> str:
    return f"{model.upper()}-{TECH_LABEL[technique]}-{strategy.upper()}"


def vectorize(split: Split, *, strategy: str, technique: str, P: int,
              K: Optional[int], e: Optional[int], cfg: dict):
    t0 = time.perf_counter()
    vec = make_vectorizer(strategy, technique, P=P, K=K, e=e, seed=cfg["seed"],
                          owdc_variant=cfg.get("owdc_variant", "dispersion"),
                          d2v_params=cfg.get("doc2vec"))
    vec.fit(split.train_docs, split.train_y)
    Xtr, Xte = vec.transform(split.train_docs), vec.transform(split.test_docs)
    return Xtr, Xte, time.perf_counter() - t0


def evaluate(Xtr, Xte, split: Split, model_name: str, technique: str, cfg: dict) -> dict:
    t0 = time.perf_counter()
    model = make_model(model_name, technique, cfg["seed"], cfg.get("tfm"))
    model.fit(Xtr, split.train_y)
    y_pred = model.predict(Xte)
    proba = model.predict_proba(Xte)
    scores = classification_scores(split.test_y, y_pred)
    scores.update(topn_scores(split.test_y, proba, model.classes_, cfg["top_n"]))
    scores["fit_s"] = time.perf_counter() - t0
    return scores
