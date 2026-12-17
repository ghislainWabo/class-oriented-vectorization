"""Métriques (§3.2) : précision, F1, et P@N / MAP@N / F1@N pour la recommandation top-N."""
from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score


def classification_scores(y_true, y_pred) -> Dict[str, float]:
    return {
        # éq. (8) : ΣTP / Σ(TP+FP) sur toutes les classes = précision micro = accuracy
        "accuracy": 100 * accuracy_score(y_true, y_pred),
        "precision_macro": 100 * precision_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": 100 * f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def average_precision_at_n(rel) -> float:
    """éq. (11) : AP@N = (1/GTP) Σ P@k · rel@k, GTP = nb de pertinents dans le top-N."""
    rel = np.asarray(rel, dtype=float)
    hits = rel.sum()
    if hits == 0:
        return 0.0
    prec_at_k = np.cumsum(rel) / np.arange(1, len(rel) + 1)
    return float((prec_at_k * rel).sum() / hits)


def topn_scores(y_true, proba, classes, ns: Iterable[int] = (5, 10, 50)) -> Dict[str, float]:
    """Pour chaque classe (profil), classe les offres de test par probabilité décroissante."""
    y_true, proba, classes = np.asarray(y_true), np.asarray(proba), np.asarray(classes)
    present = [j for j, c in enumerate(classes) if (y_true == c).any()]
    out: Dict[str, float] = {}
    for n in ns:
        P, AP, F = [], [], []
        for j in present:
            c = classes[j]
            top = np.argsort(-proba[:, j], kind="stable")[:n]
            rel = (y_true[top] == c).astype(float)
            p = rel.mean() if len(rel) else 0.0
            r = rel.sum() / (y_true == c).sum()
            P.append(p)
            AP.append(average_precision_at_n(rel))
            F.append(2 * p * r / (p + r) if p + r > 0 else 0.0)
        out[f"P@{n}"] = 100 * float(np.mean(P))
        out[f"MAP@{n}"] = 100 * float(np.mean(AP))      # éq. (10)
        out[f"F1@{n}"] = 100 * float(np.mean(F))
    return out


def metric_names(ns: Iterable[int]) -> list[str]:
    ns = list(ns)
    return (["accuracy", "precision_macro", "f1_macro"]
            + [f"P@{n}" for n in ns] + [f"MAP@{n}" for n in ns] + [f"F1@{n}" for n in ns])
