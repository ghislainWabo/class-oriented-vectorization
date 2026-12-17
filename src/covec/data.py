"""Chargement des jeux préparés (text,label) et découpage 70/30."""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .preprocessing import Preprocessor


@dataclass
class Split:
    train_docs: List[List[str]]
    train_y: np.ndarray
    test_docs: List[List[str]]
    test_y: np.ndarray


def load_processed(path: str | Path, text_col: str = "text", label_col: str = "label"):
    df = pd.read_csv(path).dropna(subset=[text_col, label_col])
    return df[text_col].astype(str).tolist(), df[label_col].astype(str).to_numpy()


def load_and_split(
    path: str | Path,
    preprocessor: Preprocessor,
    test_size: float = 0.3,
    seed: int = 42,
    cache: Optional[str | Path] = None,
) -> Split:
    """Prétraite (avec cache optionnel des tokens) puis fait un split stratifié."""
    if cache and Path(cache).exists():
        with open(cache, "rb") as f:
            docs, labels = pickle.load(f)
    else:
        texts, labels = load_processed(path)
        docs = preprocessor.transform(texts)
        keep = [i for i, d in enumerate(docs) if d]          # retire les offres vides
        docs, labels = [docs[i] for i in keep], labels[keep]
        if cache:
            with open(cache, "wb") as f:
                pickle.dump((docs, labels), f)

    tr_d, te_d, tr_y, te_y = train_test_split(
        docs, labels, test_size=test_size, stratify=labels, random_state=seed
    )
    return Split(tr_d, np.asarray(tr_y), te_d, np.asarray(te_y))
