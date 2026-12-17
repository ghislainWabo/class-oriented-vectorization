"""Vectoriseurs BASIC (tout le corpus) et orientés classe, avec TF-IDF et Doc2Vec."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .class_documents import build_class_documents, round_robin_vocabulary


def _identity(doc):
    """Les documents sont déjà tokenisés (fonction picklable, pas de lambda)."""
    return doc


# ---------------------------------------------------------------- TF-IDF
class BasicTfidf:
    def __init__(self, P: int):
        self.P = P

    def fit(self, docs, labels=None):
        self.vec_ = TfidfVectorizer(analyzer=_identity, max_features=self.P).fit(docs)
        return self

    def transform(self, docs):
        return self.vec_.transform(docs)


class ClassOrientedTfidf:
    def __init__(self, P: int, K: int, strategy: str, e: int = 1, seed: int = 42,
                 owdc_variant: str = "dispersion"):
        self.P, self.K, self.strategy, self.e = P, K, strategy, e
        self.seed, self.owdc_variant = seed, owdc_variant

    def fit(self, docs, labels):
        self.class_docs_ = build_class_documents(
            docs, labels, self.strategy, self.K, self.e, self.seed, self.owdc_variant)
        vocab = round_robin_vocabulary(self.class_docs_, self.P)
        self.vec_ = TfidfVectorizer(analyzer=_identity, vocabulary=vocab)
        self.vec_.fit([self.class_docs_[c] for c in sorted(self.class_docs_, key=str)])
        return self

    def transform(self, docs):
        return self.vec_.transform(docs)


# ---------------------------------------------------------------- Doc2Vec
class _Doc2VecBase:
    def __init__(self, P: int, seed: int = 42, dm: int = 0, epochs: int = 20,
                 window: int = 5, min_count: int = 1, workers: int = 4):
        self.P, self.seed, self.dm, self.epochs = P, seed, dm, epochs
        self.window, self.min_count, self.workers = window, min_count, workers

    def _train(self, docs: Sequence[Sequence[str]], extra=()):
        from gensim.models.doc2vec import Doc2Vec, TaggedDocument

        tagged = [TaggedDocument(list(d), [f"d{i}"]) for i, d in enumerate(docs) if d]
        tagged += list(extra)
        self.model_ = Doc2Vec(vector_size=self.P, dm=self.dm, window=self.window,
                              min_count=self.min_count, workers=self.workers,
                              epochs=self.epochs, seed=self.seed)
        self.model_.build_vocab(tagged)
        self.model_.train(tagged, total_examples=len(tagged), epochs=self.epochs)

    def _infer(self, docs):
        known = self.model_.wv.key_to_index
        out = np.zeros((len(docs), self.P), dtype=np.float32)
        for i, d in enumerate(docs):
            d = [w for w in d if w in known]
            if d:
                out[i] = self.model_.infer_vector(d, epochs=self.epochs)
        return out


class BasicDoc2Vec(_Doc2VecBase):
    def fit(self, docs, labels=None):
        self._train(docs)
        return self

    def transform(self, docs):
        return self._infer(docs)


class ClassOrientedDoc2Vec(_Doc2VecBase):
    def __init__(self, P: int, K: int, strategy: str, e: int = 1, seed: int = 42,
                 owdc_variant: str = "dispersion", **d2v):
        super().__init__(P, seed=seed, **d2v)
        self.K, self.strategy, self.e, self.owdc_variant = K, strategy, e, owdc_variant

    def _filter(self, docs):
        return [[w for w in d if w in self.vocab_] for d in docs]

    def fit(self, docs, labels):
        from gensim.models.doc2vec import TaggedDocument

        self.class_docs_ = build_class_documents(
            docs, labels, self.strategy, self.K, self.e, self.seed, self.owdc_variant)
        self.vocab_ = {w for d in self.class_docs_.values() for w in d}
        extra = [TaggedDocument(list(d), [f"class::{c}"]) for c, d in self.class_docs_.items() if d]
        self._train(self._filter(docs), extra)
        return self

    def transform(self, docs):
        return self._infer(self._filter(docs))


# ---------------------------------------------------------------- Fabrique
def make_vectorizer(strategy: str, technique: str, P: int, K: Optional[int] = None,
                    e: Optional[int] = None, seed: int = 42, owdc_variant: str = "dispersion",
                    d2v_params: Optional[dict] = None):
    d2v_params = d2v_params or {}
    if strategy == "basic":
        if technique == "tfidf":
            return BasicTfidf(P)
        if technique == "d2v":
            return BasicDoc2Vec(P, seed=seed, **d2v_params)
    else:
        if K is None or e is None:
            raise ValueError("K et e sont requis pour une stratégie orientée classe.")
        if technique == "tfidf":
            return ClassOrientedTfidf(P, K, strategy, e, seed, owdc_variant)
        if technique == "d2v":
            return ClassOrientedDoc2Vec(P, K, strategy, e, seed, owdc_variant, **d2v_params)
    raise ValueError(f"Combinaison inconnue : {strategy}/{technique}")
