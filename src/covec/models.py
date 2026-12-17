"""Classifieurs (§2.1.3) : Decision Tree, Naive Bayes, SVM, Transformer (TFM)."""
from __future__ import annotations

import math

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


def _dense(X) -> np.ndarray:
    if hasattr(X, "toarray"):
        X = X.toarray()
    return np.asarray(X, dtype=np.float32)


def _build_transformer(n_features, n_classes, patch_size, d_model, num_heads, ff_dim, dropout):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    class PositionEmbedding(layers.Layer):
        def __init__(self, seq_len, dim, **kw):
            super().__init__(**kw)
            self.seq_len = seq_len
            self.emb = layers.Embedding(seq_len, dim)

        def call(self, x):
            return x + self.emb(tf.range(self.seq_len))

    # Le vecteur de taille P est découpé en patchs, qui forment une séquence de tokens
    patch = min(patch_size, max(1, n_features // 4))
    seq_len = math.ceil(n_features / patch)
    pad = seq_len * patch - n_features

    inputs = keras.Input(shape=(n_features,))
    x = layers.Reshape((n_features, 1))(inputs)
    if pad:
        x = layers.ZeroPadding1D((0, pad))(x)
    x = layers.Reshape((seq_len, patch))(x)
    x = layers.Dense(d_model)(x)
    x = PositionEmbedding(seq_len, d_model)(x)

    attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=max(1, d_model // num_heads),
                                     dropout=dropout)(x, x)
    x = layers.LayerNormalization(epsilon=1e-6)(layers.Add()([x, layers.Dropout(dropout)(attn)]))
    ff = layers.Dense(ff_dim, activation="relu")(x)
    ff = layers.Dense(d_model)(ff)
    x = layers.LayerNormalization(epsilon=1e-6)(layers.Add()([x, layers.Dropout(dropout)(ff)]))

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(ff_dim, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


class TransformerClassifier:
    """Interface type scikit-learn autour d'un petit transformer Keras."""

    def __init__(self, patch_size=16, d_model=64, num_heads=4, ff_dim=128, dropout=0.1,
                 epochs=40, batch_size=32, seed=42, verbose=0):
        self.patch_size, self.d_model, self.num_heads = patch_size, d_model, num_heads
        self.ff_dim, self.dropout, self.epochs = ff_dim, dropout, epochs
        self.batch_size, self.seed, self.verbose = batch_size, seed, verbose

    def fit(self, X, y):
        import tensorflow as tf

        tf.keras.utils.set_random_seed(self.seed)
        X = _dense(X)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.model_ = _build_transformer(X.shape[1], len(self.classes_), self.patch_size,
                                         self.d_model, self.num_heads, self.ff_dim, self.dropout)
        self.model_.fit(X, y_idx, epochs=self.epochs, batch_size=self.batch_size,
                        verbose=self.verbose)
        return self

    def predict_proba(self, X):
        return self.model_.predict(_dense(X), batch_size=256, verbose=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def make_model(name: str, technique: str, seed: int = 42, tfm_params: dict | None = None):
    if name == "dt":
        return DecisionTreeClassifier(random_state=seed)
    if name == "nb":
        # MultinomialNB exige des valeurs positives (TF-IDF) ; Doc2Vec produit des réels signés
        return MultinomialNB() if technique == "tfidf" else GaussianNB()
    if name == "svm":
        return CalibratedClassifierCV(LinearSVC(random_state=seed, dual="auto"), cv=3)
    if name == "tfm":
        return TransformerClassifier(seed=seed, **(tfm_params or {}))
    raise ValueError(f"Modèle inconnu : {name}")
