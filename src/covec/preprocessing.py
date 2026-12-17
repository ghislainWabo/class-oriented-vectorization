"""Prétraitement (§2.2.1) : nettoyage, tokenisation, stopwords, stemming."""
from __future__ import annotations

import html
import re
from typing import Iterable, List, Sequence

from nltk.stem.snowball import SnowballStemmer

_TAG_RE = re.compile(r"<[^>]+>")
_TOKEN_RE = re.compile(r"[a-z0-9à-öø-ÿ+#]+")


def _load_stopwords(languages: Sequence[str]) -> set[str]:
    import nltk
    from nltk.corpus import stopwords

    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)
    words: set[str] = set()
    for lang in languages:
        words.update(stopwords.words(lang))
    return words


class Preprocessor:
    """Transforme des textes bruts en listes de radicaux (stems)."""

    def __init__(
        self,
        stem_language: str = "english",
        stopword_languages: Sequence[str] = ("english", "french"),
        min_token_len: int = 2,
        stem: bool = True,
    ) -> None:
        self.stopwords = _load_stopwords(stopword_languages)
        self.stemmer = SnowballStemmer(stem_language) if stem else None
        self.min_token_len = min_token_len
        self._cache: dict[str, str] = {}

    def _stem(self, token: str) -> str:
        if self.stemmer is None:
            return token
        stemmed = self._cache.get(token)
        if stemmed is None:
            stemmed = self._cache[token] = self.stemmer.stem(token)
        return stemmed

    def tokenize(self, text: str) -> List[str]:
        text = html.unescape(_TAG_RE.sub(" ", str(text))).lower()
        tokens = []
        for tok in _TOKEN_RE.findall(text):
            if len(tok) < self.min_token_len or tok in self.stopwords or tok.isdigit():
                continue
            tokens.append(self._stem(tok))
        return tokens

    def transform(self, texts: Iterable[str]) -> List[List[str]]:
        return [self.tokenize(t) for t in texts]
