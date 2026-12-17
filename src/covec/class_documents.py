"""Documents orientés classe (§2.3.3) : stratégies OC, ZIPF, OWDC et rééquilibrage e.

Rééquilibrage ``e`` quand une classe n'a pas K mots distincts :
  1 : duplication aléatoire de mots de la classe jusqu'à K ;
  2 : réduction aléatoire de tous les documents à la taille du plus petit ;
  3 : on laisse le déséquilibre.
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Dict, Hashable, List, Mapping, Sequence

Doc = Sequence[str]
Scores = Dict[str, float]
STRATEGIES = ("oc", "zipf", "owdc")


def class_term_counts(docs: Sequence[Doc], labels: Sequence[Hashable]) -> Dict[Hashable, Counter]:
    counts: Dict[Hashable, Counter] = {}
    for doc, label in zip(docs, labels):
        counts.setdefault(label, Counter()).update(doc)
    return counts


def _class_doc_stats(docs, labels):
    """Nombre d'offres par classe, et nombre d'offres de la classe contenant chaque mot."""
    n_docs: Counter = Counter()
    df: Dict[Hashable, Counter] = {}
    for doc, label in zip(docs, labels):
        n_docs[label] += 1
        df.setdefault(label, Counter()).update(set(doc))
    return n_docs, df


def score_oc(counts: Mapping[Hashable, Counter]) -> Dict[Hashable, Scores]:
    """OC : occurrences du mot dans la classe."""
    return {c: {w: float(f) for w, f in cnt.items()} for c, cnt in counts.items()}


def score_zipf(counts: Mapping[Hashable, Counter]) -> Dict[Hashable, Scores]:
    """ZIPF : fréquence × rang (constante de Zipf), normalisé dans la classe."""
    scores = {}
    for c, cnt in counts.items():
        ranked = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
        raw = {w: f * rank for rank, (w, f) in enumerate(ranked, start=1)}
        total = sum(raw.values()) or 1.0
        scores[c] = {w: v / total for w, v in raw.items()}
    return scores


def score_owdc(counts, docs=None, labels=None, variant: str = "dispersion") -> Dict[Hashable, Scores]:
    """OWDC.

    - ``dispersion`` (défaut) : occurrences dans la classe / nb de classes contenant le mot
      (conforme au texte et aux valeurs de la figure 3) ;
    - ``eq7`` : formule (7) littérale, occurrences × nb d'offres de la classe contenant le mot
      / nb d'offres de la classe.
    """
    if variant == "dispersion":
        n_classes_with: Counter = Counter()
        for cnt in counts.values():
            n_classes_with.update(cnt.keys())
        return {c: {w: f / n_classes_with[w] for w, f in cnt.items()} for c, cnt in counts.items()}
    if variant == "eq7":
        if docs is None or labels is None:
            raise ValueError("La variante eq7 nécessite docs et labels.")
        n_docs, df = _class_doc_stats(docs, labels)
        return {c: {w: f * df[c][w] / n_docs[c] for w, f in cnt.items()} for c, cnt in counts.items()}
    raise ValueError(f"Variante OWDC inconnue : {variant}")


def top_k(scores: Scores, k: int) -> List[str]:
    """Les k mots de plus haut score (départage alphabétique, déterministe)."""
    return [w for w, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def rebalance(class_docs: Mapping[Hashable, List[str]], k: int, e: int, rng: random.Random):
    if e == 1:
        out = {}
        for c, d in class_docs.items():
            d = list(d)
            if d and len(d) < k:
                d += rng.choices(d, k=k - len(d))
            out[c] = d
        return out
    if e == 2:
        m = min(len(d) for d in class_docs.values())
        return {c: [d[i] for i in sorted(rng.sample(range(len(d)), m))] for c, d in class_docs.items()}
    if e == 3:
        return {c: list(d) for c, d in class_docs.items()}
    raise ValueError(f"e doit valoir 1, 2 ou 3 (reçu {e})")


def build_class_documents(
    docs: Sequence[Doc],
    labels: Sequence[Hashable],
    strategy: str,
    k: int,
    e: int = 1,
    seed: int = 42,
    owdc_variant: str = "dispersion",
) -> Dict[Hashable, List[str]]:
    """Retourne {classe: document orienté classe}, les mots étant triés par score décroissant."""
    counts = class_term_counts(docs, labels)
    if strategy == "oc":
        scores = score_oc(counts)
    elif strategy == "zipf":
        scores = score_zipf(counts)
    elif strategy == "owdc":
        scores = score_owdc(counts, docs, labels, owdc_variant)
    else:
        raise ValueError(f"Stratégie inconnue : {strategy} (attendu : {STRATEGIES})")
    selected = {c: top_k(scores[c], k) for c in sorted(scores, key=str)}
    return rebalance(selected, k, e, random.Random(seed))


def round_robin_vocabulary(class_docs: Mapping[Hashable, Sequence[str]], p: int) -> List[str]:
    """Choisit au plus p mots, pris à tour de rôle dans chaque classe (par ordre de score)."""
    ordered = {c: list(dict.fromkeys(d)) for c, d in class_docs.items()}
    classes = sorted(ordered, key=str)
    longest = max((len(v) for v in ordered.values()), default=0)
    seen: set[str] = set()
    vocab: List[str] = []
    for i in range(longest):
        for c in classes:
            if i < len(ordered[c]) and ordered[c][i] not in seen:
                seen.add(ordered[c][i])
                vocab.append(ordered[c][i])
                if len(vocab) >= p:
                    return vocab
    return vocab
