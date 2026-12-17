#!/usr/bin/env python
"""Lance la grille : technique × stratégie × (K, P, e) × modèle.
La vectorisation est calculée une fois puis partagée entre les modèles.
Une exécution interrompue reprend à partir de results.csv."""
import argparse
import csv
import itertools
import sys
import traceback
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from covec.data import load_and_split  # noqa: E402
from covec.metrics import metric_names  # noqa: E402
from covec.pipeline import evaluate, system_name, vectorize  # noqa: E402
from covec.preprocessing import Preprocessor  # noqa: E402

KEY = ["strategy", "technique", "model", "K", "P", "e"]


def vector_configs(cfg):
    g = cfg["grid"]
    for tech in cfg["techniques"]:
        for strat in cfg["strategies"]:
            if strat == "basic":
                for P in g["P"]:
                    yield {"strategy": "basic", "technique": tech, "K": "", "P": P, "e": ""}
            else:
                for K, P, e in itertools.product(g["K"], g["P"], g["e"]):
                    yield {"strategy": strat, "technique": tech, "K": K, "P": P, "e": e}


def row_key(d):
    return tuple(str(d[k]) for k in KEY)


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--datasets", default="configs/datasets.yaml")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--techniques", nargs="*")
    ap.add_argument("--strategies", nargs="*")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(resolve(args.config), encoding="utf-8"))
    for k in ("models", "techniques", "strategies"):
        if getattr(args, k):
            cfg[k] = getattr(args, k)
    ds = yaml.safe_load(open(resolve(args.datasets), encoding="utf-8"))[args.dataset]

    pp = cfg["preprocessing"]
    pre = Preprocessor(pp["stem_language"], pp["stopword_languages"], pp["min_token_len"])
    data_path = resolve(ds["processed"])
    if not data_path.exists():
        sys.exit(f"{data_path} introuvable : voir DATASETS.md")
    split = load_and_split(data_path, pre, cfg["test_size"], cfg["seed"],
                           cache=data_path.with_suffix(".tokens.pkl"))
    print(f"{args.dataset} : {len(split.train_docs)} train / {len(split.test_docs)} test")

    out_csv = resolve(args.out) / args.dataset / "results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = KEY + ["system", "vectorize_s", "fit_s"] + metric_names(cfg["top_n"])
    done = set()
    if out_csv.exists():
        with open(out_csv, newline="") as f:
            done = {row_key(r) for r in csv.DictReader(f)}

    new_file = not out_csv.exists()
    with open(out_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            writer.writeheader()
        for vc in vector_configs(cfg):
            todo = [m for m in cfg["models"] if row_key({**vc, "model": m}) not in done]
            if not todo:
                continue
            try:
                Xtr, Xte, vs = vectorize(split, strategy=vc["strategy"], technique=vc["technique"],
                                         P=vc["P"], K=vc["K"] or None, e=vc["e"] or None, cfg=cfg)
            except Exception:
                print(f"Échec de la vectorisation {vc}\n{traceback.format_exc()}")
                continue
            for m in todo:
                try:
                    res = evaluate(Xtr, Xte, split, m, vc["technique"], cfg)
                except Exception:
                    print(f"Échec de {m} sur {vc}\n{traceback.format_exc()}")
                    continue
                name = system_name(m, vc["technique"], vc["strategy"])
                writer.writerow({**vc, "model": m, "system": name, "vectorize_s": round(vs, 2), **res})
                f.flush()
                print(f"{name:<20} K={vc['K']!s:<5} P={vc['P']:<5} e={vc['e']!s:<2} "
                      f"P@10={res['P@10']:.2f} MAP@10={res['MAP@10']:.2f} F1@10={res['F1@10']:.2f}")


if __name__ == "__main__":
    main()
