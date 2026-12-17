#!/usr/bin/env python
"""Convertit un fichier brut (csv/tsv) au format canonique text,label.

L'étiquette vient soit d'une colonne (--label-col), soit de règles regex (--rules).
La lecture se fait par blocs pour supporter les gros fichiers Kaggle."""
import argparse
import re
from pathlib import Path

import pandas as pd
import yaml


def load_rules(path):
    spec = yaml.safe_load(open(path, encoding="utf-8"))
    compiled = [(label, [re.compile(p, re.I) for p in pats]) for label, pats in spec["classes"].items()]
    return spec["column"], compiled


def apply_rules(value, compiled):
    value = str(value)
    for label, patterns in compiled:
        if any(p.search(value) for p in patterns):
            return label
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--text-cols", nargs="+", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--label-col")
    g.add_argument("--rules")
    ap.add_argument("--sep", default=None, help="séparateur (défaut : selon l'extension)")
    ap.add_argument("--encoding", default="utf-8")
    ap.add_argument("--max-per-class", type=int, default=None)
    args = ap.parse_args()

    sep = args.sep or ("\t" if args.input.endswith(".tsv") else ",")
    rule_col, compiled = load_rules(args.rules) if args.rules else (None, None)
    usecols = list(dict.fromkeys(args.text_cols + [args.label_col or rule_col]))

    parts = []
    reader = pd.read_csv(args.input, sep=sep, usecols=usecols, encoding=args.encoding,
                         on_bad_lines="skip", chunksize=50_000, dtype=str)
    for chunk in reader:
        if compiled:
            chunk["label"] = chunk[rule_col].map(lambda v: apply_rules(v, compiled))
        else:
            chunk["label"] = chunk[args.label_col]
        chunk = chunk.dropna(subset=["label"])
        chunk["text"] = chunk[args.text_cols].fillna("").agg(" ".join, axis=1)
        parts.append(chunk[["text", "label"]])

    df = pd.concat(parts, ignore_index=True)
    df = df[df["text"].str.strip().astype(bool)].drop_duplicates("text")
    if args.max_per_class:
        df = df.groupby("label", group_keys=False).head(args.max_per_class)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"{len(df)} offres écrites dans {args.output}")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
