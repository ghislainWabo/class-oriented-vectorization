#!/usr/bin/env python
"""Produit les équivalents des figures 5 à 10 à partir de results/<dataset>/results.csv."""
import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TECH = {"tfidf": "TFIDF", "d2v": "D2V"}
STRATS = ["basic", "oc", "zipf", "owdc"]


def to_markdown(df: pd.DataFrame) -> str:
    def fmt(v):
        if isinstance(v, float):
            return "" if pd.isna(v) else f"{v:.2f}"
        return str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    return "\n".join(lines)


def best_table(df, metrics):
    """Meilleur score par système et par métrique, et amélioration relative vs BASIC (figures 5 à 7)."""
    rows = []
    for (model, tech), g in df.groupby(["model", "technique"], sort=False):
        base = g[g.strategy == "basic"]
        if base.empty:
            continue
        base_best = {m: base[m].max() for m in metrics}
        for s in STRATS:
            gs = g[g.strategy == s]
            if gs.empty:
                continue
            row = {"system": f"{model.upper()}-{TECH[tech]}-{s.upper()}"}
            for m in metrics:
                v = gs[m].max()
                row[m] = v
                row[f"{m} imp"] = (float("nan") if s == "basic" or not base_best[m]
                                   else (v - base_best[m]) / base_best[m] * 100)
            rows.append(row)
    return pd.DataFrame(rows)


def winners_table(df, metrics):
    """Stratégie gagnante par bloc, ou '>' si BASIC reste meilleur (figure 8)."""
    rows = []
    for (model, tech), g in df.groupby(["model", "technique"], sort=False):
        row = {"system": f"{model.upper()}-{TECH[tech]}"}
        for m in metrics:
            base = g[g.strategy == "basic"][m].max()
            cands = {s: g[g.strategy == s][m].max() for s in ("oc", "zipf", "owdc")
                     if (g.strategy == s).any()}
            if not cands or pd.isna(base):
                row[m] = ""
                continue
            s, v = max(cands.items(), key=lambda kv: kv[1])
            row[m] = ">" if v <= base else f"{s.upper()} {(v - base) / base * 100:.1f}"
        rows.append(row)
    return pd.DataFrame(rows)


def plot_param(df, param, metrics, out_dir):
    """Courbes de performance en fonction de K ou de P, au meilleur des autres paramètres (figures 9 et 10)."""
    sub = df[df.strategy != "basic"].copy()
    if sub.empty:
        return
    sub[param] = pd.to_numeric(sub[param])
    techs = list(sub.technique.unique())
    fig, axes = plt.subplots(len(metrics), len(techs), figsize=(6 * len(techs), 3.5 * len(metrics)),
                             squeeze=False)
    for j, tech in enumerate(techs):
        for i, m in enumerate(metrics):
            ax = axes[i][j]
            for (model, s), g in sub[sub.technique == tech].groupby(["model", "strategy"]):
                curve = g.groupby(param)[m].max().sort_index()
                ax.plot(curve.index, curve.values, marker="o", ms=3, label=f"{model.upper()}_{s.upper()}")
            ax.set_title(f"{TECH[tech]} — {m}")
            ax.set_xlabel(param)
            ax.grid(alpha=0.3)
    axes[0][-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / f"performance_vs_{param}.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--top-n", nargs="+", type=int, default=[5, 10, 50])
    args = ap.parse_args()

    res_dir = ROOT / args.results / args.dataset
    df = pd.read_csv(res_dir / "results.csv")
    metrics = ([f"P@{n}" for n in args.top_n] + [f"MAP@{n}" for n in args.top_n]
               + [f"F1@{n}" for n in args.top_n])

    best, winners = best_table(df, metrics), winners_table(df, metrics)
    report = (f"# Résultats — {args.dataset}\n\n## Meilleurs scores et amélioration vs BASIC (%)\n\n"
              f"{to_markdown(best)}\n\n## Stratégie gagnante par bloc\n\n{to_markdown(winners)}\n")
    (res_dir / "summary.md").write_text(report, encoding="utf-8")

    fig_dir = res_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    top10 = ["P@10", "MAP@10", "F1@10"]
    plot_param(df, "K", top10, fig_dir)
    plot_param(df, "P", top10, fig_dir)
    print(report)
    print(f"Figures écrites dans {fig_dir}")


if __name__ == "__main__":
    main()
