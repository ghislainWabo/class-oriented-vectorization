#!/usr/bin/env python
"""Télécharge les jeux déclarés dans configs/datasets.yaml (Kaggle ou URL directe).
Pour les jeux 'manual', affiche simplement où les obtenir."""
import argparse
import shutil
import subprocess
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/datasets.yaml"))
    ap.add_argument("--only", nargs="*", help="noms des jeux à traiter")
    args = ap.parse_args()

    datasets = yaml.safe_load(open(args.config, encoding="utf-8"))
    for name, ds in datasets.items():
        if args.only and name not in args.only:
            continue
        raw_dir = ROOT / ds.get("raw_dir", f"data/raw/{name}")
        raw_dir.mkdir(parents=True, exist_ok=True)
        src = ds.get("source", "manual")

        if src == "kaggle":
            if not shutil.which("kaggle"):
                print(f"[{name}] CLI kaggle introuvable : pip install kaggle, puis ~/.kaggle/kaggle.json")
                continue
            print(f"[{name}] téléchargement Kaggle {ds['kaggle_id']} -> {raw_dir}")
            subprocess.run(["kaggle", "datasets", "download", "-d", ds["kaggle_id"],
                            "-p", str(raw_dir), "--unzip"], check=True)
        elif src == "url":
            target = raw_dir / ds.get("filename", Path(ds["url"]).name)
            print(f"[{name}] téléchargement {ds['url']} -> {target}")
            urllib.request.urlretrieve(ds["url"], target)
        else:
            print(f"[{name}] accès manuel : {ds.get('url', '')} {ds.get('note', '')}".strip())
            print(f"        placez les fichiers bruts dans {raw_dir.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
