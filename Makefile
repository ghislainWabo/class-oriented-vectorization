.RECIPEPREFIX = >
.PHONY: install install-tfm download prepare-nigham quick full summary test

install:
> pip install -r requirements.txt && pip install -e .

install-tfm:
> pip install -r requirements-tfm.txt

download:
> python scripts/download_datasets.py --only nigham

prepare-nigham:
> python scripts/prepare_dataset.py --input data/raw/nigham/jobs.tsv --text-cols Title Description Requirements --rules configs/label_rules/nigham.yaml --output data/processed/nigham.csv

quick:
> python scripts/run_experiment.py --dataset nigham --config configs/quick.yaml

full:
> python scripts/run_experiment.py --dataset nigham --config configs/default.yaml

summary:
> python scripts/summarize.py --dataset nigham

test:
> pytest -q
