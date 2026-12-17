# Class-Oriented Text Vectorization — classification d'offres d'emploi

Réimplémentation de l'article :

> G. Wabo Tatchum, A. J. Nzekon Nzeko'o, F. Sosso Makembe, X. Youh Djam,
> *Class-Oriented Text Vectorization for Text Classification: Case Study of Job Offer Classification*,
> Journal of Computer Science and Engineering (JCSE), vol. 5, n° 2, pp. 116–136, août 2024.

## L'idée

En vectorisation classique, les mots-clés (features) sont extraits de **tout le corpus**. Ils distinguent
donc les documents entre eux, pas les classes. Les classes sous-représentées sont aussi noyées.

La vectorisation orientée classe ajoute une étape :

1. pour chaque classe, on construit un **document orienté classe** de taille K, formé des mots qui la caractérisent ;
2. le vectoriseur (TF-IDF ou Doc2Vec) est appris sur cette collection de documents de classe ;
3. chaque offre est projetée dans cet espace de dimension P, puis classée.

```mermaid
flowchart LR
    A[Offres d'emploi] --> B[Prétraitement<br/>tokenisation, stopwords, stemming]
    B --> C[Documents orientés classe<br/>OC / ZIPF / OWDC]
    C --> D{TF-IDF ou Doc2Vec}
    D --> E[Classifieur<br/>DT / NB / SVM / TFM]
    E --> F[Évaluation<br/>Précision, MAP, F1 @ top-N]
```

Les trois stratégies de construction des documents de classe :

| Stratégie | Score d'un mot *m* dans la classe *c* |
|---|---|
| **OC** (Occurrence Count) | nombre d'occurrences de *m* dans *c* |
| **ZIPF** | fréquence × rang de Zipf dans *c*, normalisé |
| **OWDC** (Occurrences Weighted by the Dispersion in Class) | occurrences de *m* dans *c* / nombre de classes contenant *m* |

## Installation

```bash
git clone https://github.com/<vous>/class-oriented-vectorization.git
cd class-oriented-vectorization
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-tfm.txt   # optionnel : modèle Transformer (TensorFlow)
pip install -e .
```

Python 3.10 à 3.12.

## Données

Les jeux de données **ne sont pas dans le dépôt**. Voir [`DATASETS.md`](DATASETS.md) pour les liens, le
format attendu et la procédure. En résumé :

```bash
python scripts/download_datasets.py --only nigham          # nécessite ~/.kaggle/kaggle.json
python scripts/prepare_dataset.py \
    --input data/raw/nigham/jobs.tsv \
    --text-cols Title Description Requirements \
    --rules configs/label_rules/nigham.yaml \
    --output data/processed/nigham.csv
```

Format canonique d'un jeu préparé : un CSV `data/processed/<nom>.csv` avec les colonnes `text,label`.

## Lancer les expériences

```bash
# Grille réduite (quelques minutes)
python scripts/run_experiment.py --dataset nigham --config configs/quick.yaml

# Grille complète de l'article : K × P × e × stratégies × techniques × modèles
python scripts/run_experiment.py --dataset nigham --config configs/default.yaml

# Tableaux (équivalents des figures 5 à 8) et courbes K / P (figures 9 et 10)
python scripts/summarize.py --dataset nigham
```

Les résultats sont écrits dans `results/<dataset>/results.csv`. Ce fichier est ignoré par git. Une
exécution interrompue **reprend** là où elle s'était arrêtée.

La grille complète compte environ 7 200 entraînements par jeu de données. Elle est longue, surtout avec
Doc2Vec et le Transformer. Commencez par `quick.yaml`.

## Correspondance article ↔ code

| Article | Code |
|---|---|
| §2.2.1 Prétraitement | `src/covec/preprocessing.py` |
| §2.3.3 OC, ZIPF, OWDC, éq. (7) | `src/covec/class_documents.py` |
| §2.3.2 paramètres K, P, e | `configs/default.yaml`, `class_documents.rebalance` |
| §2.2.2 TF-IDF / Doc2Vec (BASIC et orientés classe) | `src/covec/vectorizers.py` |
| §2.1.3 DT, NB, SVM, TFM | `src/covec/models.py` |
| §3.2 Précision, F1, MAP@N, éq. (8) à (11) | `src/covec/metrics.py` |
| Figures 5 à 10 | `scripts/summarize.py` |
| Figure 3 (exemple jouet) | `tests/test_class_documents.py` |

## Choix d'interprétation

L'article laisse plusieurs points ouverts. Voici les choix faits ici ; tous sont paramétrables.

1. **OWDC.** L'éq. (7) imprimée (`occurrences × nb d'offres contenant le mot / nb d'offres de la classe`)
   ne pénalise pas la dispersion entre classes. Le texte et la figure 3 décrivent pourtant une division
   par le nombre de classes contenant le mot. Les valeurs de la figure 3 (A = 7, I = 7/4, L = 3/2) sont
   reproduites par `occurrences / nb de classes`. C'est la variante par défaut (`owdc_variant: dispersion`).
   La formule littérale reste disponible avec `owdc_variant: eq7`.
2. **ZIPF.** Le score renvoie à [29] sans formule. On utilise `fréquence × rang` normalisé dans la classe.
   Le produit f·r est la constante de Zipf : il favorise les mots de fréquence intermédiaire. Cela
   retrouve la sélection {B, I} de la classe C1 de la figure 3, mais pas toutes les valeurs de la figure.
3. **Paramètre P avec TF-IDF.** Le vocabulaire est l'union des documents de classe. Si elle dépasse P
   mots, on prend les mots **à tour de rôle** dans chaque classe, par ordre de score, pour que chaque
   classe soit représentée à parts égales. L'IDF est appris sur les documents de classe : un mot présent
   dans toutes les classes reçoit donc l'IDF minimal.
4. **Paramètre P avec Doc2Vec.** P est la taille du vecteur. Le modèle est entraîné sur les offres
   d'entraînement filtrées sur le vocabulaire orienté classe, plus les documents de classe étiquetés.
   Les vecteurs d'entraînement et de test sont tous obtenus par `infer_vector`.
5. **Rééquilibrage e.** 1 = duplication aléatoire jusqu'à K ; 2 = réduction aléatoire de tous les
   documents à la taille du plus petit ; 3 = on laisse le déséquilibre.
6. **TFM.** Le vecteur de taille P est découpé en patchs, qui forment une séquence de tokens. Suivent un
   bloc d'auto-attention, un `GlobalAveragePooling1D`, du dropout, une couche dense ReLU et une sortie
   softmax. L'entraînement utilise adam, `sparse_categorical_crossentropy`, des batchs de 32 et 40 époques.
7. **Top-N.** Pour chaque classe (profil), les offres de test sont triées par probabilité d'appartenance.
   On calcule P@N, AP@N (éq. 11) et F1@N (rappel = pertinents dans le top-N / effectif de la classe),
   puis on fait la moyenne sur les classes.
8. **Colonne `imp`.** Amélioration **relative** en % par rapport au meilleur BASIC du même couple
   modèle/technique : `(score − basic) / basic × 100`. Ce calcul est cohérent avec les tableaux de
   l'article (81,67 contre 66,67 donne 22,5).
9. **Pas de fuite de données.** Les documents de classe sont construits uniquement sur la partie
   entraînement (70 %).

## Limites connues

- Comme dans l'article, la « meilleure combinaison » de K, P et e est retenue d'après le score sur le
  jeu de test. C'est optimiste. Pour une évaluation stricte, sélectionnez sur une validation séparée.
- Les auteurs ont étiqueté Monster, Nigham et Minajobs **à la main**. `configs/label_rules/nigham.yaml`
  n'en est qu'une approximation par mots-clés dans les titres. Les chiffres exacts de l'article ne seront
  donc pas reproduits à l'identique.
- Monster et Minajobs ne sont pas publics (voir `DATASETS.md`).

## Tests

```bash
pytest
```

Les tests vérifient notamment que OC et OWDC retrouvent les sélections de la figure 3 de l'article.

## Citation

```bibtex
@article{wabo2024classoriented,
  title   = {Class-Oriented Text Vectorization for Text Classification: Case Study of Job Offer Classification},
  author  = {Wabo Tatchum, Ghislain and Nzekon Nzeko'o, Armel Jacques and Sosso Makembe, Fritz and Youh Djam, Xaviera},
  journal = {Journal of Computer Science and Engineering (JCSE)},
  volume  = {5}, number = {2}, pages = {116--136}, year = {2024}
}
```

## Licence

Code sous licence MIT (voir `LICENSE`). Les jeux de données restent soumis aux conditions de leurs sources respectives.
