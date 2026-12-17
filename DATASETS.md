# Jeux de données

Aucun jeu de données n'est versionné. Ce fichier donne les liens d'accès. Après préparation, chaque jeu
doit se trouver dans `data/processed/<nom>.csv` avec deux colonnes :

| colonne | contenu |
|---|---|
| `text`  | texte brut de l'offre (titre + description + exigences) |
| `label` | classe (profil) |

Les dossiers `data/raw/` et `data/processed/` sont ignorés par git, sauf leurs `.gitkeep`.

## Jeux de l'article (offres d'emploi IT)

| Nom | Taille | Classes | Accès |
|---|---|---|---|
| **Nigham** | 43 083 offres extraites | 7 : Developer, Digital Marketing, Designer, IT security, Computer maintenance, Community manager, Network Administrator | Kaggle : https://www.kaggle.com/jsrshivam/job-recommendation-case-study |
| **Monster** | 679 offres | 3 : Software architect, Graphic designer, Software engineering | Collecté par les auteurs sur https://www.monster.fr/ (avril 2022). Non distribué publiquement ; selon l'article, disponible sur demande auprès des auteurs (auteur correspondant : ghislain.wabo@facsciences-uy1.cm). |
| **Minajobs** | 1 005 offres | 11 : Developer, Web master, Database manager, Analyst, Digital Marketing, Designer, IT security, Computer maintenance, Community manager, Archivist, System Administrator | Collecté par les auteurs sur http://minajobs.net (juin 2022). Sur demande auprès des auteurs. |

### Nigham, pas à pas

1. Créez un jeton API Kaggle et placez-le dans `~/.kaggle/kaggle.json` (`chmod 600`).
2. Téléchargez :
   ```bash
   python scripts/download_datasets.py --only nigham
   ```
   Si l'archive contient elle-même un `jobs.zip`, décompressez-le dans `data/raw/nigham/`.
3. Étiquetez et convertissez :
   ```bash
   python scripts/prepare_dataset.py --input data/raw/nigham/jobs.tsv \
       --text-cols Title Description Requirements \
       --rules configs/label_rules/nigham.yaml \
       --output data/processed/nigham.csv
   ```
   Les règles par mots-clés approximent l'étiquetage manuel des auteurs. Ajustez-les si besoin.

### Monster / Minajobs

Une fois les fichiers obtenus, s'ils ont déjà une colonne de classe :

```bash
python scripts/prepare_dataset.py --input data/raw/minajobs/minajobs.csv \
    --text-cols title description --label-col label \
    --output data/processed/minajobs.csv
```

## Jeux de comparaison (§3.4 de l'article)

| Nom | Taille | Classes | Où le trouver |
|---|---|---|---|
| **RE'17 / PROMISE NFR** | 625 exigences | FR / NFR | Jeu « PROMISE NFR » du RE'17 Data Challenge. Cherchez « PROMISE NFR dataset ». *(lien non vérifié)* |
| **WebKB** | 4 199 pages | 4 | http://www.cs.cmu.edu/afs/cs.cmu.edu/project/theo-20/www/data/ |
| **Wap** | 1 560 documents | 20 | Jeux de données de CLUTO (Karypis, University of Minnesota). *(lien à vérifier)* |
| **Kla (k1a)** | 2 340 documents | 20 | Idem, jeux de données de CLUTO. *(lien à vérifier)* |

L'article parle tantôt de « RE'16 », tantôt de « RE'17 ». Il s'agit du même jeu de 625 exigences.

Convertissez chacun au format `text,label` dans `data/processed/`, puis déclarez-le dans `configs/datasets.yaml`.
