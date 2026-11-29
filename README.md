# NLP — BERT vs TF-IDF sur SST-2

## Commencer ici — Livrables du projet

| Livrable | Contenu |
|---|---|
| [Notebook principal](notebooks/bert_vs_tfidf_sst2.ipynb) | Expérience historique BERT vs TF-IDF, sorties conservées, dix erreurs analysées |
| [Rapport PDF définitif ECC](report/rapport_final_BERT_vs_TFIDF_SST2.pdf) | Synthèse scientifique, tableaux, figures, cinq phrases et limites |
| [Notebook bonus exécuté](notebooks/bonus_frozen_bert.ipynb) | Frozen BERT, réplication full et cinq phrases personnelles réellement évaluées |
| [Notebook de validation croisée](notebooks/experiments_cross_validation.ipynb) | Complément indépendant : trois folds groupés, quatre époques BERT |

**Auteures :** Tiendrebeogo Baowendsom Arlette et RABO Gueriatou.
**Encadrant :** Serge-Désiré ZOLA. Module 7 — Transformers et BERT.

Le projet compare une représentation lexicale TF-IDF et une régression logistique
à `bert-base-uncased`, adapté à la classification binaire du sentiment.
SST-2 officiel : **67 349 exemples de train**, **872 de validation**,
`0 = négatif`, `1 = positif`. Le test officiel n'est pas utilisé.

## Résultats sur la même validation officielle

| Configuration | Accuracy | F1 positif | Erreurs / 872 | Paramètres entraînables | Époques BERT |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR historique | 80,50 % | 81,68 % | 170 | Non exporté | — |
| BERT full historique | 92,55 % | 92,74 % | 65 | 109 483 778 | 2 |
| BERT full reproduit | 92,32 % | 92,53 % | 67 | 109 483 778 | 2 |
| Frozen BERT | 80,39 % | 81,51 % | 171 | 1 538 | 2 |

Les chiffres sont recalculés depuis les CSV réels. Le full reproduit dépasse le
frozen de **11,93 points d'accuracy** et commet **104 erreurs de moins**.
Le principal et sa réplication sont deux entraînements indépendants, avec deux
erreurs d'écart ; les résultats historiques ne sont ni remplacés ni réécrits.

## Protocole et limites

- **TF-IDF historique :** unigrammes/bigrammes, `min_df=2`, `max_df=1.0`,
  `max_features=100000`, TF logarithmique, IDF lissée, norme L2 ; LR L2,
  `C=1`, `lbfgs`, `max_iter=1000`, seed 42. Ajustement sur train uniquement.
- **Les BERT :** `bert-base-uncased`, longueur maximale 64, padding dynamique,
  batch train/validation 16/32, seed 42, AdamW, scheduler linéaire, warm-up et
  weight decay nuls. Dernière époque imposée, sans sélection sur la validation.
- **Nouveaux runs :** Tesla T4, FP16 ; full à LR `2e-5`, tête frozen à `1e-3`.
  Les empreintes attestent les mêmes poids initiaux, un encodeur frozen inchangé
  et une tête entraînée. Le nombre de paramètres TF-IDF historique n'est pas inventé.
- **Frozen réellement exécuté :** encodeur gelé mais **dropout actif au train**.
  La correction préparatoire maintenant l'encodeur en `eval()` n'a pas été exécutée.
- Les LR différents empêchent d'attribuer tout l'écart exclusivement au gel.
  Une seed, une validation observée et les analyses qualitatives ne démontrent
  ni causalité interne ni généralisation sur un test indépendant.

La hausse de validation loss est examinée avec accuracy/F1 et les erreurs
confiantes ; elle ne prouve pas seule un surapprentissage. Les courbes de loss
train sont des fenêtres de logs, non des moyennes d'époque.

## Cinq phrases personnelles réellement évaluées

Le run **`sst2-bert-full-replication-seed42-v2`** a classé les cinq phrases
préannotées : positif, négatif, opinion mixte, négation indirecte et ironie possible.
Les formulations explicitement positive/négative sont cohérentes avec la lecture
humaine ; les cas d'opinion mixte, de négation indirecte et d'ironie montrent des divergences
très confiantes. Les annotations sont illustratives, pas des labels officiels.
Aucune accuracy de généralisation n'est calculée sur cinq phrases.

Les [prédictions originales](results/phase4/sst2-bert-full-replication-seed42-v2/results/personal_predictions.csv)
et le [tableau exporté](results/phase4/sst2-bert-full-replication-seed42-v2/results/personal_predictions.md)
sont conservés. Ces résultats n'appartiennent ni au full historique, ni à TF-IDF,
ni au frozen. Le test historique préparé reste distingué dans le notebook principal.

## Validation croisée complémentaire

Le train officiel seul est partitionné par `StratifiedGroupKFold(3, shuffle=True,
random_state=42)`, avec groupes SHA-256 des textes normalisés. Les mêmes folds
servent à TF-IDF et BERT ; aucun groupe ne chevauche train et validation interne.
Les cinq groupes à labels contradictoires sont conservés et signalés.

Accuracy moyenne interne : **90,0249 % pour TF-IDF**, **94,8329 % pour BERT
à l'époque 4** ; F1 moyen : **91,2196 % / 95,3782 %**. Ces scores et leurs
écarts-types ne sont pas directement comparables aux scores officiels du tableau
précédent : partitions et scheduler sur quatre époques diffèrent.
Voir [l'analyse détaillée](report/cross_validation_analysis.md).

## Lire sans GPU ; vérifier les calculs

Ouvrir le PDF ou les notebooks et **lire leurs sorties enregistrées sans lancer
de cellule**. Aucun accès aux modèles n'est nécessaire pour cette lecture.
Ne pas utiliser « Tout exécuter » : les notebooks conservent le protocole complet,
dont des installations et ajustements historiques. Les interrupteurs des nouveaux
entraînements, inférences et de la validation croisée sont désactivés.

Avec les dépendances Python installées, les deux contrôles suivants sont
strictement CPU, sans modèle, entraînement ou nouvelle inférence :

```powershell
python scripts/report_phase4.py --check
python scripts/report_cross_validation.py --check
python scripts/check_final_delivery.py
```

`python scripts/report_phase4.py` régénère uniquement les analyses et figures
de phase 4. Les dernières cellules de synthèse du bonus relisent ces mêmes exports.
Le dossier de soumission est un paquet de lecture ; ses liens relatifs supposant
l'arborescence du dépôt ne permettent pas tous les recalculs depuis le paquet seul.

## Sources, poids et reproduction facultative

- [Rapport scientifique Markdown](report/rapport_final_BERT_vs_TFIDF_SST2.md),
  [synthèse historique et compléments](report/summary.md).
- [Sources LaTeX ECC](report/sources_ecc/README_OVERLEAF.md) : classe et logos
  fournis, `main.tex`, bibliographie et figures. Un seul PDF est officiel.
- [Exports et audit de phase 4](results/phase4/README.md) : 28 fichiers légers
  récupérés depuis Drive et vérifiés par SHA-256, plus analyses dérivées.
- [Sources de validation croisée](results/experiments/README.md).

Les poids des deux nouveaux modèles restent dans le
[dossier Drive des expériences](https://drive.google.com/drive/folders/1CdZfDiU539uMhYtXawTSi1_XVXbMPzVT).
L'accès anonyme aux dossiers et aux exports légers a été vérifié le 29 novembre
2026. **Le téléchargement des poids n'a pas été testé** et aucun poids n'a été
récupéré pendant la finalisation. Les CSV et JSON ne remplacent pas ces modèles.

Reproduire volontairement les apprentissages nécessite un environnement compatible,
un GPU, un nouveau dossier de run, les réglages documentés dans les notebooks et
une activation explicite. Les versions effectivement utilisées sont dans les manifestes.
La finalisation actuelle ne relance aucune expérience.

```text
notebooks/          trois notebooks définitifs
results/           références historiques, CV et phase 4 ; exports scientifiques
report/            PDF officiel, sources ECC, analyses et figures
scripts/           audits CPU, reporting, compilation ECC et assemblage
submission/        trois notebooks, PDF officiel et notice
```

Le paquet final est `submission_BERT_vs_TFIDF_SST2_FINAL.zip`, sans poids,
checkpoints, caches ou notebooks préparatoires. Il est construit et contrôlé par
`python scripts/prepare_submission.py --refresh`, puis vérifié sans modification
par `python scripts/prepare_submission.py`. Le certificat détaillé figure dans
[les contrôles de soumission](report/submission_checks.json).
Aucun e-mail n'est envoyé automatiquement.
