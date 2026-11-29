# Bilan de finalisation locale — 29 novembre 2026

La consolidation scientifique de référence est publiée sur `origin/main` au commit `41afcce235ede045148ce8df2a37a608cec12738`, vérifié localement et sur GitHub le 29 novembre 2026. La révision éditoriale et la correction de la couverture sont accompagnées des sources et des contrôles de synchronisation.
Aucun entraînement, nouvelle inférence ou envoi d'e-mail n'est effectué pour cette correction.
Seules des lectures de CSV/JSON, vérifications CPU, synthèses Jupyter, figures
et compilations LaTeX ont été exécutées pendant cette finalisation.

## Livrables définitifs

- [Principal historique](../notebooks/bert_vs_tfidf_sst2.ipynb) : 71 cellules ;
  sorties et sources scientifiques préservées, seul un lien documentaire est ajouté en cellule 70.
- [Complément CV](../notebooks/experiments_cross_validation.ipynb) : 19 cellules,
  fichier intégralement inchangé ; trois folds groupés, quatre époques par fold.
- [Bonus exécuté](../notebooks/bonus_frozen_bert.ipynb) : 31 cellules Colab et
  leurs sorties originales conservées ; cinq cellules de synthèse ajoutées.
  Les seules nouvelles cellules exécutées, 33 et 35, relisent les exports sur CPU.
  Les interrupteurs d'entraînement et d'inférence sont désactivés ; le contrôle
  de MODE accepte full et frozen. Les deux expressions mortes de vérification
  ont été remplacées par les contrôles effectifs prévus.
- [PDF officiel ECC](rapport_final_BERT_vs_TFIDF_SST2.pdf) : 20 pages,
  couverture nominative confirmée, résumé, dix erreurs, CV, nouveaux runs,
  cinq phrases inédites, limites et conclusion scientifique rédigée en paragraphe.
- [Sources ECC](sources_ecc/README_OVERLEAF.md) : classe et cinq logos originaux
  vérifiés à l'identique ; dix figures et bibliographie. Compilation Tectonic 0.17.0.
- Paquet local `submission/`, exactement trois notebooks et PDF ;
  `submission_BERT_vs_TFIDF_SST2_FINAL.zip` (environ 1,40 Mo décimal).
  Copies et quatre entrées du ZIP contrôlées par SHA-256 et octets.
- Archive LaTeX locale facultative `rapport_ECC_BERT_TFIDF_Overleaf_FINAL.zip` :
  19 sources, sans PDF ni auxiliaires. Les ZIP et copies de soumission restent ignorés par Git.

## Résultats authentiques et limites

| Configuration | Accuracy | F1 positif | Erreurs / 872 |
|---|---:|---:|---:|
| TF-IDF historique | 80,50 % | 81,68 % | 170 |
| BERT full historique | 92,55 % | 92,74 % | 65 |
| BERT full reproduit | 92,32 % | 92,53 % | 67 |
| Frozen BERT | 80,39 % | 81,51 % | 171 |

Écart full reproduit–frozen : 11,93 points d'accuracy, 11,02 points de F1,
104 erreurs de moins. Le frozen exécuté a son encodeur gelé mais son dropout
actif au train : la correction préparatoire eval n'a pas généré ces résultats.
Les LR diffèrent (full 2e-5, tête frozen 1e-3) et une seule seed est étudiée.
Les cinq phrases proviennent exclusivement du full reproduit ; les annotations
humaines sont illustratives. Le checkpoint historique reste absent.

L'accès anonyme au Drive et les 28 téléchargements légers ont été vérifiés.
Les poids n'ont été ni téléchargés ni chargés : leurs empreintes et le
rechargement sont attestés par les métadonnées et sorties Colab, sans contrôle
local des poids eux-mêmes. Les 28 exports restent byte-identiques aux téléchargements.
Les petits écarts de log-loss CSV/Trainer (2,90e-5 et 4,09e-5) sont documentés.
Les sources numériques historiques et les figures antérieures sont inchangées.

## Fichiers créés et actualisés

Les ensembles nouveaux sont `results/phase4/` (28 sources, manifeste, README,
quatre analyses dérivées), `report/figures/phase4/` (trois figures),
`report/sources_ecc/` (19 sources) et le notebook bonus exécuté consolidé.
Les nouveaux scripts sont `report_phase4.py`, `build_ecc_report.py` et
`check_final_delivery.py`. `prepare_submission.py` remplace l'ancien assembleur.
Les deux rapports Markdown, le README principal, le README des résultats CV,
le certificat JSON, les dépendances de contrôle et les règles Git sont actualisés.

Inventaire archivé de la préparation initiale, avant publication du commit `41afcce` :

```text
 M .gitignore
 M README.md
 M notebooks/bert_vs_tfidf_sst2.ipynb
 M report/rapport_final_BERT_vs_TFIDF_SST2.md
 M report/rapport_final_BERT_vs_TFIDF_SST2.pdf
 M report/submission_checks.json
 M report/summary.md
 M requirements.txt
 M results/experiments/README.md
 D scripts/build_final_report.py
 M scripts/prepare_submission.py
?? .gitattributes
?? notebooks/bonus_frozen_bert.ipynb
?? report/figures/phase4/four_configurations.png
?? report/figures/phase4/new_runs_confusion_matrices.png
?? report/figures/phase4/new_runs_training.png
?? report/sources_ecc/README_OVERLEAF.md
?? report/sources_ecc/bibtex.bib
?? report/sources_ecc/figures/confidence_distribution.png
?? report/sources_ecc/figures/confusion_matrices.png
?? report/sources_ecc/figures/cv_accuracy_f1.png
?? report/sources_ecc/figures/cv_calibration.png
?? report/sources_ecc/figures/paired_outcomes.png
?? report/sources_ecc/figures/performance_comparison.png
?? report/sources_ecc/figures/phase4_confusion_matrices.png
?? report/sources_ecc/figures/phase4_four_configurations.png
?? report/sources_ecc/figures/phase4_training.png
?? report/sources_ecc/figures/training_curves.png
?? report/sources_ecc/logos/ECC.png
?? report/sources_ecc/logos/ECC2.jpg
?? report/sources_ecc/logos/ECC_1.png
?? report/sources_ecc/logos/Logo_ECC.jpg
?? report/sources_ecc/logos/centrale.png
?? report/sources_ecc/main.tex
?? report/sources_ecc/rapportECC.cls
?? results/phase4/README.md
?? results/phase4/analysis/confidence_summary.csv
?? results/phase4/analysis/four_configurations.csv
?? results/phase4/analysis/paired_comparisons.csv
?? results/phase4/analysis/verification.json
?? results/phase4/drive_access_manifest.json
?? results/phase4/sst2-bert-frozen-headlr1e-3-seed42-v1/final_model/config.json
?? results/phase4/sst2-bert-frozen-headlr1e-3-seed42-v1/final_model/provenance.json
?? results/phase4/sst2-bert-frozen-headlr1e-3-seed42-v1/final_model/trainer_state.json
?? results/phase4/sst2-bert-frozen-headlr1e-3-seed42-v1/final_model/training_arguments.json
?? results/phase4/sst2-bert-frozen-headlr1e-3-seed42-v1/results/confusion_matrix.png
?? results/phase4/sst2-bert-frozen-headlr1e-3-seed42-v1/results/epoch_1_metrics.json
?? results/phase4/sst2-bert-frozen-headlr1e-3-seed42-v1/results/epoch_2_metrics.json
?? results/phase4/sst2-bert-frozen-headlr1e-3-seed42-v1/results/metrics.json
?? results/phase4/sst2-bert-frozen-headlr1e-3-seed42-v1/results/training_aggregate.json
?? results/phase4/sst2-bert-frozen-headlr1e-3-seed42-v1/results/training_history.csv
?? results/phase4/sst2-bert-frozen-headlr1e-3-seed42-v1/results/validation_export_check.json
?? results/phase4/sst2-bert-frozen-headlr1e-3-seed42-v1/results/validation_predictions.csv
?? results/phase4/sst2-bert-frozen-headlr1e-3-seed42-v1/run_manifest.json
?? results/phase4/sst2-bert-full-replication-seed42-v2/final_model/config.json
?? results/phase4/sst2-bert-full-replication-seed42-v2/final_model/provenance.json
?? results/phase4/sst2-bert-full-replication-seed42-v2/final_model/trainer_state.json
?? results/phase4/sst2-bert-full-replication-seed42-v2/final_model/training_arguments.json
?? results/phase4/sst2-bert-full-replication-seed42-v2/results/confusion_matrix.png
?? results/phase4/sst2-bert-full-replication-seed42-v2/results/epoch_1_metrics.json
?? results/phase4/sst2-bert-full-replication-seed42-v2/results/epoch_2_metrics.json
?? results/phase4/sst2-bert-full-replication-seed42-v2/results/metrics.json
?? results/phase4/sst2-bert-full-replication-seed42-v2/results/personal_predictions.csv
?? results/phase4/sst2-bert-full-replication-seed42-v2/results/personal_predictions.md
?? results/phase4/sst2-bert-full-replication-seed42-v2/results/training_aggregate.json
?? results/phase4/sst2-bert-full-replication-seed42-v2/results/training_history.csv
?? results/phase4/sst2-bert-full-replication-seed42-v2/results/validation_export_check.json
?? results/phase4/sst2-bert-full-replication-seed42-v2/results/validation_predictions.csv
?? results/phase4/sst2-bert-full-replication-seed42-v2/run_manifest.json
?? scripts/build_ecc_report.py
?? scripts/check_final_delivery.py
?? scripts/report_phase4.py
```

## Retraits avec sauvegarde vérifiée

Archive externe : `C:\Users\PAVILION\Downloads\nlp-bert-vs-tfidf-sst2_archive_20261129_49b4f3`.
Le manifeste `archive_manifest.json` contient les destinations et empreintes
des 12 copies préalables et 20 retraits. Aucun résultat numérique principal
ni export CV validé n'a été supprimé. L'ancien assembleur ReportLab est le seul
fichier déjà suivi par Git retiré ; les autres préparations étaient locales.

- `notebooks/bert_replication_and_personal_tests.ipynb`
- `notebooks/bert_vs_tfidf_sst2_extended_colab.ipynb`
- `notebooks/bert_vs_tfidf_sst2_extended_colab_guide.md`
- `scripts/benchmark_bert_local.py`
- `scripts/build_extended_notebook.py`
- `scripts/check_extended_colab.py`
- `scripts/check_phase4_preparation.py`
- `scripts/colab_full_smoke_preflight.py`
- `scripts/extended_colab.py`
- `scripts/phase4_colab.py`
- `scripts/run_extended_local.py`
- `scripts/build_final_report.py`
- `results/extended_local`
- `submission`
- `submission_BERT_vs_TFIDF_SST2.zip`
- `results/phase1_results.zip`
- `results/phase3/phase3_results.zip`
- `results/.gitkeep`
- `results/phase3/.gitkeep`
- `results/experiments/.gitkeep`

Les dossiers `.cache/` et `.venv/`, les poids et le ZIP source CV utile à l'audit
restent des artefacts locaux ignorés, sans être inclus dans le rendu.

## Vérifications

- Format Jupyter, syntaxe de toutes les cellules Python et drapeaux de sécurité.
- Conservation exacte des sorties des 71 cellules principales et des 31 cellules Colab.
- 93 fichiers scientifiques/documents d'audit historiques contrôlés par empreintes.
- 28 téléchargements Drive contrôlés ; métriques, logits, probabilités, matrices,
  alignment par idx, textes et labels, provenances et cinq phrases recalculés sur CPU.
- Audit complet du ZIP CV : trois folds TF-IDF, douze couples fold/époque BERT,
  affectations groupées, prédictions, métriques et agrégats vérifiés sans entraînement.
- Classe ECC et logos identiques ; vingt pages relues visuellement, bibliographie résolue.
- Paquet de quatre fichiers, intégrité ZIP et identité des copies vérifiées.
- Liens Markdown locaux, inventaire Git, absence de poids/secret dans les fichiers
  candidats à publication et `git diff --check` contrôlés.

Le [certificat JSON](submission_checks.json) fournit les SHA-256, calculs,
portées des vérifications et état Git. `python scripts/check_final_delivery.py`
rejoue les contrôles disponibles en lecture seule. Le contrôle historique
complet utilise les snapshots locaux ; ceux-ci ne font pas partie du rendu.

Aucun problème bloquant connu pour la lecture et la soumission. Les limites
scientifiques ci-dessus sont conservées explicitement. L'accès aux poids n'est
pas requis pour lire les notebooks et le rapport. Le PDF, ses sources et le ZIP sont synchronisés ; les contrôles de disponibilité sur GitHub complètent les vérifications locales.
