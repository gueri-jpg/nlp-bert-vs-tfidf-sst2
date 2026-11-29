# Phase 4 — deux nouveaux runs et cinq phrases personnelles

Ces résultats proviennent des deux expériences Colab réelles, distinctes du
BERT historique à deux époques. Ils ont été récupérés en lecture anonyme depuis
le dossier Drive fourni par l'utilisateur le 29 novembre 2026.

| Run | Accuracy | F1 positif | Erreurs | Paramètres entraînables |
|---|---:|---:|---:|---:|
| `sst2-bert-full-replication-seed42-v2` | 92,32 % | 92,53 % | 67 | 109 483 778 |
| `sst2-bert-frozen-headlr1e-3-seed42-v1` | 80,39 % | 81,51 % | 171 | 1 538 |

Les deux utilisent les 67 349 exemples officiels de train et les mêmes 872
exemples de validation, seed 42, deux époques et 8 420 étapes, batchs 16/32,
longueur maximale 64. Les LR sont fixés à 2e-5 et 1e-3, respectivement.
Le modèle final est celui de fin d'époque 2, sans sélection selon la validation.

**Frozen exécuté : encodeur gelé, dropout actif pendant l'apprentissage.**
La variante préparatoire maintenant l'encodeur en eval n'a pas été exécutée.
Les empreintes déclarées attestent le gel des poids et l'entraînement de la tête.
Les poids initiaux des deux nouveaux modèles sont identiques selon les manifestes.

## Sources et preuve d'accès

Le [manifeste de téléchargement](drive_access_manifest.json) contient les URLs
exactes, identifiants Drive, tailles et SHA-256 des **28 fichiers légers**.
Les copies locales sont identiques octet par octet aux téléchargements vérifiés.

Chaque run contient :

- `run_manifest.json` : configuration, versions et tentatives réellement exécutées.
- `results/` : métriques, 872 prédictions, historique, deux évaluations d'époque,
  matrice de confusion, agrégat de training et contrôle d'export.
- `final_model/` : **métadonnées seulement** — provenance, configuration, état
  Trainer et arguments. Ce dossier local n'est pas un modèle rechargeable.

Le full contient en plus les [cinq prédictions personnelles](sst2-bert-full-replication-seed42-v2/results/personal_predictions.csv)
et leur [tableau Markdown original](sst2-bert-full-replication-seed42-v2/results/personal_predictions.md).
Les interprétations humaines ne sont pas des labels officiels ; aucune accuracy
de généralisation n'est calculée sur cinq phrases.

**Aucun poids ni checkpoint n'a été téléchargé pendant la consolidation.**
Les poids complets restent dans le dossier Drive partagé. L'accès aux dossiers
et aux exports a été vérifié ; le téléchargement des poids n'a pas été testé.
Les rechargements enregistrés dans Colab ne constituent pas un nouveau chargement local.

## Vérifier ou régénérer les analyses sur CPU

Depuis la racine du dépôt :

```powershell
python scripts/report_phase4.py --check
python scripts/report_phase4.py
```

Le premier ne modifie rien. Le second écrit seulement les analyses dérivées dans
`analysis/` et les trois figures dans `report/figures/phase4/`. Aucun modèle,
entraînement ou nouvelle inférence n'est lancé. Les prédictions sources restent intactes.

Les contrôles vérifient les quatre configurations, les matrices, probabilités,
alignements idx/texte/label, époques, étapes, paramètres et cinq prédictions.
Les différences mineures entre log-loss de fin d'époque et prédiction finale
sont mesurées et conservées dans `analysis/verification.json`.

Les comparaisons appariées dans `analysis/paired_comparisons.csv` sont exploratoires
et ne démontrent ni causalité, ni variabilité entre seeds. Les résultats de CV
demeurent dans leur dossier indépendant.
