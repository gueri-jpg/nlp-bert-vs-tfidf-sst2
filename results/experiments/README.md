# Validation croisée groupée — résultats réels intégrés

Ce complément facultatif est terminé : **trois folds TF-IDF et douze évaluations
BERT**, quatre époques par modèle BERT. Le [notebook exécuté](../../notebooks/experiments_cross_validation.ipynb)
conserve ses sorties ; `RUN_EXPERIMENT=False` protège maintenant le rendu.
Le [rapport complémentaire](../../report/cross_validation_analysis.md) présente les
résultats et leurs limites. Les sorties scientifiques du notebook principal sont
conservées ; le [rapport principal](../../report/summary.md) intègre aussi la phase 4.

## Sources authentiques et arborescence

Archive locale complète : `sst2-groupcv3-bert4epochs-seed42-v2_results (1).zip` :
**78 fichiers, 14 261 727 octets**, CRC vérifié,
SHA-256 `e9648515a0dda172b3f2f50c16fdc07337d258898298ed54e49c971bcf51f105`.
L'ancienne archive sans `(1)`, conservée dans Downloads, ne contient que le fold 1.
Le ZIP complet reste intact et ignoré par Git. Aucun checkpoint n'y est présent.

Les **62 sources légères, totalisant 445 336 octets**, sont des copies identiques
des entrées du ZIP ; leurs noms et formats historiques sont conservés. Les
16 CSV volumineux restent seulement dans l'archive : `fold_assignments.csv`, les
trois `tfidf/fold_N/predictions.csv` et les douze
`bert/fold_N/epoch_E/predictions.csv`. Il n'est pas nécessaire de les extraire pour
consulter ou régénérer le rapport. Le [manifeste](archive_manifest.json) donne
la taille et le SHA-256 des 78 fichiers, et indique lesquels sont intégrés.

```text
results/experiments/
├── README.md
├── archive_manifest.json
├── protocol_checks/                   # audit technique antérieur, préservé
│   ├── fold_audit.csv
│   ├── conflicting_groups.csv
│   └── checks.json
├── analysis/                          # calculs dérivés, pas des métriques historiques modifiées
│   ├── prediction_audit.csv           # log-loss directe, écarts numériques et probabilités extrêmes
│   ├── epoch_transitions.csv          # erreurs corrigées/régressions appariées
│   └── verification.json              # portée et résultat de l'audit complet
└── sst2-groupcv3-bert4epochs-seed42-v2/
    ├── protocol.json
    ├── fold_audit.csv
    ├── conflicting_groups.csv
    ├── tfidf_fold_metrics.csv
    ├── tfidf_summary.csv
    ├── tfidf_oof_metrics.json
    ├── bert_fold_epoch_metrics.csv
    ├── bert_epoch_summary.csv
    ├── bert_oof_epoch_metrics.json
    ├── bert_learning_curves.png
    ├── bert_probability_metrics.png
    ├── progress.json
    ├── summary.md                     # synthèse historique, conservée
    ├── tfidf/fold_N/metrics.json, complete.json
    └── bert/
        ├── initial_head.json
        └── fold_N/
            ├── started.json, fold_complete.json
            └── epoch_E/metrics.json, training_history.csv, complete.json
```

`N` vaut 1, 2 ou 3 et `E` vaut 1, 2, 3 ou 4. Les audits de `protocol_checks/`
sont conservés pour leur historique ; ceux du dossier du run sont les exports
originaux de l'exécution. Leurs contenus concordent. Les `complete.json` gardent
les empreintes des prédictions restées dans le ZIP : ce sont des marqueurs
d'intégrité, **pas des poids de modèle**.

## Protocole et contrôle anti-fuite

Seuls les **67 349 exemples du train officiel SST-2** sont utilisés, dans l'ordre
officiel. La validation officielle de 872 exemples n'est ni chargée par le
complément ni utilisée pour sélectionner une configuration.

```python
normalized_sentence = " ".join(sentence.lower().split())
group_id = hashlib.sha256(normalized_sentence.encode("utf-8")).hexdigest()
splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
```

La casse et les espaces blancs sont harmonisés ; accents et ponctuation sont
conservés. Les groupes ne dépendent pas des labels. Les mêmes partitions servent
à TF-IDF et BERT. scikit-learn 1.7.2 est fixé pour reproduire le découpage.
L'audit recalcule les groupes, les folds, leurs empreintes et leur disjonction.

| Fold | Train | Validation interne | Validation négatifs / positifs | Groupes communs |
|---|---:|---:|---:|---:|
| 1 | 44 925 | 22 424 | 9 841 / 12 583 | 0 |
| 2 | 44 874 | 22 475 | 9 983 / 12 492 | 0 |
| 3 | 44 899 | 22 450 | 9 956 / 12 494 | 0 |

Les 66 978 groupes couvrent tout le train, chaque ligne exactement une fois en
validation interne par époque. Les cinq groupes contradictoires, dix lignes,
sont `laughably`, `excruciatingly`, `sleeper`, `sillier`, `the only reason`.
Toutes les lignes et leurs labels sont conservés. Le regroupement ne supprime
pas les dépendances entre paraphrases ou fragments différents d'une même critique.

TF-IDF + LR reprend les paramètres exacts de la référence principale et ajuste
son vocabulaire/IDF uniquement sur le train du fold. BERT recharge le préentraînement
d'origine indépendamment par fold : seed 42, quatre époques, LR 2e-5, longueur 64,
batch 16/32, AdamW, scheduler linéaire sans warm-up, T4 et FP16. Aucun poids d'un
fold précédent n'est utilisé. Le scheduler prévu sur quatre époques diffère de
celui du run principal à deux époques dès les premières époques.

## Calculs, définitions et résultats contrôlés

Les métriques utilisent la classe positive 1. Les prédictions ont été alignées
avec les labels et les indices ; logits, softmax, argmax, pertes, matrices,
confiances et marqueurs d'intégrité sont cohérents sur les quinze ensembles
d'exports. Les deux niveaux de synthèse sont distincts :

- **Moyenne simple et écart-type entre folds** : `ddof=1`, trois folds. Leurs
  dispersions ne sont pas des intervalles de confiance et ne mesurent pas la variabilité entre seeds.
- **OOF** : toutes les prédictions réunies, 67 349 lignes par époque. Le F1 et
  l'ECE OOF ne sont pas la moyenne des F1/ECE ; l'accuracy est pondérée par les effectifs.

| Modèle | Accuracy moyenne (%) | F1 moyen (%) |
|---|---:|---:|
| TF-IDF | 90,0249 | 91,2196 |
| BERT époque 4 | 94,8329 | 95,3782 |

La training loss est une moyenne en ligne pondérée par les exemples, mesurée avec
dropout et paramètres évolutifs. Elle est distincte de la dernière fenêtre de
logs, conservée séparément. Les logs espacés de 100 étapes ne permettent pas de
recalculer la moyenne de tous les batches ; sa définition et le nombre d'exemples
observés sont contrôlés sans modifier la valeur exportée.

Log-loss depuis probabilités et logits, validation loss Trainer, Brier, ECE à dix
intervalles, confiance et erreurs fortement confiantes sont étudiés séparément.
La hausse de loss seule ne démontre pas un surapprentissage. Les gains après
l'époque 2 sont faibles et hétérogènes ; aucune époque universellement optimale
ni significativité confirmatoire n'est revendiquée. Le rapport détaille les réserves.

## Consulter et reproduire le reporting, sans entraînement

Depuis la racine du dépôt, avec les dépendances du projet installées :

```powershell
python scripts/report_cross_validation.py --check
python scripts/report_cross_validation.py
```

La première commande ne modifie aucun fichier. La seconde régénère uniquement
`report/cross_validation_analysis.md` et les trois nouvelles figures dans
`report/figures/cross_validation/`. Elle ne réécrit pas les sources historiques.
Les deux figures du ZIP sont réutilisées directement dans le rapport.
Les scripts `report_cross_validation.py` et `audit_cross_validation.py` ne chargent
aucun modèle et ne contiennent aucun appel d'apprentissage.

Les **62 sources légères**, `archive_manifest.json` et les trois fichiers
`analysis/` suffisent pour régénérer les tableaux et figures. Le mode `--check`
contrôle les empreintes, les moyennes/écarts-types depuis les JSON et la cohérence
des analyses dérivées ; sans ZIP il ne recalcule pas les prédictions absentes.

Pour refaire l'audit intégral des affectations et des prédictions, garder le ZIP
complet à son emplacement local et lancer :

```powershell
python scripts/report_cross_validation.py --audit-archive "results/experiments/sst2-groupcv3-bert4epochs-seed42-v2_results (1).zip" --check
```

Ce mode vérifie les 67 349 prédictions TF-IDF et 269 396 prédictions BERT, les
15 ensembles d'exports et les OOF. Il n'extrait rien et n'écrit rien. S'il trouve
le train officiel dans le cache SST-2 du projet, il compare aussi textes/labels.
L'audit de cette intégration l'a fait : `official_train_cached_identity_verified=true`.
Sans cache, le mode reste limité au contenu authentifié de l'archive et le signale.
Sans `--check`, cette même commande actualise les analyses dérivées et le reporting.

## Paramètres Colab et limites de reprise

Le seul sélecteur est **`CV_SELECTED_FOLDS`**, réellement utilisé dans les deux
boucles. La valeur historique `[2, 3]` correspond à la dernière session, après
la sauvegarde du fold 1. Le code vérifie les entiers distincts parmi 1, 2, 3.
`RUN_EXPERIMENT=False` bloque aujourd'hui les deux entraînements, même si
`RUN_TFIDF=True` et `RUN_BERT=True` restent dans la configuration historique.

Une reproduction future, délibérée et non nécessaire au rendu, exige un GPU,
un **nouveau `RUN_ID`**, `START_MODE="new"`, le sélecteur souhaité, puis activation
du verrou global. `new` refuse tout dossier non vide. `resume` exige les mêmes
données, protocole, versions, batch train et précision. Les folds terminés sont
vérifiés et sautés. Les sauvegardes se font en fin d'époque, avec deux checkpoints
conservés par fold ; les étapes après le dernier checkpoint complet sont perdues.

Pendant l'expérience, les résultats étaient dans
`/content/results/experiments/<RUN_ID>/` et les checkpoints dans
`/content/.cache/checkpoints/experiments/<RUN_ID>/fold_N/`.
`USE_GOOGLE_DRIVE=False` était le réglage historique. Pour une nouvelle exécution,
Drive peut être choisi sous
`MyDrive/nlp-bert-vs-tfidf-sst2/experiments/<RUN_ID>/{results,checkpoints}/`.
Changer le booléen ne copie pas des fichiers déjà créés.

**Le ZIP n'autorise aucune reprise ni nouvelle inférence.** Il manque les poids,
états d'optimiseur, scheduler, RNG et scaler. Il faudrait récupérer le dossier
complet d'origine, incluant aussi les affectations et prédictions. Aucun retour
à zéro ni réentraînement n'a été tenté pendant cette intégration. ZIP, caches,
poids et checkpoints restent exclus de Git ; aucune publication automatique.
