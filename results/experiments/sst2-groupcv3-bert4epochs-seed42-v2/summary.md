# Expérience complémentaire — CV stratifiée 3 folds et BERT 4 époques

Ce rapport utilise uniquement le train officiel SST-2. Aucune validation officielle ni score principal n'est utilisé pour les folds ou une sélection. Les performances sont internes, pas des scores de test indépendant.

Les deux approches utilisent les mêmes partitions. Les moyennes ± écarts-types (ddof=1) décrivent trois folds aux ensembles d'apprentissage recouvrants : ce ne sont pas trois seeds indépendantes ni des intervalles de confiance.

## TF-IDF — trois folds complets

| Mesure | Moyenne | Écart-type |
| --- | --- | --- |
| accuracy | 0.900249 | 0.002698 |
| precision | 0.896164 | 0.004682 |
| recall | 0.928837 | 0.004542 |
| f1 | 0.912196 | 0.002075 |

Les métriques OOF sont recalculées sur toutes les prédictions hors-fold ; notamment, le F1 OOF n'est pas nécessairement la moyenne des F1.

Temps d'apprentissage TF-IDF cumulé : 8.87 s, hors chargement et agrégation.

## BERT — trois folds, quatre époques

| Époque | Mesure | Moyenne | Écart-type |
| --- | --- | --- | --- |
| 1 | accuracy | 0.942850 | 0.000134 |
| 1 | f1 | 0.949055 | 0.000141 |
| 1 | log_loss | 0.172467 | 0.005466 |
| 1 | brier | 0.046561 | 0.000619 |
| 1 | ece_10_bins | 0.025674 | 0.004244 |
| 1 | training_loss_mean_online | 0.239639 | 0.000927 |
| 1 | validation_loss | 0.172468 | 0.005466 |
| 2 | accuracy | 0.948135 | 0.001300 |
| 2 | f1 | 0.953428 | 0.001056 |
| 2 | log_loss | 0.208168 | 0.005375 |
| 2 | brier | 0.046462 | 0.000813 |
| 2 | ece_10_bins | 0.040297 | 0.000740 |
| 2 | training_loss_mean_online | 0.129904 | 0.000964 |
| 2 | validation_loss | 0.208169 | 0.005374 |
| 3 | accuracy | 0.948017 | 0.000842 |
| 3 | f1 | 0.953256 | 0.000900 |
| 3 | log_loss | 0.235169 | 0.021041 |
| 3 | brier | 0.047530 | 0.000711 |
| 3 | ece_10_bins | 0.044072 | 0.001702 |
| 3 | training_loss_mean_online | 0.079152 | 0.001495 |
| 3 | validation_loss | 0.235173 | 0.021046 |
| 4 | accuracy | 0.948329 | 0.000501 |
| 4 | f1 | 0.953782 | 0.000533 |
| 4 | log_loss | 0.287519 | 0.010952 |
| 4 | brier | 0.048548 | 0.000467 |
| 4 | ece_10_bins | 0.046715 | 0.000631 |
| 4 | training_loss_mean_online | 0.048171 | 0.001483 |
| 4 | validation_loss | 0.287535 | 0.010957 |

![Pertes et scores](bert_learning_curves.png)

![Mesures probabilistes](bert_probability_metrics.png)

## Analyse descriptive du risque de surapprentissage

Entre les époques 1 et 4, baisse de la loss train en ligne et hausse de validation loss coexistent dans 3/3 folds. L'accuracy augmente dans 3/3 folds et le F1 dans 3/3. La log-loss reconstruite augmente dans 3/3 folds, et l'ECE dans 3/3.

Ces tendances sont des signaux à interpréter ensemble, pas une règle automatique de détection du surapprentissage. Une hausse de log-loss peut accompagner des décisions plus souvent correctes mais certaines erreurs plus confiantes. Les probabilités sauvegardées permettent une analyse appariée par fold et époque ; ECE dépend de ses dix bins et n'isole pas une cause interne.

La training loss est la moyenne pondérée des pertes observées pendant l'époque, avec dropout et paramètres évolutifs ; elle n'est pas une réévaluation du train au modèle final. La validation loss Trainer et la log-loss float64 depuis logits sont conservées séparément avec leur écart numérique.

Temps BERT cumulé retenu jusqu'à la fin de chaque fold : 3590.26 s, validations et checkpoints inclus. Téléchargements, interruptions et calcul perdu après le dernier checkpoint sont exclus.

## Scheduler et coût supplémentaire

Le scheduler linéaire est prévu sur quatre époques : sa trajectoire diffère du run principal à deux époques, y compris aux époques 1 et 2. Les modèles ne partent pas du checkpoint principal et chaque fold réinitialise le préentraînement et la tête avec seed 42.

Le plan complet représente 538,792 présentations nominales d'exemples à BERT et 269,396 prédictions de validation interne, hors tests techniques. Sur les 67 349 exemples, cela représente quatre fois les présentations du run principal à deux époques, mais pas nécessairement quatre fois sa durée : les validations internes sont plus grandes et les coûts de stockage/initialisation s'ajoutent.

## Limites scientifiques

StratifiedGroupKFold garde chaque texte normalisé dans un seul fold : les chevauchements de groupes et de textes normalisés entre train et validation sont nuls (fold_audit.csv). Les groupes à labels contradictoires sont conservés et documentés dans conflicting_groups.csv. Les tailles et proportions peuvent différer. Les fragments différents d'une même critique/film restent potentiellement dépendants ; il ne s'agit pas d'un regroupement par critique/film.

Un découpage en trois folds, une seed, des ensembles d'apprentissage recouvrants, quatre points par courbe et aucun test indépendant nouveau. Les écarts-types ne quantifient pas toute la variabilité du modèle. Aucune meilleure configuration n'est sélectionnée sur la validation officielle ; aucune supériorité sur les scores du rendu principal n'est déduite de ces scores CV.

Les métriques et probabilités décrivent les modèles observés sans démontrer l'effet causal du MLM, d'une tête d'attention, de la calibration ou d'un exemple particulier. Les résultats du projet principal restent inchangés.
