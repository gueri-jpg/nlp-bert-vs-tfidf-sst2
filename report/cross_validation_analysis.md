# Validation croisée groupée et évolution de BERT sur quatre époques

> Étude complémentaire facultative. Résultats réels audités, sans nouvel entraînement. La référence obligatoire demeure le [rapport principal](summary.md), fondé sur 872 exemples de validation officielle et un BERT entraîné deux époques. Les scores ci-dessous proviennent des validations internes du train officiel et ne sont pas des scores de test indépendant.

## 1. Objectif et sources

Étudier la stabilité de TF-IDF + régression logistique et de BERT sur trois partitions, puis suivre classification, pertes et confiance entre les époques 1 et 4. L'objectif est descriptif : trois folds avec une seule seed ne mesurent pas toute la variabilité d'entraînement et ne constituent pas trois expériences indépendantes.

Source : archive locale `sst2-groupcv3-bert4epochs-seed42-v2_results (1).zip`, **78 fichiers**, **14 261 727 octets**, SHA-256 `e9648515a0dda172b3f2f50c16fdc07337d258898298ed54e49c971bcf51f105`. Les contrôles CRC et les empreintes des fichiers passent. Les CSV/JSON expérimentaux n'ont pas été corrigés ou réécrits. Les [62 exports légers](../results/experiments/sst2-groupcv3-bert4epochs-seed42-v2) sont intégrés à l'identique ; les affectations complètes et les prédictions individuelles restent dans les 16 CSV de l'archive locale. Le [manifeste](../results/experiments/archive_manifest.json) détaille cette répartition.

## 2. Données et protocole

Seuls les **67 349 exemples du train officiel SST-2** sont utilisés : 29 780 négatifs et 37 569 positifs (classe positive 1). Le split officiel de validation, de 872 exemples, n'entre ni dans les folds ni dans la sélection d'une configuration. Les indices, textes et labels ont aussi été comparés au train officiel présent dans le cache local lors de cet audit.

Les textes sont normalisés avec `" ".join(sentence.lower().split())` : minuscules et espaces blancs harmonisés, sans suppression d'accents ou de ponctuation. Le SHA-256 UTF-8 complet de ce texte définit le groupe, indépendamment du label. Les **66 978 groupes** sont répartis par `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` avec scikit-learn 1.7.2 et l'ordre officiel des lignes. Les mêmes tableaux d'indices alimentent les deux modèles.

| Fold | Train | Validation interne | Négatifs validation | Positifs validation | Groupes communs |
| --- | --- | --- | --- | --- | --- |
| 1 | 44925 | 22424 | 9841 | 12583 | 0 |
| 2 | 44874 | 22475 | 9983 | 12492 | 0 |
| 3 | 44899 | 22450 | 9956 | 12494 | 0 |

Chaque exemple apparaît exactement une fois en validation hors-fold, et une fois par époque pour BERT. Les validations ne se recouvrent pas en groupes ni en textes normalisés avec leur train. Le nombre de lignes et les proportions de classes ne sont pas supposés égaux. Les ensembles d'apprentissage, eux, se recouvrent entre folds.

Les cinq groupes à labels contradictoires sont **laughably, excruciatingly, sleeper, sillier, the only reason**, soit dix lignes. Toutes les annotations sont conservées, sans vote majoritaire ni suppression. Le [CSV des contradictions](../results/experiments/sst2-groupcv3-bert4epochs-seed42-v2/conflicting_groups.csv) conserve les identifiants et effectifs. Le regroupement bloque les doublons selon cette normalisation, mais pas les paraphrases ou fragments différents d'une même critique/film.

### Configuration et traçabilité

**TF-IDF + LR** reprend exactement les hyperparamètres de la baseline principale : unigrammes/bigrammes, min_df=2, max_df=1, max_features=100 000, minuscules, aucun stopword, sublinear_tf=True, IDF lissée, norme L2 ; LR L2, C=1, lbfgs, max_iter=1000, tol=1e-4, class_weight=None, seed 42. Un Pipeline neuf est ajusté uniquement sur le train du fold. Les fichiers de provenance et le code vérifient les indices ; aucun vocabulaire global n'est appris avant les folds.

**BERT** : `bert-base-uncased`, révision `86b5e0934494bd15c9632b12f734a8a67f723594`, quatre époques, learning rate 2e-5, max_length=64, padding dynamique, batch 16/32, accumulation=1, AdamW, weight decay nul, clipping à 1, scheduler linéaire sans warm-up, seed/data_seed 42. Chaque fold démarre d'un nouveau chargement des poids préentraînés, jamais du modèle d'un fold précédent. Le code, les journaux et l'empreinte commune de la tête initiale étayent cette provenance ; l'absence de poids dans l'archive empêche une inspection indépendante de leurs états finaux.

Les trois exécutions enregistrent **Tesla T4 et FP16**. Versions : PyTorch 2.14.1+cu130, Transformers 4.57.6, Accelerate 1.15.0, datasets 4.8.5, NumPy 2.4.6 et tokenizers 0.22.2. Aucun modèle n'a été réentraîné pour cet audit.

## 3. Comparaison quantitative

Accuracy, précision, rappel et F1 utilisent les vrais labels et les prédictions exportés, classe positive 1. Les moyennes sont **simples sur les trois folds**. Les écarts-types sont **échantillonnaux, ddof=1** ; les scores sont affichés en pourcentages et leur dispersion en points de pourcentage. Aucun arrondi n'entre dans les calculs.

### TF-IDF : trois validations internes

| Fold | Accuracy (%) | Précision (%) | Rappel (%) | F1 (%) | Erreurs |
| --- | --- | --- | --- | --- | --- |
| 1 | 89,8858 | 89,8909 | 92,3627 | 91,1101 | 2268 |
| 2 | 90,3359 | 89,8825 | 93,0916 | 91,4589 | 2172 |
| 3 | 89,8530 | 89,0759 | 93,1967 | 91,0897 | 2278 |

### BERT : douze évaluations réelles

| Fold | Époque | Accuracy (%) | Précision (%) | Rappel (%) | F1 (%) | Loss train en ligne | Loss validation | Erreurs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 94,2695 | 94,8333 | 94,9615 | 94,8974 | 0,238886 | 0,169915 | 1285 |
| 1 | 2 | 94,7467 | 95,7041 | 94,8979 | 95,2993 | 0,129006 | 0,211350 | 1178 |
| 1 | 3 | 94,8894 | 95,7810 | 95,0807 | 95,4295 | 0,080789 | 0,233474 | 1146 |
| 1 | 4 | 94,8626 | 95,2785 | 95,5813 | 95,4297 | 0,049877 | 0,282512 | 1152 |
| 2 | 1 | 94,2914 | 93,8777 | 95,9894 | 94,9218 | 0,240674 | 0,168745 | 1283 |
| 2 | 2 | 94,9633 | 95,5859 | 95,3410 | 95,4633 | 0,130923 | 0,211193 | 1132 |
| 2 | 3 | 94,7942 | 96,2122 | 94,3484 | 95,2712 | 0,078808 | 0,215027 | 1170 |
| 2 | 4 | 94,8610 | 95,2864 | 95,4771 | 95,3817 | 0,047455 | 0,279991 | 1155 |
| 3 | 1 | 94,2940 | 94,4572 | 95,3418 | 94,8974 | 0,239358 | 0,178743 | 1281 |
| 3 | 2 | 94,7305 | 95,2621 | 95,2697 | 95,2659 | 0,129783 | 0,201963 | 1183 |
| 3 | 3 | 94,7216 | 94,9091 | 95,6459 | 95,2761 | 0,077858 | 0,257016 | 1185 |
| 3 | 4 | 94,7751 | 94,9710 | 95,6779 | 95,3232 | 0,047182 | 0,300103 | 1173 |

### Moyennes et variabilité entre folds

| Modèle / époque | Accuracy (%) ± ET | Précision (%) ± ET | Rappel (%) ± ET | F1 (%) ± ET |
| --- | --- | --- | --- | --- |
| TF-IDF | 90,0249 ± 0,2698 | 89,6164 ± 0,4682 | 92,8837 ± 0,4542 | 91,2196 ± 0,2075 |
| BERT époque 1 | 94,2850 ± 0,0134 | 94,3894 ± 0,4814 | 95,4309 ± 0,5198 | 94,9055 ± 0,0141 |
| BERT époque 2 | 94,8135 ± 0,1300 | 95,5174 ± 0,2288 | 95,1695 ± 0,2380 | 95,3428 ± 0,1056 |
| BERT époque 3 | 94,8017 ± 0,0842 | 95,6341 ± 0,6639 | 95,0250 ± 0,6506 | 95,3256 ± 0,0900 |
| BERT époque 4 | 94,8329 ± 0,0501 | 95,1786 ± 0,1799 | 95,5788 ± 0,1004 | 95,3782 ± 0,0533 |

![Comparaison des deux approches sur les mêmes folds](figures/cross_validation/fold_comparison.png)

Figure 1 — Scores par fold et moyenne simple ; barres d'erreur sur la moyenne : écart-type entre les trois folds, pas intervalle de confiance.

### Scores globaux hors-fold (OOF)

Réunir toutes les prédictions donne une métrique sur 67 349 exemples, chaque exemple une seule fois par époque. Ce calcul diffère de la moyenne simple des scores par fold, notamment pour le F1 et l'ECE, qui ne sont pas linéaires. Les légères différences d'effectifs jouent aussi sur l'accuracy pondérée.

| Modèle / époque | Accuracy OOF (%) | F1 OOF (%) | Log-loss OOF | Brier OOF | ECE OOF |
| --- | --- | --- | --- | --- | --- |
| TF-IDF | 90,0251 | 91,2192 | 0,346581 | 0,098942 | 0,146571 |
| BERT époque 1 | 94,2850 | 94,9056 | 0,172467 | 0,046561 | 0,025665 |
| BERT époque 2 | 94,8136 | 95,3427 | 0,208168 | 0,046462 | 0,040297 |
| BERT époque 3 | 94,8017 | 95,3258 | 0,235162 | 0,047530 | 0,044072 |
| BERT époque 4 | 94,8329 | 95,3782 | 0,287519 | 0,048548 | 0,046715 |

BERT dépasse TF-IDF sur chacun des trois folds aux quatre époques dans cette expérience. La comparaison ne constitue pas une ablation des représentations ni une preuve causale d'un mécanisme interne.

## 4. Évolution des quatre époques et définition des losses

![Pertes et scores moyens sur les quatre époques](../results/experiments/sst2-groupcv3-bert4epochs-seed42-v2/bert_learning_curves.png)

Figure 2 — Figure historique conservée octet pour octet : moyenne ± écart-type (ddof=1). La loss train est une moyenne en ligne pondérée par le nombre d'exemples des batches, avec dropout et paramètres évolutifs. Elle n'est ni une réévaluation du train au modèle final ni la dernière fenêtre des logs. La validation est évaluée au modèle fixé en fin d'époque.

![Scores par fold et moyenne avec axes agrandis](figures/cross_validation/epoch_scores.png)

Figure 3 — Vue agrandie des scores pour rendre lisibles les petits gains. Les axes verticaux sont resserrés et explicitement exprimés en pourcentage ; les lignes colorées sont les folds, la ligne noire leur moyenne ± écart-type (ddof=1). L'agrandissement ne représente pas une différence statistiquement significative.

| Époque | Train en ligne ± ET | Validation Trainer ± ET | Log-loss logits ± ET | Log-loss probabilités ± ET |
| --- | --- | --- | --- | --- |
| 1 | 0,2396 ± 0,0009 | 0,1725 ± 0,0055 | 0,1725 ± 0,0055 | 0,1725 ± 0,0055 |
| 2 | 0,1299 ± 0,0010 | 0,2082 ± 0,0054 | 0,2082 ± 0,0054 | 0,2082 ± 0,0054 |
| 3 | 0,0792 ± 0,0015 | 0,2352 ± 0,0210 | 0,2352 ± 0,0210 | 0,2352 ± 0,0210 |
| 4 | 0,0482 ± 0,0015 | 0,2875 ± 0,0110 | 0,2875 ± 0,0110 | 0,2875 ± 0,0110 |

La dernière fenêtre de training loss est conservée séparément dans `training_loss_last_log` et correspond au dernier log de chaque historique. Le compteur de suivi couvre exactement le train de chaque fold. Les historiques journalisent tous les 100 pas, pas chaque batch : **la moyenne en ligne ne peut pas être recalculée intégralement depuis ces seuls logs**. Sa définition est contrôlée dans `CVTrackedTrainer` et `CVEpochRecorder`, et sa valeur est conservée telle qu'exportée.

Entre les époques 1 et 2, le gain moyen d'accuracy est de **0,5285 pp**. Entre les époques 2 et 4, il n'est plus que de **0,0194 pp**, et celui du F1 de **0,0353 pp**. L'accuracy augmente de l'époque 2 à 4 dans 2/3 folds ; le fold 2 régresse légèrement. Les trajectoires ne sont pas strictement monotones.

| Fold | Époques | Erreurs corrigées | Nouvelles erreurs | Gain net de bonnes décisions |
| --- | --- | --- | --- | --- |
| 1 | 2 → 4 | 211 | 185 | 26 |
| 2 | 2 → 4 | 211 | 234 | -23 |
| 3 | 2 → 4 | 212 | 202 | 10 |

Le gain net réuni entre les époques 2 et 4 est de **13 décisions sur 67 349**. Ces différences sont descriptives. Aucun test confirmatoire préspécifié n'a été conduit ; cette étude ne démontre pas une amélioration statistiquement significative après l'époque 2. Trois folds dépendants et une seule seed ne suffisent pas à établir une supériorité robuste. L'époque 2 ne doit pas être présentée comme universellement optimale.

## 5. Confiance et qualité probabiliste

La log-loss pénalise fortement une faible probabilité de la vraie classe ; Brier mesure l'erreur quadratique de la probabilité positive. L'ECE utilise dix intervalles de confiance de largeur 0,1, avec `min(int(confiance*10), 9)`, et agrège les écarts absolus entre fréquence de correction et confiance. Des valeurs plus faibles sont préférables, mais Brier et log-loss ne mesurent pas seulement la calibration ; l'ECE dépend des intervalles et de l'échantillon.

![Log-loss, Brier et ECE au cours des époques](../results/experiments/sst2-groupcv3-bert4epochs-seed42-v2/bert_probability_metrics.png)

Figure 4 — Figure historique conservée ; moyenne ± écart-type entre folds.

| Époque | Brier ± ET | ECE ± ET | Confiance moyenne (%) ± ET | Confiance sur erreurs (%) ± ET |
| --- | --- | --- | --- | --- |
| 1 | 0,0466 ± 0,0006 | 0,0257 ± 0,0042 | 96,8516 ± 0,4283 | 85,5612 ± 1,2900 |
| 2 | 0,0465 ± 0,0008 | 0,0403 ± 0,0007 | 98,8432 ± 0,0897 | 92,7347 ± 0,6378 |
| 3 | 0,0475 ± 0,0007 | 0,0441 ± 0,0017 | 99,2090 ± 0,1510 | 94,3058 ± 0,7161 |
| 4 | 0,0485 ± 0,0005 | 0,0467 ± 0,0006 | 99,5044 ± 0,0336 | 95,9208 ± 0,3524 |

![Évolution de la confiance et des erreurs confiantes](figures/cross_validation/confidence_evolution.png)

Figure 5 — Traits fins : folds individuels. Marqueurs et barres : moyenne simple ± écart-type (ddof=1). La fraction de droite a pour dénominateur les erreurs du fold, pas tous les exemples.

Le tableau suivant réunit les prédictions OOF. Les confiances sont donc pondérées par les nombres d'exemples ou d'erreurs ; les proportions d'erreurs fortement confiantes sont des rapports de sommes, distincts de la moyenne simple des trois proportions.

| Époque | Erreurs OOF | Confiance globale | Confiance sur erreurs | Erreurs ≥90 % / erreurs | Nombre ≥90 % | Nombre >99 % | Tous exemples : confiance ≥99 % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 3849 | 96,8515 % | 85,5601 % | 52,9228 % | 2037 | 260 | 54,3527 % |
| 2 | 3493 | 98,8432 % | 92,7267 % | 78,3567 % | 2737 | 1179 | 85,7830 % |
| 3 | 3501 | 99,2089 % | 94,3015 % | 83,4333 % | 2921 | 1632 | 90,9472 % |
| 4 | 3480 | 99,5044 % | 95,9200 % | 87,6724 % | 3051 | 2268 | 95,3229 % |

Les trois folds voient leur validation loss augmenter de l'époque 1 à 4, pendant que la loss train diminue. La moyenne de validation loss passe de 0,172468 à 0,287535, et l'ECE de 0,025674 à 0,046715. Brier s'améliore légèrement de l'époque 1 à 2 en moyenne, puis se dégrade ; il ne faut pas le décrire comme strictement croissant dès le début.

### Contrôles numériques des pertes

La log-loss a été recalculée depuis les probabilités exportées et, de façon stable, depuis les logits. La comparaison utilise aussi la loss de validation enregistrée par Trainer, conservée sans modification. Sur les douze évaluations, le plus grand écart absolu probabilités/logits vaut **1.554e-15** ; le plus grand écart absolu Trainer/logits vaut **2.113e-05**. Ces petits écarts sont compatibles avec des différences de précision et d'agrégation ; leur cause exacte n'est pas isolée. Les métriques discrètes correspondent exactement aux prédictions. Les détails sont dans [prediction_audit.csv](../results/experiments/analysis/prediction_audit.csv).

## 6. Interprétation prudente du risque de surapprentissage

**Faits mesurés :** l'amélioration de classification se concentre dans les premières époques, puis devient faible et hétérogène ; les probabilités se concentrent davantage vers 0/1 et les erreurs deviennent plus confiantes. La log-loss augmente dans chaque fold et plusieurs indicateurs probabilistes se dégradent après l'époque 2.

**Hypothèse explicative :** une décision légèrement plus souvent correcte peut coexister avec quelques décisions incorrectes beaucoup plus confiantes. L'accuracy dépend seulement de l'argmax, alors que la log-loss dépend de la probabilité attribuée au vrai label. Ces observations suggèrent un risque de surajustement probabiliste. Elles ne démontrent ni une cause interne de BERT, ni un surapprentissage définitif à partir de la seule hausse de loss, ni une détérioration sous le niveau TF-IDF.

**Scheduler :** le run principal était planifié sur deux époques, tandis que cette expérience est planifiée sur quatre. La trajectoire du learning rate diffère dès les deux premières époques, même avec la même valeur initiale 2e-5. La CV change également le train et la validation utilisés ; ses deux premières époques ne répètent donc pas exactement l'expérience principale.

### Coût de calcul enregistré

| Fold | Étapes | Temps de fin de fold (s) | Pic GPU alloué (Gio) |
| --- | --- | --- | --- |
| 1 | 11232 | 1138,69 | 2,092 |
| 2 | 11220 | 1173,70 | 2,089 |
| 3 | 11228 | 1279,21 | 2,084 |

Les bilans de fin de fold cumulent **3591,60 s**, contre **3590,26 s** pour les captures des métriques d'époque 4 : les instants de mesure diffèrent, notamment autour de la fin des sauvegardes. Les valeurs sources restent intactes. Téléchargements, interruptions et calcul perdu après le dernier checkpoint ne sont pas inclus. Le plan représente **538 792 présentations d'exemples à BERT** et **269 396 prédictions de validation interne**. Les présentations sont quatre fois celles du run principal à deux époques, sans impliquer une durée exactement multipliée par quatre. Le temps TF-IDF cumulé de 8,87 s couvre seulement l'apprentissage CPU ; aucun benchmark matériel équitable n'en est déduit.

## 7. Limites et reproductibilité

- Trois folds, une seule seed et ensembles d'apprentissage recouvrants : écarts-types descriptifs, sans intervalle de confiance ni estimation complète de variabilité.
- Aucun test indépendant nouveau pour confirmer un choix d'époque ; aucune sélection sur la validation officielle.
- Groupement limité aux textes exactement identiques après normalisation ; paraphrases, fragments et dépendances par film/critique restent possibles.
- Cinq groupes contradictoires conservés, et contexte parfois tronqué à 64 tokens ; pas de correction opportuniste des labels.
- Trajectoires d'optimisation et ensembles d'évaluation différents du run principal ; aucune comparaison directe des pourcentages CV aux scores officiels.
- Moyenne train en ligne non reconstructible depuis les seules fenêtres de logs ; définitions de pertes distinctes.
- L'archive contient des résultats, pas les poids et états d'optimiseur nécessaires à une reprise ou à une nouvelle inférence.

Le [notebook complémentaire](../notebooks/experiments_cross_validation.ipynb) conserve les sorties réelles et `RUN_EXPERIMENT=False` protège sa version remise. L'ancien sélecteur historique `CV_SELECTED_FOLDS=[2, 3]` explique les sorties de la dernière session ; le fold 1 était déjà sauvegardé. Aucun `FOLDS_TO_RUN` concurrent n'est introduit. Le [README des résultats](../results/experiments/README.md) documente fichiers, régénération CPU, audit avec archive et limites de reprise.

## 8. Conclusion

Sur ces trois validations internes groupées de SST-2, BERT dépasse TF-IDF + régression logistique avec une dispersion faible entre folds. Les gains de classification après l'époque 2 sont très faibles, alors que la confiance augmente et que plusieurs mesures probabilistes se dégradent. Cette divergence justifie de surveiller le surajustement probabiliste sans conclure à une cause interne démontrée ni à une époque universellement optimale. Les résultats complètent l'expérience principale à deux époques ; ils ne remplacent ni sa validation officielle ni un test indépendant.

## 9. Vérifications effectuées

L'audit complet contrôle **15 ensembles d'exports**, 67 349 prédictions TF-IDF et 269 396 prédictions BERT : CRC, empreintes, affectations, groupes, labels, probabilités, logits, argmax, métriques, historiques, agrégats et OOF. Le [certificat de vérification](../results/experiments/analysis/verification.json) précise la portée du contrôle ; le [CSV des transitions](../results/experiments/analysis/epoch_transitions.csv) documente les corrections et régressions appariées, sans test de significativité ajouté a posteriori. Aucun entraînement n'a été exécuté pour ce reporting. Les résultats et les 71 cellules du notebook principal sont inchangés.
