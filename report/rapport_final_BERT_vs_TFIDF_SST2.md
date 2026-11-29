# BERT vs TF-IDF sur SST-2
Classification binaire du sentiment — rapport scientifique final

Module 7 : Transformers et BERT

Élèves : Tiendrebeogo Baowendsom Arlette, RABO Gueriatou et Serge-Désiré ZOLA

Échéance : 29 novembre 2026 à 23h55

Dépôt : https://github.com/gueri-jpg/nlp-bert-vs-tfidf-sst2

Expérience principale : validation officielle de 872 exemples, BERT-base à deux époques.
Étude complémentaire : validation croisée groupée du train, quatre époques par fold.

<!-- SOMMAIRE -->

## 1. Introduction

La classification de sentiments consiste ici à prédire si une critique de film
exprime un jugement négatif ou positif. Le projet universitaire compare une
représentation lexicale TF-IDF suivie d'une régression logistique à un encodeur
BERT préentraîné, adapté par apprentissage supervisé. L'objectif est de mesurer
les performances sur la même validation SST-2, d'examiner les erreurs et de
discuter les limites des probabilités prédites.

La démarche associe la mise en œuvre des deux approches, leur évaluation quantitative
et l'analyse qualitative de leurs erreurs. L'expérience principale repose sur un
fine-tuning de deux époques. Une validation croisée groupée à trois folds et quatre
époques, ainsi qu'une étude de l'encodeur gelé, approfondissent l'analyse dans des
protocoles distincts. Les interprétations reposent sur les prédictions et historiques
des apprentissages réalisés.

## 2. Jeu de données et protocole d'évaluation

SST-2 est la configuration binaire du Stanford Sentiment Treebank utilisée dans
GLUE. Les textes sont des critiques de films en anglais ; le train contient
aussi des fragments annotés. Les classes sont 0 = négatif et 1 = positif. Le
train officiel sert à apprendre les modèles et la validation officielle à les
évaluer. Les labels du test officiel ne sont pas exploités.

Tableau 1 — Effectifs et longueurs en mots, recalculés depuis les mêmes splits officiels que ceux du notebook.

| Split | Exemples | Négatifs | Positifs | Mots moyens | Médiane | 95e percentile |
| --- | --- | --- | --- | --- | --- | --- |
| Train | 67349 | 29780 | 37569 | 9,41 | 7 | 26,00 |
| Validation officielle | 872 | 428 | 444 | 19,55 | 19 | 34,45 |

Les longueurs moyennes diffèrent entre le train, qui contient de nombreux
fragments, et les phrases de validation. Aucun texte entier identique après
normalisation n'a été détecté entre ces deux splits. Cela n'exclut pas des
dépendances entre fragments ou critiques apparentées. Les deux approches sont
évaluées sur les mêmes 872 identifiants, textes et labels, dont l'identité a été
contrôlée depuis leurs CSV.

La validation est observée pendant l'entraînement BERT. Elle n'est donc pas un
test final indépendant. Aucun réglage opportuniste d'hyperparamètres ni sélection
de la meilleure époque sur cette validation n'est effectué dans le protocole.

## 3. Baseline TF-IDF et régression logistique

TF-IDF représente chaque texte par des poids lexicaux : le terme est valorisé
dans son document et pondéré par sa rareté dans le corpus d'apprentissage. Les
unigrammes et bigrammes conservent certains voisinages locaux. Cette représentation
ne produit pas une représentation contextuelle de chaque occurrence comme BERT.
La régression logistique apprend une séparation linéaire régularisée entre les
deux sentiments.

Le vocabulaire, les IDF et le classifieur sont ajustés uniquement sur le train.
La référence de phase 1, commit ecb4c82, est préservée ; les réexécutions historiques
dans Colab ne remplacent pas ses exports.

Tableau 2 — Hyperparamètres effectivement utilisés pour la baseline.

| Composant | Configuration |
| --- | --- |
| TF-IDF | ngram_range=(1,2), min_df=2, max_df=1, max_features=100 000 |
| Pondération | minuscules ; aucun stopword ; sublinear_tf=True ; use_idf=True ; smooth_idf=True ; norme L2 |
| Régression logistique | C=1 ; pénalité L2 ; solver=lbfgs ; max_iter=1000 ; tol=1e-4 ; class_weight=None ; random_state=42 |
| Dimensions apprises | 74 055 caractéristiques |

L'apprentissage CPU enregistré dure 6,43 s. Ce temps
couvre l'ajustement, et ne constitue pas un benchmark équitable face à une durée
BERT incluant les validations et sauvegardes sur GPU.

## 4. BERT-base et fine-tuning supervisé

Le modèle utilisé est **bert-base-uncased**, le BERT-base original, d'environ
110 millions de paramètres ; le contrôle du notebook compte 109 483 778 paramètres
entraînables, tête binaire comprise. DistilBERT était une alternative CPU
facultative mentionnée dans le cours ; l'expérience réalisée utilise BERT-base.

WordPiece décompose les mots en sous-unités. Le tokenizer ajoute [CLS] en début
et [SEP] en fin de séquence. Le padding égalise les longueurs dans un batch ;
l'attention mask distingue les positions actives des positions complétées. La
longueur maximale 64 a été choisie à partir des longueurs du train, sans optimiser
les scores de validation. La troncature peut retirer du contexte.

Le préentraînement Masked Language Modeling (MLM) apprend à reconstruire des
tokens masqués et fournit des représentations contextuelles. Pour cette tâche,
la représentation de [CLS] passe par le pooler et une tête binaire. Le fine-tuning
supervisé adapte l'encodeur et cette tête aux labels SST-2. Ce cadre théorique
n'établit pas quel mécanisme interne cause une amélioration ou une erreur précise.
Références : [Devlin et al., 2019](https://aclanthology.org/N19-1423/) et
[fiche BERT-base](https://huggingface.co/google-bert/bert-base-uncased).

Tableau 3 — Configuration de l'expérience principale réellement exécutée.

| Paramètre | Valeur |
| --- | --- |
| Modèle | bert-base-uncased ; nouvelle tête binaire après seed 42 |
| Programme | 2 époques ; learning rate 2e-5 ; seed/data_seed=42 ; 8 420 étapes |
| Entrées | max_length=64 ; padding dynamique ; batch train/validation=16/32 ; accumulation=1 |
| Optimisation | AdamW ; weight decay=0 ; scheduler linéaire sans warm-up ; clipping à 1 |
| Matériel | Google Colab, Tesla T4, FP16 |
| Versions | Python 3.13.16 ; PyTorch 2.14.1+cu130 ; Transformers 4.57.6 ; Accelerate 1.15.0 |

Le modèle de fin d'époque 2 est évalué sans sélection de la meilleure époque.
La durée retenue est 789,70 s, validations et sauvegardes
comprises. Le smoke test antérieur de deux étapes sur 16 exemples, avec huit
prédictions de validation, n'est pas une évaluation finale et n'entre dans aucune
comparaison de performances.

## 5. Performances sur la validation officielle

Les métriques ci-dessous ont été recalculées depuis les CSV et comparées aux JSON.
Précision, rappel et F1 concernent la classe positive 1. Les écarts sont calculés
avant arrondi et exprimés en points de pourcentage (pp).

Tableau 4 — Comparaison principale sur les mêmes 872 exemples.

| Mesure | TF-IDF + LR | BERT | Écart BERT − TF-IDF |
| --- | --- | --- | --- |
| Accuracy | 80,50 % | 92,55 % | +12,04 pp |
| Précision positive | 78,31 % | 92,02 % | +13,71 pp |
| Rappel positif | 85,36 % | 93,47 % | +8,11 pp |
| F1 positif | 81,68 % | 92,74 % | +11,06 pp |
| Erreurs | 170 | 65 | −105 |

![Comparaison des performances](figures/performance_comparison.png)

Figure 1 — Accuracy, précision, rappel et F1 sur la validation officielle. Les écarts affichés sont calculés avant arrondi.

![Matrices de confusion](figures/confusion_matrices.png)

Figure 2 — Matrices TF-IDF et BERT, même échelle de couleurs. Lignes : vrais labels ; colonnes : prédictions ; ordre négatif, positif.

TF-IDF produit la matrice [[323, 105], [65, 379]], contre [[392, 36], [29, 415]]
pour BERT. Les faux positifs passent de 105 à 36 et les faux négatifs de 65 à 29.
Précision et rappel progressent simultanément. BERT prend 807 décisions correctes
contre 702 pour TF-IDF, soit 105 de plus et une réduction relative des erreurs
de 61,76 % sur ce split.

## 6. Comparaison appariée et test exact de McNemar

La fusion par idx vérifie l'unicité, l'identité des textes et celle des labels.
La comparaison appariée montre les corrections de BERT et les cas où la baseline
conserve un avantage.

Tableau 5 — Résultats appariés couvrant les 872 exemples.

| Situation | Nombre | Part |
| --- | --- | --- |
| Les deux réussissent | 671 | 76,95 % |
| Les deux échouent | 34 | 3,90 % |
| BERT seul réussit | 136 | 15,60 % |
| TF-IDF seul réussit | 31 | 3,56 % |

![Succès et erreurs appariés](figures/paired_outcomes.png)

Figure 3 — BERT corrige 136 erreurs de TF-IDF et introduit 31 erreurs sur des cas réussis par la baseline. Le gain net est 105.

Le test exact bilatéral de McNemar donne **p ≈ 6,883 × 10⁻¹⁷**, sur les 167 paires
discordantes (136 contre 31). Le calcul est un test binomial exact de paramètre
0,5, également vérifié par somme des probabilités binomiales. Il teste la symétrie
des taux d'erreur appariés, pas directement le F1.

Cette asymétrie est marquée pour ces modèles fixés et cette validation. Elle
ne démontre pas un mécanisme causal de BERT, ne mesure pas la variabilité entre
seeds et suppose l'indépendance des observations. Des phrases issues d'une même
critique ou d'un même film peuvent limiter cette hypothèse.

## 7. Analyse qualitative de dix erreurs réelles

Les dix exemples suivants sont tous des erreurs du BERT final dans le fichier
des 65 erreurs. Cinq sont réussis par TF-IDF et cinq sont des erreurs communes.
La sélection est illustrative et non aléatoire. Les catégories se recouvrent ;
elles décrivent des difficultés linguistiques visibles, jamais des causes internes
prouvées. La confiance est la probabilité de la classe prédite, pas une garantie
de correction. Les labels du corpus sont conservés, même lorsqu'ils semblent ambigus.

### 7.1 Négations, portée et expressions idiomatiques

#### Exemple 411 — Négations et opposition

*i do n't mind having my heartstrings pulled , but do n't treat me like a fool .*

Réel : 0 ; BERT : 1 ; TF-IDF : 0 ; confiance BERT : 98,07 %.

Hypothèse : La concession initiale (« I don't mind ») est suivie d'un reproche introduit par « but ». La portée respective de la concession et du reproche est une difficulté possible.

#### Exemple 724 — Négation idiomatique

*it 's everything you do n't go to the movies for .*

Réel : 0 ; BERT : 1 ; TF-IDF : 0 ; confiance BERT : 99,96 %.

Hypothèse : La négation renverse une formule qui pourrait sinon être élogieuse : le film représente ce que l'on ne recherche pas au cinéma. L'interprétation globale de l'idiome est une piste.

#### Exemple 770 — Absence d'une réaction positive

*i do n't think i laughed out loud once .*

Réel : 0 ; BERT : 1 ; TF-IDF : 0 ; confiance BERT : 70,74 %.

Hypothèse : Le locuteur ne rapporte aucun éclat de rire. La négation et « once » orientent ici vers une appréciation négative, sans prouver quel indice BERT a manqué.

#### Exemple 172 — Idiome enthousiaste sous négation

*it seems like i have been waiting my whole life for this movie and now i ca n't wait for the sequel .*

Réel : 1 ; BERT : 0 ; TF-IDF : 0 ; confiance BERT : 58,36 %.

Hypothèse : « can't wait for the sequel » exprime une impatience positive malgré sa forme négative. Une lecture trop littérale serait une hypothèse, pas une observation du calcul de BERT.

#### Exemple 728 — Négation d'un jugement négatif / litote

*but taken as a stylish and energetic one-shot , the queen of the damned can not be said to suck .*

Réel : 1 ; BERT : 0 ; TF-IDF : 0 ; confiance BERT : 78,21 %.

Hypothèse : « cannot be said to suck » atténue ou inverse la critique, avec « stylish and energetic » comme appréciation positive. La négation indirecte est une difficulté plausible, sans causalité démontrée.

### 7.2 Concessions et opinions mixtes

#### Exemple 205 — Éloge familier / opinion mixte

*falls neatly into the category of good stupid fun .*

Réel : 1 ; BERT : 0 ; TF-IDF : 1 ; confiance BERT : 85,23 %.

Hypothèse : « good stupid fun » peut exprimer un plaisir assumé malgré l'adjectif péjoratif « stupid ». Une difficulté de composition du jugement est plausible, sans indice sur le mécanisme interne.

#### Exemple 93 — Valorisation concessive

*if steven soderbergh 's \` solaris ' is a failure it is a glorious failure .*

Réel : 1 ; BERT : 0 ; TF-IDF : 0 ; confiance BERT : 85,33 %.

Hypothèse : « glorious failure » associe un échec à une valorisation paradoxale. Le label positif retient cette valorisation ; l'extrait peut conserver une ambivalence sans contexte supplémentaire.

### 7.3 Ambiguïté lexicale et humour

#### Exemple 112 — Ambiguïté lexicale / humour

*hilariously inept and ridiculous .*

Réel : 1 ; BERT : 0 ; TF-IDF : 0 ; confiance BERT : 99,73 %.

Hypothèse : « hilariously » peut valoriser le plaisir comique, tandis que « inept and ridiculous » peut aussi être une critique. Le label positif est celui du corpus ; ni l'ironie ni une annotation erronée ne sont établies.

### 7.4 Ironie ou sarcasme possibles

#### Exemple 580 — Comparaison défavorable / sarcasme possible

*it takes a certain kind of horror movie to qualify as \` worse than expected , ' but ghost ship somehow manages to do exactly that .*

Réel : 0 ; BERT : 1 ; TF-IDF : 0 ; confiance BERT : 98,39 %.

Hypothèse : « worse than expected » reste négatif malgré la tournure « manages to do exactly that ». Cette réussite formulée comme un échec peut se lire comme sarcastique ; cette lecture n'est pas démontrée.

#### Exemple 183 — Éloge conditionnel / ironie possible

*the lower your expectations , the more you 'll enjoy it .*

Réel : 0 ; BERT : 1 ; TF-IDF : 1 ; confiance BERT : 99,95 %.

Hypothèse : Le plaisir est conditionné à de faibles attentes, ce qui peut constituer un jugement défavorable. Une lecture ironique est possible, mais la phrase seule ne la démontre pas.

## 8. Évolution de l'entraînement principal et confiance

Tableau 6 — Les deux validations et les dernières fenêtres de training loss précédentes.

| Époque | Étape validation | Loss train (fenêtre) | Étape fenêtre | Validation loss | Accuracy | F1 positif |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 4210 | 0,160300 | 4200 | 0,253271 | 91,8578 % | 92,0670 % |
| 2 | 8420 | 0,096000 | 8400 | 0,291790 | 92,5459 % | 92,7374 % |

![Pertes et scores des deux époques](figures/training_curves.png)

Figure 4 — Training loss par fenêtres de logs et validation loss ; accuracy et F1 aux deux validations.

Les pertes train 0,160300 et 0,096000 sont les dernières fenêtres journalisées,
aux étapes 4 200 et 8 400 ; elles ne sont pas des moyennes d'époque. Les validations
ont lieu à 4 210 et 8 420. Le résumé Trainer fournit encore une autre mesure,
une train_loss agrégée de 0,167511. La loss train avec dropout et paramètres
évolutifs ne se compare pas directement à une validation au modèle fixé.

Les fenêtres de training loss diminuent et la validation loss augmente de
0,253271 à 0,291790, tandis que l'accuracy et le F1 progressent. Une classification
plus souvent correcte peut coexister avec certaines erreurs beaucoup plus
confiantes : l'accuracy dépend de l'argmax ; la log-loss pénalise la faible
probabilité de la vraie classe. Cela constitue un signal à surveiller, sans
démontrer un surapprentissage à partir de deux époques et de la seule hausse de loss.

![Confiance et contribution à la perte](figures/confidence_distribution.png)

Figure 5 — Confiance finale et contributions à la log-loss sur la validation officielle.

Parmi les 65 erreurs finales, 48 ont une confiance d'au moins 90 %, dont 20 au-delà
de 99 %. La log-loss reconstruite en float64 depuis les logits est 0,291784328,
contre 0,291790426 pour Trainer : écart d'environ 6,10 × 10⁻⁶, documenté sans
modifier les résultats. Les différences de précision ou d'agrégation sont des
explications possibles, non isolées expérimentalement.

Les probabilités individuelles de l'époque 1 n'ont pas été exportées ; on ne
peut donc pas attribuer la hausse à une évolution précise de confiance sur les
mêmes erreurs. Les observations sont distinguées des hypothèses explicatives.

## 9. Étude complémentaire : validation croisée groupée

Cette expérience facultative utilise exclusivement les 67 349 exemples du train
officiel. Les 872 exemples de validation officielle n'y participent pas. Ses
scores internes ne remplacent pas les scores principaux et ne leur sont pas
directement comparables.

Les groupes sont les SHA-256 des textes normalisés par
`" ".join(sentence.lower().split())`. Le découpage est
`StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` avec scikit-learn
1.7.2. Les mêmes folds servent aux deux modèles, avec zéro groupe ou texte normalisé
commun entre train et validation de chaque fold. Chaque exemple est validé une
fois par époque. Les cinq groupes contradictoires, dix lignes, sont conservés :
laughably, excruciatingly, sleeper, sillier, the only reason.

Tableau 7 — Partitions internes de l'expérience complémentaire.

| Fold | Train | Validation interne | Négatifs / positifs validation | Groupes communs |
| --- | --- | --- | --- | --- |
| 1 | 44925 | 22424 | 9 841 / 12 583 | 0 |
| 2 | 44874 | 22475 | 9 983 / 12 492 | 0 |
| 3 | 44899 | 22450 | 9 956 / 12 494 | 0 |

TF-IDF est réajusté indépendamment dans chaque train interne, avec les mêmes
hyperparamètres que la baseline principale. Chaque BERT recharge le préentraînement
d'origine puis suit quatre époques, seed 42, LR 2e-5, longueur 64, batch 16/32,
T4 et FP16. Les journaux et empreintes initiales étayent ces réinitialisations ;
les poids finaux ne sont pas inclus dans l'archive. Le scheduler planifié sur
quatre époques a une trajectoire différente de celui du run principal à deux
époques, y compris pendant les deux premières.

Tableau 8 — Moyennes simples et écarts-types entre les trois folds ; scores en pourcentage et dispersion en points. Convention : ddof=1.

| Modèle / époque | Accuracy moyenne ± ET | F1 positif moyen ± ET | Train loss en ligne | Validation loss |
| --- | --- | --- | --- | --- |
| TF-IDF | 90,0249 ± 0,2698 | 91,2196 ± 0,2075 | — | — |
| BERT époque 1 | 94,2850 ± 0,0134 | 94,9055 ± 0,0141 | 0,239639 | 0,172468 |
| BERT époque 2 | 94,8135 ± 0,1300 | 95,3428 ± 0,1056 | 0,129904 | 0,208169 |
| BERT époque 3 | 94,8017 ± 0,0842 | 95,3256 ± 0,0900 | 0,079152 | 0,235173 |
| BERT époque 4 | 94,8329 ± 0,0501 | 95,3782 ± 0,0533 | 0,048171 | 0,287535 |

![Scores des quatre époques de BERT](figures/cross_validation/epoch_scores.png)

Figure 6 — Folds individuels et moyenne ± écart-type. Les axes verticaux sont resserrés pour montrer les petits écarts ; ce ne sont pas des intervalles de confiance.

La moyenne simple entre folds et la métrique globale hors-fold (OOF) sont
distinctes, notamment pour le F1 et l'ECE. Les prédictions OOF réunissent une
décision par exemple et par époque ; leurs scores ne sont pas un test indépendant.
Les écarts-types décrivent trois folds aux trains recouvrants, pas trois seeds
indépendantes ni une incertitude complète.

Entre les époques 2 et 4, le gain moyen d'accuracy n'est que de 0,0194 point et
celui du F1 de 0,0353 point. Les transitions appariées donnent 13 bonnes décisions
nettes supplémentaires sur 67 349, avec une légère régression dans le fold 2.
Aucun test confirmatoire préspécifié ne démontre une amélioration statistiquement
significative après l'époque 2, ni une époque universellement optimale.

![Qualité probabiliste en validation croisée](../results/experiments/sst2-groupcv3-bert4epochs-seed42-v2/bert_probability_metrics.png)

Figure 7 — Moyenne ± écart-type de la log-loss, du Brier score et de l'ECE à dix intervalles de confiance.

La log-loss moyenne passe de 0,172467 à 0,287519 et l'ECE de 0,025674 à 0,046715.
Brier s'améliore légèrement à l'époque 2, puis se dégrade. La confiance globale
OOF passe de 96,85 % à 99,50 % ; la part d'erreurs OOF confiantes à au moins 90 %
passe de 52,92 % à 87,67 %. La loss train en ligne diminue et la validation loss
augmente dans les trois folds.

Ces observations suggèrent un risque de surajustement probabiliste. Elles ne
démontrent pas une cause interne précise, une détérioration sous TF-IDF ou une
généralisation à d'autres datasets. Les moyennes train en ligne ne sont pas
reconstructibles intégralement depuis les logs espacés de 100 étapes. Les écarts
numériques maximaux observés sont 2,113 × 10⁻⁵ entre Trainer et logits, et environ
1,554 × 10⁻¹⁵ entre log-loss depuis probabilités et depuis logits.

Le plan représente 538 792 présentations d'exemples et 269 396 prédictions BERT.
Les bilans finaux cumulent environ 3 591,60 s sur T4 ; les captures des métriques
d'époque 4 totalisent 3 590,26 s, prises à un instant légèrement antérieur.
Téléchargements, interruptions et calcul perdu sont exclus. Le rapport détaillé
`report/cross_validation_analysis.md` fournit les douze évaluations, les calculs
OOF, les coûts et les contrôles de provenance.

## 10. Réplication indépendante et BERT avec encodeur gelé

Les deux configurations sont entraînées pendant deux époques et 8 420 étapes, sur Tesla T4 en FP16.
L'évaluation utilise les mêmes identifiants, textes et labels de validation.
Les paramètres initiaux sont identiques selon les manifestes ; l'encodeur gelé reste inchangé
et seule sa tête est ajustée, tandis que l'encodeur et la tête du full sont adaptés.

**Le dropout de l'encodeur gelé reste actif pendant l'apprentissage.**
Ces résultats ne décrivent pas une extraction déterministe en mode évaluation. Full : LR 2e-5 ; tête frozen : LR 1e-3.
Leurs écarts ne sont pas attribuables exclusivement au gel. La dernière époque est imposée, sans sélection de meilleure époque.

## 11. Tableau des quatre configurations

| Configuration | Accuracy | Précision | Rappel | F1 positif | Erreurs | Paramètres entraînables | Époques |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF historique | 80,50 % | 78,31 % | 85,36 % | 81,68 % | 170 | non exporté | — |
| BERT full historique | 92,55 % | 92,02 % | 93,47 % | 92,74 % | 65 | 109483778 | 2 |
| BERT full reproduit | 92,32 % | 91,61 % | 93,47 % | 92,53 % | 67 | 109483778 | 2 |
| Frozen BERT | 80,39 % | 78,38 % | 84,91 % | 81,51 % | 171 | 1538 | 2 |

![Quatre configurations](figures/phase4/four_configurations.png)

![Matrices des nouveaux runs](figures/phase4/new_runs_confusion_matrices.png)

Écart full reproduit − frozen : **11,9266 points d'accuracy**, soit **104 erreurs de moins** ; **11,0171 points de F1**.
La réplication full comporte deux erreurs de plus que le full historique (−0,2294 point d'accuracy).
Le nombre de coefficients TF-IDF historique n'est pas disponible ; il n'est pas reconstitué par réentraînement.

L'analyse appariée compte 674 succès communs et 40 erreurs communes : 131 exemples sont réussis uniquement par le full reproduit, contre 27 uniquement par frozen. Le test exact bilatéral de McNemar (exploratoire, p brute ≈ 1,3786 × 10⁻¹⁷) souligne cette asymétrie sur cette validation, sans isoler l'effet causal du gel. Les durées enregistrées, environ 824 s pour full et 210 s pour frozen (rapport d'environ 3,9), incluent évaluations et exports et ne constituent pas un benchmark strictement comparable.

## 12. Époques, confiance et coût

| Run | Époque | Loss val. | Accuracy | F1 |
|---|---:|---:|---:|---:|
| full | 1 | 0,277378 | 92,20 % | 92,31 % |
| full | 2 | 0,296177 | 92,32 % | 92,53 % |
| frozen | 1 | 0,434480 | 80,85 % | 79,61 % |
| frozen | 2 | 0,427828 | 80,39 % | 81,51 % |

![Suivi des nouveaux runs](figures/phase4/new_runs_training.png)

Le full améliore légèrement accuracy/F1 pendant que la validation loss augmente. Parmi ses 67 erreurs,
48 ont une confiance ≥ 90 %, dont 20 ≥ 99 %. Cela ne suffit pas seul à prouver un surapprentissage.
Le frozen perd légèrement en accuracy entre les deux époques tandis que son F1 s'améliore ; l'époque 2 reste celle du protocole.
Les losses train tracées sont des fenêtres de logs, non des moyennes d'époque.
Les log-loss des CSV finaux sont 0,2961534695 et 0,4277857932 ; leurs écarts aux évaluations d'époque 2,
environ 2,90e-5 et 4,09e-5, sont conservés sans correction arbitraire.
Les durées murales incluant exports sont 823,6 s (full) et 209,9 s (frozen), pas un benchmark matériel isolé.

## 13. Analyse qualitative de cinq phrases inédites

Modèle : `sst2-bert-full-replication-seed42-v2`. Empreinte déclarée :
`be012374f1c4fd953ed6d8f5eeeab2e7c390d6cea2d13dac0457b32add052a90`.
Le checkpoint historique reste absent ; ces prédictions appartiennent au nouveau run.
Les interprétations humaines ne sont pas des labels officiels. Aucun score de généralisation sur cinq phrases.

| Catégorie | Phrase | Prédiction | P(négatif) | P(positif) |
|---|---|---|---:|---:|
| Positif explicite | This film won me over with its warm characters and beautifully paced ending. | positif | 0,0286 % | 99,9714 % |
| Négatif explicite | I found the story tedious, the acting wooden, and the ending deeply unsatisfying. | négatif | 99,9392 % | 0,0608 % |
| Opinion mixte | The performances are excellent, although the uneven story left me frustrated. | positif | 0,0708 % | 99,9292 % |
| Négation indirecte | I would not say this film is a waste of time. | négatif | 99,2592 % | 0,7408 % |
| Ironie possible | Wonderful, another predictable twist that I could see coming from the opening scene. | positif | 0,5069 % | 99,4931 % |

**Positif explicite :** Le jugement favorable est cohérent avec l'interprétation humaine préalable.

**Négatif explicite :** Le jugement défavorable est cohérent avec l'interprétation humaine préalable.

**Opinion mixte :** La prédiction positive très confiante contraste avec la lecture mixte, plutôt négative. Une pondération différente des propositions est une hypothèse, pas une cause démontrée.

**Négation indirecte :** La prédiction négative contraste avec la lecture positive possible. La portée de la négation indirecte est une piste interprétative ; les mécanismes internes ne sont pas observés.

**Ironie possible :** La prédiction positive contraste avec l'interprétation sarcastique négative attendue. Cette lecture de l'ironie est humaine et ne constitue pas un label officiel.

## 14. Limites

Une seed, validation observée pendant le fine-tuning, aucun nouveau test indépendant, learning rates différents,
dropout de l’encodeur gelé actif pendant l’apprentissage, analyses linguistiques illustratives et probabilités non garanties calibrées.
Les scores CV à trois folds/quatre époques ne sont pas directement comparables aux validations officielles à deux époques.
Les métadonnées et sorties Colab attestent les sauvegardes et rechargements ; les poids eux-mêmes n'ont pas été téléchargés pendant cet audit.

## 15. Conclusion générale

Sur SST-2, le fine-tuning complet de BERT atteint 92,55 % d'accuracy, contre 80,50 % pour TF-IDF. Le préentraînement MLM fournit des représentations contextuelles ; le token [CLS], via le pooler, alimente la tête de classification. Le fine-tuning supervisé ajuste ensuite l'encodeur et cette tête aux labels. La réplication atteint 92,32 %, contre 80,39 % pour l'encodeur gelé. Les analyses qualitatives révèlent des difficultés de négation, de nuance et d'ironie. Les LR différents, une seule seed et l'absence de test indépendant limitent les conclusions causales et leur généralisation.

## 16. Sources et reproductibilité

La version scientifique de référence a été publiée sur `origin/main` au commit [`41afcce235ede045148ce8df2a37a608cec12738`](https://github.com/gueri-jpg/nlp-bert-vs-tfidf-sst2/commit/41afcce235ede045148ce8df2a37a608cec12738), vérifié localement et sur GitHub le 29 novembre 2026.

Les trois notebooks décrivent l'expérience principale, la validation croisée et les études complémentaires.
Les 28 exports des expériences complémentaires proviennent du dossier Drive et ont été vérifiés par SHA-256.
Les références scientifiques sont celles du rapport ECC et de sa bibliographie `sources_ecc/bibtex.bib`.
`python scripts/report_phase4.py --check` vérifie les 28 sources légères et tous les calculs sans modèle.
`python scripts/report_cross_validation.py --check` vérifie le complément CV sans le relancer.
Le PDF officiel est `rapport_final_BERT_vs_TFIDF_SST2.pdf`, compilé avec la classe et les logos ECC fournis.
Les modèles volumineux restent sur Drive ; un ZIP léger ou des CSV ne permettent pas de nouvelles inférences.
