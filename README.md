# NLP — BERT vs TF-IDF sur SST-2

## Livrables pour le professeur

| Livrable | Fichier | Consultation |
|---|---|---|
| Code BERT et expériences exécutées | [Notebook principal](notebooks/bert_vs_tfidf_sst2.ipynb) | 71 cellules ; sorties historiques conservées |
| Reporting des performances et comparaison TF-IDF/BERT | [Rapport PDF final](report/rapport_final_BERT_vs_TFIDF_SST2.pdf) | Version mise en forme fournie par l'auteur : 14 pages, tableaux, figures et limites |
| Référence scientifique détaillée | [Rapport Markdown principal](report/summary.md) | Résultats officiels sur 872 exemples |
| Étude facultative indépendante | [Notebook de validation croisée](notebooks/experiments_cross_validation.ipynb) | Trois folds groupés, quatre époques BERT par fold |
| Analyse du complément | [Rapport de validation croisée](report/cross_validation_analysis.md) | Stabilité, losses, confiance et calibration |

Projet universitaire du **module 7 : Transformers et BERT**, consacré à la
classification binaire du sentiment sur SST-2. Les trois livrables demandés par
le professeur sont couverts par le notebook principal et le PDF : code BERT,
reporting des performances et comparaison avec TF-IDF + régression logistique.
Le dépôt apporte les exports et les sources de reproductibilité.

**Échéance annoncée : 29 novembre 2026 à 23h55.** Le dossier `submission/` et
l'archive locale `submission_BERT_vs_TFIDF_SST2.zip` préparent l'envoi par e-mail.
Les livrables scientifiques finalisés sont disponibles dans ce dépôt.
Aucun envoi d'e-mail n'est automatisé.

## Résultats principaux — validation officielle

| Mesure | TF-IDF + LR | BERT | Écart BERT − TF-IDF |
|---|---:|---:|---:|
| Accuracy | 80,50 % | 92,55 % | +12,04 pp |
| Précision positive | 78,31 % | 92,02 % | +13,71 pp |
| Rappel positif | 85,36 % | 93,47 % | +8,11 pp |
| F1 positif | 81,68 % | 92,74 % | +11,06 pp |
| Erreurs | 170 | 65 | −105 |

Écarts calculés avant arrondi, classe positive **1**. Sur les mêmes 872 exemples :
**671 succès communs**, **34 erreurs communes**, **136 succès exclusifs de BERT**
et **31 de TF-IDF**. McNemar exact bilatéral : **p ≈ 6,883 × 10⁻¹⁷**, sur 167
paires discordantes. Ce résultat concerne les erreurs appariées ; il ne démontre
pas un mécanisme causal et ne mesure pas la variabilité entre seeds.

Les cinq figures principales sont dans [report/figures/](report/figures/).
Les dix erreurs réelles analysées sont **205, 411, 580, 724, 770, 93, 112, 172,
183 et 728**. Les interprétations linguistiques sont des hypothèses, et la
conclusion principale relie les résultats au MLM, à `[CLS]` et au fine-tuning.

## Données et protocole réellement exécuté

[SST-2 dans GLUE](https://huggingface.co/datasets/nyu-mll/glue) : **67 349 exemples
de train**, dont des fragments annotés, et **872 de validation officielle** ;
`0 = négatif`, `1 = positif`. Les labels du test officiel ne sont pas exploités.

- **TF-IDF + LR :** apprentissage sur le train uniquement ; unigrammes/bigrammes,
  `min_df=2`, `max_features=100000`, TF logarithmique, IDF lissée, norme L2 ;
  régression logistique L2, `C=1`, `lbfgs`, `max_iter=1000`, seed 42.
- **BERT principal :** `bert-base-uncased` préentraîné d'origine, tête binaire neuve,
  encodeur et tête fine-tunés **2 époques**, LR **`2e-5`**, seed 42,
  `max_length=64`, padding dynamique, batch 16/32, AdamW, scheduler linéaire sans
  warm-up, **Tesla T4 et FP16**, **8 420 étapes**. Modèle de fin d'époque 2,
  sans sélection de la meilleure époque selon la validation.

Les métriques du smoke test de huit exemples sont exclues de cette comparaison.
La validation officielle n'est pas un test final indépendant. Les dernières
fenêtres de training loss ne sont pas des moyennes d'époque. La hausse de
validation loss, malgré l'amélioration d'accuracy/F1, est discutée prudemment.

La référence TF-IDF reste celle du commit
[`ecb4c82`](https://github.com/gueri-jpg/nlp-bert-vs-tfidf-sst2/commit/ecb4c82e3a36fd1c3d3d05b2efaad01e996feb5a).
Les résultats principaux et le reporting étaient publiés au commit
[`76f188b`](https://github.com/gueri-jpg/nlp-bert-vs-tfidf-sst2/commit/76f188b248ddc23f3eef3dec8f57d7a23ffb26cc).

## Consulter les sorties ou reproduire les calculs

### 1. Lecture sans exécution

Ouvrir le PDF ou les notebooks dans Jupyter/Colab et lire les sorties enregistrées.
Aucun GPU n'est nécessaire pour cette consultation. Le PDF se lit sans les fichiers
sources ; les liens internes et les recalculs des notebooks exigent l'arborescence
du dépôt. Le [notebook principal dans Colab](https://colab.research.google.com/github/gueri-jpg/nlp-bert-vs-tfidf-sst2/blob/main/notebooks/bert_vs_tfidf_sst2.ipynb)
ouvre la version publiée sur `main`.

**Ne pas utiliser « Tout exécuter ».** Les verrous `RUN_FULL_TRAINING=False`,
`RUN_PERSONAL_INFERENCE=False` et `RUN_EXPERIMENT=False` protègent les versions
remises, mais les anciennes sections contiennent aussi ajustements TF-IDF,
smoke test, téléchargements et exports. Les sorties historiques affichant `True`
documentent les sessions réellement autorisées et sont conservées.

### 2. Reporting léger, sans entraînement

Dans un environnement Python 3.11 à 3.13 avec les dépendances du projet :

```powershell
python -m pip install -r requirements.txt jupyterlab
```

Pour le reporting principal, ouvrir le notebook à la section 5 et exécuter
**uniquement les cellules 58, 60, 62, 64, 66 et 69**, dans cet ordre (Markdown
inclus dans la numérotation). Elles fonctionnent sur CPU, sans charger BERT.
Elles lisent les exports TF-IDF et les six fichiers `results/phase3/`, vérifient
leur cohérence et régénèrent le rapport principal et ses figures. L'archive BERT
locale peut aussi être lue si les copies décompressées sont absentes.

Pour le complément :

```powershell
python scripts/report_cross_validation.py --check
python scripts/report_cross_validation.py
```

Le premier contrôle ne modifie rien ; le second régénère uniquement le reporting
complémentaire. Les [instructions détaillées](results/experiments/README.md)
distinguent les sources légères du ZIP local nécessaire à l'audit des prédictions.

### 3. Reproduction volontaire des entraînements

Elle est distincte de la lecture et n'est pas nécessaire au rendu. BERT exige
un GPU compatible, des versions cohérentes et un nouveau dossier de travail
pour préserver les résultats validés. Les protocoles et checkpoints sont décrits
dans les notebooks. Toute activation des verrous est une décision explicite ;
aucun nouvel entraînement n'a été lancé pendant la finalisation.

## Étude complémentaire de validation croisée

Trois partitions communes sont construites avec `StratifiedGroupKFold`, seed 42,
sur le train officiel uniquement. Les SHA-256 des textes normalisés gardent les
doublons dans le même fold ; aucun groupe ne chevauche train et validation.
Les cinq groupes à labels contradictoires, dix lignes, sont conservés.

Les trois modèles BERT suivent quatre époques indépendamment, soit douze
évaluations. Accuracy moyenne : **90,0249 % pour TF-IDF** et **94,8329 % pour BERT
à l'époque 4** ; F1 moyen : **91,2196 % et 95,3782 %**. Les moyennes simples,
écarts-types `ddof=1` et scores OOF sont distingués dans le rapport.

Ces scores internes ne sont pas directement comparables aux scores principaux
sur 872 exemples. Le scheduler de quatre époques suit une autre trajectoire que
celui du run principal. Les gains après l'époque 2 sont faibles et hétérogènes,
tandis que plusieurs indicateurs probabilistes se dégradent. Les logs espacés
ne permettent pas de reconstituer toutes les moyennes de loss en ligne.

## Poids absents et test personnel non exécuté

Aucun checkpoint BERT fine-tuné ni pipeline TF-IDF sérialisé n'est fourni.
Les CSV de prédictions, métriques JSON et journaux ne sont pas des poids de modèle.
Le test des cinq phrases personnelles en cellules 70 et 71 est **préparé mais
non exécuté**, faute de checkpoint compatible accessible. Il ne doit pas être
présenté comme une inférence BERT accomplie. La cellule facultative refuse un
checkpoint sans provenance compatible ; aucun BERT brut ne remplace le modèle entraîné.

## Sources du PDF et dossier de soumission

La [version Markdown scientifique](report/rapport_final_BERT_vs_TFIDF_SST2.md)
conserve le contenu du rapport. Le PDF publié est la version mise en forme
en LaTeX fournie par l'auteur depuis `submission/rapport_ECC_BERT_TFIDF_apercu.pdf`,
copiée à l'identique dans `report/rapport_final_BERT_vs_TFIDF_SST2.pdf`.
Sa source `.tex` n'est pas incluse. Le script ci-dessous produit une autre
mise en page depuis le Markdown et protège le PDF final contre l'écrasement.

```powershell
python -m pip install reportlab==4.5.1 markdown-it-py==4.3.0
python scripts/build_final_report.py
python scripts/prepare_submission.py
```

La génération Markdown écrit dans `.cache/report_build/`. La dernière commande
copie les deux notebooks et le PDF final dans `submission/`, avec le nom
`rapport_ECC_BERT_TFIDF_apercu.pdf`, puis crée `submission_BERT_vs_TFIDF_SST2.zip`.
Les trois copies sont identiques aux versions du projet ; aucune notice
`README_SOUMISSION.md` n'est ajoutée. Le dossier est destiné à lire les sorties
et le PDF ; il n'inclut pas les exports nécessaires à tous les recalculs.

L'option d'envoi recommandée est **notebook principal + PDF + lien GitHub**, avec
le notebook complémentaire en pièce jointe facultative. Le ZIP est une alternative.
La limite réelle de pièces jointes du service du professeur n'est pas connue.

## Fichiers conservés et exclusions

- `results/tfidf_*` : référence principale TF-IDF.
- `results/phase2/` : contrôles et prédictions du smoke test, non utilisés comme scores finaux.
- `results/phase3/` : six exports réels de BERT à deux époques.
- `results/experiments/` : exports légers authentifiés et analyses du complément.
- `report/summary.md` et `report/audit_phase3_bert_tfidf.md` : références scientifiques conservées.
- `report/figures/` : cinq figures principales ; sous-dossier `cross_validation/` pour le complément.

Poids, checkpoints, caches et ZIP sont exclus de Git. Le ZIP expérimental de
14 Mo reste une référence locale intacte. `submission/` est également ignoré :
il duplique les livrables conservés à leurs emplacements canoniques. Aucun ajout
forcé du ZIP et aucune publication automatique ne sont effectués.
