"""Audit/reproduction du reporting CV depuis les exports réels, sans modèle."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from audit_cross_validation import (
    ROOT, BASE, SOURCES, ANALYSIS, RUN_ID, require, read_json, file_hash,
    load_light_sources, audit_archive, close,
)

FIGURES = ROOT/"report/figures/cross_validation"
REPORT = ROOT/"report/cross_validation_analysis.md"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def store_audit(verification, prediction_audit, transitions):
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    prediction_audit.to_csv(ANALYSIS/"prediction_audit.csv", index=False, lineterminator="\n")
    transitions.to_csv(ANALYSIS/"epoch_transitions.csv", index=False, lineterminator="\n")
    verification = dict(verification)
    verification["derived_files_sha256"] = {name: file_hash(ANALYSIS/name)
        for name in ("prediction_audit.csv", "epoch_transitions.csv")}
    write_json(ANALYSIS/"verification.json", verification)


def load_audit(manifest, bert):
    verification = read_json(ANALYSIS/"verification.json")
    require(verification["status"] == "passed" and verification["full_prediction_audit"], "Audit complet absent")
    require(verification["archive_sha256"] == manifest["archive_sha256"], "Audit d'une autre archive")
    for name, digest in verification["derived_files_sha256"].items():
        require(file_hash(ANALYSIS/name) == digest, "Analyse dérivée modifiée : "+name)
    detail = pd.read_csv(ANALYSIS/"prediction_audit.csv")
    transitions = pd.read_csv(ANALYSIS/"epoch_transitions.csv")
    require(len(detail) == len(transitions) == 12, "Analyse dérivée incomplète")
    for row in detail.itertuples(index=False):
        saved = bert.loc[bert.fold.eq(row.fold) & bert.epoch.eq(row.epoch)].iloc[0]
        close(row.log_loss_from_logits, saved.log_loss, "audit/log-loss")
        close(row.trainer_validation_loss, saved.validation_loss, "audit/Trainer")
        close(row.error_fraction_conf_ge90, saved.n_errors_conf_ge90/saved.n_errors, "audit/erreurs confiantes")
    for row in transitions.itertuples(index=False):
        before = bert.loc[bert.fold.eq(row.fold) & bert.epoch.eq(row.epoch_before)].iloc[0]
        after = bert.loc[bert.fold.eq(row.fold) & bert.epoch.eq(row.epoch_after)].iloc[0]
        require(row.net_corrected == before.n_errors-after.n_errors == row.corrected-row.regressed, "Transitions incohérentes")
        require(row.both_wrong+row.regressed == after.n_errors
                and row.both_wrong+row.corrected == before.n_errors, "Erreurs appariées incohérentes")
    return verification, detail, transitions


def fr(value, digits=4):
    return f"{value:.{digits}f}".replace(".", ",")


def percent(value):
    return fr(100*value)+" %"


def mean_sd(values, scale=1):
    values = pd.Series(values, dtype=float)*scale
    return fr(values.mean())+" ± "+fr(values.std(ddof=1))


def table(headers, rows):
    def escape(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| "+" | ".join(map(escape, headers))+" |",
        "| "+" | ".join("---" for _ in headers)+" |",
        *("| "+" | ".join(map(escape, row))+" |" for row in rows)])


def draw_additional_figures(tfidf, bert):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12})
    final = bert.loc[bert.epoch.eq(4)].sort_values("fold")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    positions = np.arange(4); width = .34
    for axis, metric, title in zip(axes, ("accuracy", "f1"), ("Accuracy", "F1 positif")):
        left = list(tfidf[metric]*100)+[tfidf[metric].mean()*100]
        right = list(final[metric]*100)+[final[metric].mean()*100]
        bars1 = axis.bar(positions-width/2, left, width, color="#527ca3", label="TF-IDF + LR")
        bars2 = axis.bar(positions+width/2, right, width, color="#d67e39", label="BERT, époque 4")
        axis.errorbar(3-width/2, left[-1], yerr=tfidf[metric].std(ddof=1)*100, color="black", capsize=4)
        axis.errorbar(3+width/2, right[-1], yerr=final[metric].std(ddof=1)*100, color="black", capsize=4)
        axis.bar_label(bars1, fmt="%.2f", fontsize=9, padding=3)
        axis.bar_label(bars2, fmt="%.2f", fontsize=9, padding=3)
        axis.set(xticks=positions, xticklabels=["Fold 1", "Fold 2", "Fold 3", "Moyenne"],
                 ylim=(0, 105), ylabel="Score (%)", title=title)
        axis.grid(axis="y", alpha=.2); axis.set_axisbelow(True)
        axis.legend(loc="lower right")
    fig.suptitle("Même validation interne dans chaque fold — moyenne simple et écart-type (ddof=1)")
    fig.savefig(FIGURES/"fold_comparison.png", dpi=170)
    plt.close(fig)

    # Le graphique historique utilise une échelle 0–1 : cette vue agrandie
    # rend les petits écarts visibles sans modifier le fichier d'origine.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for axis, metric, label in zip(axes, ("accuracy", "f1"), ("Accuracy (%)", "F1 positif (%)")):
        for fold, color in zip((1, 2, 3), ("#527ca3", "#d67e39", "#55956c")):
            rows = bert.loc[bert.fold.eq(fold)].sort_values("epoch")
            axis.plot(rows.epoch, rows[metric]*100, marker=".", linewidth=1.2, alpha=.75,
                      color=color, label=f"Fold {fold}")
        summary = bert.groupby("epoch")[metric].agg(["mean", "std"])*100
        axis.errorbar(summary.index, summary["mean"], yerr=summary["std"], color="#252525",
                      marker="o", linewidth=2, capsize=4, label="Moyenne ± ET")
        axis.set(xlabel="Époque", ylabel=label, xticks=[1, 2, 3, 4])
        axis.grid(alpha=.2); axis.legend()
    fig.suptitle("BERT : quatre époques — axes verticaux resserrés ; écart-type entre folds (ddof=1)")
    fig.savefig(FIGURES/"epoch_scores.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    enhanced = bert.copy()
    enhanced["wrong_ge90_fraction"] = enhanced.n_errors_conf_ge90/enhanced.n_errors
    enhanced["wrong_gt99_fraction"] = enhanced.n_errors_conf_gt99/enhanced.n_errors
    specifications = [
        [("mean_confidence", "Tous les exemples", "#3279a8"),
         ("mean_error_confidence", "Erreurs seulement", "#ce7f36")],
        [("wrong_ge90_fraction", "Confiance ≥ 90 %", "#3279a8"),
         ("wrong_gt99_fraction", "Confiance > 99 %", "#ce7f36")],
    ]
    for axis, specs in zip(axes, specifications):
        for metric, label, color in specs:
            for fold in (1, 2, 3):
                rows = enhanced.loc[enhanced.fold.eq(fold)].sort_values("epoch")
                axis.plot(rows.epoch, rows[metric], color=color, alpha=.24, linewidth=1)
            summary = enhanced.groupby("epoch")[metric].agg(["mean", "std"])
            axis.errorbar(summary.index, summary["mean"], yerr=summary["std"], color=color,
                          marker="o", linewidth=2, capsize=4, label=label)
        axis.set(xlabel="Époque", xticks=[1, 2, 3, 4], ylim=(0, 1.03))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=.2); axis.legend()
    axes[0].set(title="Confiance moyenne dans la classe prédite", ylabel="Probabilité moyenne")
    axes[1].set(title="Part d'erreurs fortement confiantes", ylabel="Fraction parmi les erreurs de chaque fold")
    fig.suptitle("Traits fins : folds ; marqueurs : moyenne ± écart-type (ddof=1), sans intervalle de confiance")
    fig.savefig(FIGURES/"confidence_evolution.png", dpi=170)
    plt.close(fig)


def generate_report(manifest, protocol, tfidf, bert, verification, detail, transitions):
    rel = "../results/experiments/"+RUN_ID
    audits = pd.read_csv(SOURCES/"fold_audit.csv")
    conflicts = pd.read_csv(SOURCES/"conflicting_groups.csv")
    oof_tf = read_json(SOURCES/"tfidf_oof_metrics.json")
    oof_bert = read_json(SOURCES/"bert_oof_epoch_metrics.json")
    runtimes = [read_json(SOURCES/f"bert/fold_{f}/fold_complete.json") for f in (1, 2, 3)]
    grouped = {epoch: bert.loc[bert.epoch.eq(epoch)].sort_values("fold") for epoch in (1, 2, 3, 4)}
    first, second, final = grouped[1], grouped[2], grouped[4]
    error_rows = []
    for epoch, rows in grouped.items():
        pooled = oof_bert[epoch-1]
        error_rows.append([epoch, int(rows.n_errors.sum()), percent(pooled["mean_confidence"]),
            percent(pooled["mean_error_confidence"]),
            percent(rows.n_errors_conf_ge90.sum()/rows.n_errors.sum()),
            int(rows.n_errors_conf_ge90.sum()), int(rows.n_errors_conf_gt99.sum()),
            percent(np.average(detail.loc[detail.epoch.eq(epoch), "fraction_confidence_ge99"], weights=rows.n_validation))])
    transition24 = transitions.loc[transitions.epoch_before.eq(2) & transitions.epoch_after.eq(4)]
    b2, b4 = second.set_index("fold"), final.set_index("fold")
    total_metric_seconds = final.training_seconds_retained.sum()
    total_fold_seconds = sum(row["training_seconds_retained"] for row in runtimes)
    gap_trainer = abs(detail.trainer_minus_logits).max()
    gap_probability = abs(detail.probabilities_minus_logits).max()
    archive_bytes_text = f"{manifest['archive_bytes']:,}".replace(",", " ")
    train_identity_note = (
        "Les indices, textes et labels ont aussi été comparés au train officiel présent dans le cache local lors de cet audit."
        if verification["official_train_cached_identity_verified"] else
        "Le cache du train officiel n'est pas disponible pour une comparaison indépendante lors de cet audit ; "
        "les affectations et leurs empreintes ont été contrôlées à partir de l'archive authentifiée."
    )
    paragraphs = [
        "# Validation croisée groupée et évolution de BERT sur quatre époques",
        "> Étude complémentaire facultative. Résultats réels audités, sans nouvel entraînement. "
        "La référence obligatoire demeure le [rapport principal](summary.md), fondé sur 872 exemples de validation officielle "
        "et un BERT entraîné deux époques. Les scores ci-dessous proviennent des validations internes du train officiel et ne sont pas des scores de test indépendant.",
        "## 1. Objectif et sources",
        "Étudier la stabilité de TF-IDF + régression logistique et de BERT sur trois partitions, puis suivre "
        "classification, pertes et confiance entre les époques 1 et 4. L'objectif est descriptif : trois folds avec une seule seed "
        "ne mesurent pas toute la variabilité d'entraînement et ne constituent pas trois expériences indépendantes.",
        f"Source : archive locale `{manifest['archive_filename']}`, **78 fichiers**, **{archive_bytes_text} octets**, "
        f"SHA-256 `{manifest['archive_sha256']}`. Les contrôles CRC et les empreintes des fichiers passent. "
        "Les CSV/JSON expérimentaux n'ont pas été corrigés ou réécrits. "
        "Les [62 exports légers]("+rel+") sont intégrés à l'identique ; les affectations complètes et les prédictions "
        "individuelles restent dans les 16 CSV de l'archive locale. Le "
        "[manifeste](../results/experiments/archive_manifest.json) détaille cette répartition.",
        "## 2. Données et protocole",
        "Seuls les **67 349 exemples du train officiel SST-2** sont utilisés : 29 780 négatifs et 37 569 positifs "
        "(classe positive 1). Le split officiel de validation, de 872 exemples, n'entre ni dans les folds ni dans la sélection "
        "d'une configuration. "+train_identity_note,
        'Les textes sont normalisés avec `" ".join(sentence.lower().split())` : minuscules et espaces blancs harmonisés, '
        "sans suppression d'accents ou de ponctuation. Le SHA-256 UTF-8 complet de ce texte définit le groupe, indépendamment du label. "
        "Les **66 978 groupes** sont répartis par `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` "
        "avec scikit-learn 1.7.2 et l'ordre officiel des lignes. Les mêmes tableaux d'indices alimentent les deux modèles.",
        table(["Fold", "Train", "Validation interne", "Négatifs validation", "Positifs validation", "Groupes communs"],
              [[int(row.fold), int(row.n_train), int(row.n_validation_internal), int(row.validation_negative),
                int(row.validation_positive), int(row.group_overlap_count)] for row in audits.itertuples()]),
        "Chaque exemple apparaît exactement une fois en validation hors-fold, et une fois par époque pour BERT. "
        "Les validations ne se recouvrent pas en groupes ni en textes normalisés avec leur train. Le nombre de lignes et "
        "les proportions de classes ne sont pas supposés égaux. Les ensembles d'apprentissage, eux, se recouvrent entre folds.",
        "Les cinq groupes à labels contradictoires sont **"+", ".join(conflicts.normalized_sentence)+"**, soit dix lignes. "
        "Toutes les annotations sont conservées, sans vote majoritaire ni suppression. Le "
        "[CSV des contradictions]("+rel+"/conflicting_groups.csv) conserve les identifiants et effectifs. "
        "Le regroupement bloque les doublons selon cette normalisation, mais pas les paraphrases ou fragments différents d'une même critique/film.",
        "### Configuration et traçabilité",
        "**TF-IDF + LR** reprend exactement les hyperparamètres de la baseline principale : unigrammes/bigrammes, "
        "min_df=2, max_df=1, max_features=100 000, minuscules, aucun stopword, sublinear_tf=True, IDF lissée, norme L2 ; "
        "LR L2, C=1, lbfgs, max_iter=1000, tol=1e-4, class_weight=None, seed 42. Un Pipeline neuf est ajusté "
        "uniquement sur le train du fold. Les fichiers de provenance et le code vérifient les indices ; aucun vocabulaire global n'est appris avant les folds.",
        "**BERT** : `bert-base-uncased`, révision `"+protocol["protocol"]["pretrained_revision"]+"`, quatre époques, "
        "learning rate 2e-5, max_length=64, padding dynamique, batch 16/32, accumulation=1, AdamW, weight decay nul, "
        "clipping à 1, scheduler linéaire sans warm-up, seed/data_seed 42. Chaque fold démarre d'un nouveau chargement des poids préentraînés, "
        "jamais du modèle d'un fold précédent. Le code, les journaux et l'empreinte commune de la tête initiale étayent cette provenance ; "
        "l'absence de poids dans l'archive empêche une inspection indépendante de leurs états finaux.",
        "Les trois exécutions enregistrent **Tesla T4 et FP16**. Versions : PyTorch 2.14.1+cu130, Transformers 4.57.6, "
        "Accelerate 1.15.0, datasets 4.8.5, NumPy 2.4.6 et tokenizers 0.22.2. Aucun modèle n'a été réentraîné pour cet audit.",
        "## 3. Comparaison quantitative",
        "Accuracy, précision, rappel et F1 utilisent les vrais labels et les prédictions exportés, classe positive 1. "
        "Les moyennes sont **simples sur les trois folds**. Les écarts-types sont **échantillonnaux, ddof=1** ; "
        "les scores sont affichés en pourcentages et leur dispersion en points de pourcentage. Aucun arrondi n'entre dans les calculs.",
        "### TF-IDF : trois validations internes",
        table(["Fold", "Accuracy (%)", "Précision (%)", "Rappel (%)", "F1 (%)", "Erreurs"],
              [[int(row.fold), fr(row.accuracy*100), fr(row.precision*100), fr(row.recall*100), fr(row.f1*100), int(row.n_errors)]
               for row in tfidf.itertuples()]),
        "### BERT : douze évaluations réelles",
        table(["Fold", "Époque", "Accuracy (%)", "Précision (%)", "Rappel (%)", "F1 (%)", "Loss train en ligne", "Loss validation", "Erreurs"],
              [[int(row.fold), int(row.epoch), fr(row.accuracy*100), fr(row.precision*100), fr(row.recall*100), fr(row.f1*100),
                fr(row.training_loss_mean_online, 6), fr(row.validation_loss, 6), int(row.n_errors)] for row in bert.itertuples()]),
        "### Moyennes et variabilité entre folds",
        table(["Modèle / époque", "Accuracy (%) ± ET", "Précision (%) ± ET", "Rappel (%) ± ET", "F1 (%) ± ET"],
              [["TF-IDF", *(mean_sd(tfidf[key], 100) for key in ("accuracy", "precision", "recall", "f1"))]]+
              [[f"BERT époque {epoch}", *(mean_sd(rows[key], 100) for key in ("accuracy", "precision", "recall", "f1"))]
               for epoch, rows in grouped.items()]),
        "![Comparaison des deux approches sur les mêmes folds](figures/cross_validation/fold_comparison.png)",
        "Figure 1 — Scores par fold et moyenne simple ; barres d'erreur sur la moyenne : écart-type entre les trois folds, pas intervalle de confiance.",
        "### Scores globaux hors-fold (OOF)",
        "Réunir toutes les prédictions donne une métrique sur 67 349 exemples, chaque exemple une seule fois par époque. "
        "Ce calcul diffère de la moyenne simple des scores par fold, notamment pour le F1 et l'ECE, qui ne sont pas linéaires. "
        "Les légères différences d'effectifs jouent aussi sur l'accuracy pondérée.",
        table(["Modèle / époque", "Accuracy OOF (%)", "F1 OOF (%)", "Log-loss OOF", "Brier OOF", "ECE OOF"],
              [["TF-IDF", fr(oof_tf["accuracy"]*100), fr(oof_tf["f1"]*100), fr(oof_tf["log_loss"], 6),
                fr(oof_tf["brier"], 6), fr(oof_tf["ece_10_bins"], 6)]]+
              [[f"BERT époque {row['epoch']}", fr(row["accuracy"]*100), fr(row["f1"]*100), fr(row["log_loss"], 6),
                fr(row["brier"], 6), fr(row["ece_10_bins"], 6)] for row in oof_bert]),
        "BERT dépasse TF-IDF sur chacun des trois folds aux quatre époques dans cette expérience. "
        "La comparaison ne constitue pas une ablation des représentations ni une preuve causale d'un mécanisme interne.",
        "## 4. Évolution des quatre époques et définition des losses",
        "![Pertes et scores moyens sur les quatre époques]("+rel+"/bert_learning_curves.png)",
        "Figure 2 — Figure historique conservée octet pour octet : moyenne ± écart-type (ddof=1). "
        "La loss train est une moyenne en ligne pondérée par le nombre d'exemples des batches, avec dropout et paramètres évolutifs. "
        "Elle n'est ni une réévaluation du train au modèle final ni la dernière fenêtre des logs. La validation est évaluée au modèle fixé en fin d'époque.",
        "![Scores par fold et moyenne avec axes agrandis](figures/cross_validation/epoch_scores.png)",
        "Figure 3 — Vue agrandie des scores pour rendre lisibles les petits gains. Les axes verticaux sont resserrés et explicitement "
        "exprimés en pourcentage ; les lignes colorées sont les folds, la ligne noire leur moyenne ± écart-type (ddof=1). "
        "L'agrandissement ne représente pas une différence statistiquement significative.",
        table(["Époque", "Train en ligne ± ET", "Validation Trainer ± ET", "Log-loss logits ± ET", "Log-loss probabilités ± ET"],
              [[epoch, *(mean_sd(rows[key]) for key in ("training_loss_mean_online", "validation_loss", "log_loss")),
                mean_sd(detail.loc[detail.epoch.eq(epoch), "log_loss_from_probabilities"])] for epoch, rows in grouped.items()]),
        "La dernière fenêtre de training loss est conservée séparément dans `training_loss_last_log` et correspond au dernier log "
        "de chaque historique. Le compteur de suivi couvre exactement le train de chaque fold. Les historiques journalisent "
        "tous les 100 pas, pas chaque batch : **la moyenne en ligne ne peut pas être recalculée intégralement depuis ces seuls logs**. "
        "Sa définition est contrôlée dans `CVTrackedTrainer` et `CVEpochRecorder`, et sa valeur est conservée telle qu'exportée.",
        f"Entre les époques 1 et 2, le gain moyen d'accuracy est de **{fr((second.accuracy.mean()-first.accuracy.mean())*100)} pp**. "
        f"Entre les époques 2 et 4, il n'est plus que de **{fr((final.accuracy.mean()-second.accuracy.mean())*100)} pp**, "
        f"et celui du F1 de **{fr((final.f1.mean()-second.f1.mean())*100)} pp**. L'accuracy augmente de l'époque 2 à 4 "
        f"dans {int((b4.accuracy > b2.accuracy).sum())}/3 folds ; le fold 2 régresse légèrement. Les trajectoires ne sont pas strictement monotones.",
        table(["Fold", "Époques", "Erreurs corrigées", "Nouvelles erreurs", "Gain net de bonnes décisions"],
              [[int(row.fold), "2 → 4", int(row.corrected), int(row.regressed), int(row.net_corrected)] for row in transition24.itertuples()]),
        f"Le gain net réuni entre les époques 2 et 4 est de **{int(transition24.net_corrected.sum())} décisions sur 67 349**. "
        "Ces différences sont descriptives. Aucun test confirmatoire préspécifié n'a été conduit ; cette étude ne démontre pas une amélioration statistiquement significative "
        "après l'époque 2. Trois folds dépendants et une seule seed ne suffisent pas à établir une supériorité robuste. "
        "L'époque 2 ne doit pas être présentée comme universellement optimale.",
        "## 5. Confiance et qualité probabiliste",
        "La log-loss pénalise fortement une faible probabilité de la vraie classe ; Brier mesure l'erreur quadratique de la probabilité positive. "
        "L'ECE utilise dix intervalles de confiance de largeur 0,1, avec `min(int(confiance*10), 9)`, et agrège les écarts absolus "
        "entre fréquence de correction et confiance. Des valeurs plus faibles sont préférables, mais Brier et log-loss ne mesurent "
        "pas seulement la calibration ; l'ECE dépend des intervalles et de l'échantillon.",
        "![Log-loss, Brier et ECE au cours des époques]("+rel+"/bert_probability_metrics.png)",
        "Figure 4 — Figure historique conservée ; moyenne ± écart-type entre folds.",
        table(["Époque", "Brier ± ET", "ECE ± ET", "Confiance moyenne (%) ± ET", "Confiance sur erreurs (%) ± ET"],
              [[epoch, mean_sd(rows.brier), mean_sd(rows.ece_10_bins), mean_sd(rows.mean_confidence, 100),
                mean_sd(rows.mean_error_confidence, 100)] for epoch, rows in grouped.items()]),
        "![Évolution de la confiance et des erreurs confiantes](figures/cross_validation/confidence_evolution.png)",
        "Figure 5 — Traits fins : folds individuels. Marqueurs et barres : moyenne simple ± écart-type (ddof=1). "
        "La fraction de droite a pour dénominateur les erreurs du fold, pas tous les exemples.",
        "Le tableau suivant réunit les prédictions OOF. Les confiances sont donc pondérées par les nombres d'exemples ou d'erreurs ; "
        "les proportions d'erreurs fortement confiantes sont des rapports de sommes, distincts de la moyenne simple des trois proportions.",
        table(["Époque", "Erreurs OOF", "Confiance globale", "Confiance sur erreurs", "Erreurs ≥90 % / erreurs", "Nombre ≥90 %", "Nombre >99 %", "Tous exemples : confiance ≥99 %"], error_rows),
        f"Les trois folds voient leur validation loss augmenter de l'époque 1 à 4, pendant que la loss train diminue. "
        f"La moyenne de validation loss passe de {fr(first.validation_loss.mean(), 6)} à {fr(final.validation_loss.mean(), 6)}, "
        f"et l'ECE de {fr(first.ece_10_bins.mean(), 6)} à {fr(final.ece_10_bins.mean(), 6)}. "
        "Brier s'améliore légèrement de l'époque 1 à 2 en moyenne, puis se dégrade ; il ne faut pas le décrire comme strictement croissant dès le début.",
        "### Contrôles numériques des pertes",
        "La log-loss a été recalculée depuis les probabilités exportées et, de façon stable, depuis les logits. "
        "La comparaison utilise aussi la loss de validation enregistrée par Trainer, conservée sans modification. "
        f"Sur les douze évaluations, le plus grand écart absolu probabilités/logits vaut **{gap_probability:.3e}** ; "
        f"le plus grand écart absolu Trainer/logits vaut **{gap_trainer:.3e}**. "
        "Ces petits écarts sont compatibles avec des différences de précision et d'agrégation ; leur cause exacte n'est pas isolée. "
        "Les métriques discrètes correspondent exactement aux prédictions. Les détails sont dans "
        "[prediction_audit.csv](../results/experiments/analysis/prediction_audit.csv).",
        "## 6. Interprétation prudente du risque de surapprentissage",
        "**Faits mesurés :** l'amélioration de classification se concentre dans les premières époques, puis devient faible et hétérogène ; "
        "les probabilités se concentrent davantage vers 0/1 et les erreurs deviennent plus confiantes. La log-loss augmente dans chaque fold "
        "et plusieurs indicateurs probabilistes se dégradent après l'époque 2.",
        "**Hypothèse explicative :** une décision légèrement plus souvent correcte peut coexister avec quelques décisions incorrectes "
        "beaucoup plus confiantes. L'accuracy dépend seulement de l'argmax, alors que la log-loss dépend de la probabilité attribuée au vrai label. "
        "Ces observations suggèrent un risque de surajustement probabiliste. Elles ne démontrent ni une cause interne de BERT, "
        "ni un surapprentissage définitif à partir de la seule hausse de loss, ni une détérioration sous le niveau TF-IDF.",
        "**Scheduler :** le run principal était planifié sur deux époques, tandis que cette expérience est planifiée sur quatre. "
        "La trajectoire du learning rate diffère dès les deux premières époques, même avec la même valeur initiale 2e-5. "
        "La CV change également le train et la validation utilisés ; ses deux premières époques ne répètent donc pas exactement l'expérience principale.",
        "### Coût de calcul enregistré",
        table(["Fold", "Étapes", "Temps de fin de fold (s)", "Pic GPU alloué (Gio)"],
              [[row["fold"], row["global_step"], fr(row["training_seconds_retained"], 2), fr(row["peak_gpu_allocated_gib"], 3)] for row in runtimes]),
        f"Les bilans de fin de fold cumulent **{fr(total_fold_seconds, 2)} s**, contre **{fr(total_metric_seconds, 2)} s** "
        "pour les captures des métriques d'époque 4 : les instants de mesure diffèrent, notamment autour de la fin des sauvegardes. "
        "Les valeurs sources restent intactes. Téléchargements, interruptions et calcul perdu après le dernier checkpoint ne sont pas inclus. "
        "Le plan représente **538 792 présentations d'exemples à BERT** et **269 396 prédictions de validation interne**. "
        "Les présentations sont quatre fois celles du run principal à deux époques, sans impliquer une durée exactement multipliée par quatre. "
        "Le temps TF-IDF cumulé de "+fr(tfidf.training_seconds.sum(), 2)+" s couvre seulement l'apprentissage CPU ; aucun benchmark matériel équitable n'en est déduit.",
        "## 7. Limites et reproductibilité",
        "- Trois folds, une seule seed et ensembles d'apprentissage recouvrants : écarts-types descriptifs, sans intervalle de confiance ni estimation complète de variabilité.\n"
        "- Aucun test indépendant nouveau pour confirmer un choix d'époque ; aucune sélection sur la validation officielle.\n"
        "- Groupement limité aux textes exactement identiques après normalisation ; paraphrases, fragments et dépendances par film/critique restent possibles.\n"
        "- Cinq groupes contradictoires conservés, et contexte parfois tronqué à 64 tokens ; pas de correction opportuniste des labels.\n"
        "- Trajectoires d'optimisation et ensembles d'évaluation différents du run principal ; aucune comparaison directe des pourcentages CV aux scores officiels.\n"
        "- Moyenne train en ligne non reconstructible depuis les seules fenêtres de logs ; définitions de pertes distinctes.\n"
        "- L'archive contient des résultats, pas les poids et états d'optimiseur nécessaires à une reprise ou à une nouvelle inférence.",
        "Le [notebook complémentaire](../notebooks/experiments_cross_validation.ipynb) conserve les sorties réelles et "
        "`RUN_EXPERIMENT=False` protège sa version remise. L'ancien sélecteur historique `CV_SELECTED_FOLDS=[2, 3]` "
        "explique les sorties de la dernière session ; le fold 1 était déjà sauvegardé. Aucun `FOLDS_TO_RUN` concurrent n'est introduit. "
        "Le [README des résultats](../results/experiments/README.md) documente fichiers, régénération CPU, audit avec archive et limites de reprise.",
        "## 8. Conclusion",
        "Sur ces trois validations internes groupées de SST-2, BERT dépasse TF-IDF + régression logistique avec une dispersion faible entre folds. "
        "Les gains de classification après l'époque 2 sont très faibles, alors que la confiance augmente et que plusieurs mesures probabilistes se dégradent. "
        "Cette divergence justifie de surveiller le surajustement probabiliste sans conclure à une cause interne démontrée ni à une époque universellement optimale. "
        "Les résultats complètent l'expérience principale à deux époques ; ils ne remplacent ni sa validation officielle ni un test indépendant.",
        "## 9. Vérifications effectuées",
        f"L'audit complet contrôle **{verification['n_verified_bundles']} ensembles d'exports**, 67 349 prédictions TF-IDF et "
        "269 396 prédictions BERT : CRC, empreintes, affectations, groupes, labels, probabilités, logits, argmax, métriques, "
        "historiques, agrégats et OOF. Le [certificat de vérification](../results/experiments/analysis/verification.json) "
        "précise la portée du contrôle ; le [CSV des transitions](../results/experiments/analysis/epoch_transitions.csv) "
        "documente les corrections et régressions appariées, sans test de significativité ajouté a posteriori. "
        "Aucun entraînement n'a été exécuté pour ce reporting. Les résultats et les 71 cellules du notebook principal sont inchangés.",
    ]
    REPORT.write_text("\n\n".join(paragraphs)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Vérifier uniquement, sans écrire de rapport ou d'analyse")
    parser.add_argument("--audit-archive", type=Path, help="Audit complet des affectations et prédictions du ZIP local")
    args = parser.parse_args()
    manifest, protocol, tfidf, bert = load_light_sources()
    if args.audit_archive:
        verification, detail, transitions = audit_archive(args.audit_archive, manifest, protocol, tfidf, bert)
        if not args.check:
            store_audit(verification, detail, transitions)
        if (ANALYSIS/"verification.json").exists():
            _, existing_detail, existing_transitions = load_audit(manifest, bert)
            pd.testing.assert_frame_equal(detail, existing_detail, check_dtype=False, atol=1e-12, rtol=0)
            pd.testing.assert_frame_equal(transitions, existing_transitions, check_dtype=False)
    else:
        verification, detail, transitions = load_audit(manifest, bert)
    if not args.check:
        draw_additional_figures(tfidf, bert)
        generate_report(manifest, protocol, tfidf, bert, verification, detail, transitions)
    print(json.dumps({"status": "passed", "mode": "check_only" if args.check else "reporting",
        "archive_predictions_recomputed_this_call": bool(args.audit_archive), "tfidf_folds": len(tfidf),
        "bert_fold_epochs": len(bert), "std_ddof": 1, "training_launched": False,
        "official_train_cached_identity_verified": verification["official_train_cached_identity_verified"],
        "report": str(REPORT.relative_to(ROOT)) if not args.check else None}, ensure_ascii=False))


if __name__ == "__main__":
    main()
