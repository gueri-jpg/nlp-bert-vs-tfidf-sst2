"""Lecture et contrôles CPU des exports existants ; aucun apprentissage."""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/experiments"
RUN_ID = "sst2-groupcv3-bert4epochs-seed42-v2"
SOURCES = BASE / RUN_ID
ANALYSIS = BASE / "analysis"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def index_hash(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def close(actual, expected, context):
    require(np.allclose(actual, expected, atol=1e-12, rtol=0), f"Valeur incohérente : {context}")


def prediction_metrics(table):
    y = table.true_label.to_numpy(dtype=int)
    predicted = table.predicted_label.to_numpy(dtype=int)
    p = table.probability_positive.to_numpy(dtype=float)
    require(len(y) > 0 and set(y) <= {0, 1} and set(predicted) <= {0, 1}, "Labels non binaires")
    require(np.isfinite(p).all() and np.all((p >= 0) & (p <= 1)), "Probabilités invalides")
    correct = y == predicted
    confidence = np.where(predicted == 1, p, 1-p)
    require(np.array_equal(correct, table.correct), "Colonne correct incohérente")
    bins = np.minimum((confidence*10).astype(int), 9)
    ece = sum((bins == i).mean()*abs(correct[bins == i].mean()-confidence[bins == i].mean())
              for i in range(10) if (bins == i).any())
    probability_loss = -np.log(np.clip(np.where(y == 1, p, 1-p), np.finfo(float).eps, 1))
    losses = probability_loss
    if "logit_negative" in table:
        logits = table[["logit_negative", "logit_positive"]].to_numpy(dtype=float)
        require(np.isfinite(logits).all(), "Logits non finis")
        shifted = logits-logits.max(axis=1, keepdims=True)
        weights = np.exp(shifted)
        close(p, weights[:, 1]/weights.sum(axis=1), "softmax")
        require(np.array_equal(predicted, logits.argmax(axis=1)), "Argmax incorrect")
        losses = logits.max(axis=1)+np.log(weights.sum(axis=1))-logits[np.arange(len(y)), y]
        close(table.negative_log_likelihood, losses, "perte individuelle depuis logits")
        close(table.confidence, confidence, "confiance individuelle")
    metrics = {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "n_errors": int((~correct).sum()), "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
        "log_loss": float(losses.mean()), "brier": float(np.mean((p-y)**2)), "ece_10_bins": float(ece),
        "mean_confidence": float(confidence.mean()),
        "mean_error_confidence": float(confidence[~correct].mean()) if (~correct).any() else None,
        "n_errors_conf_ge90": int(((~correct) & (confidence >= .90)).sum()),
        "n_errors_conf_gt99": int(((~correct) & (confidence > .99)).sum()),
    }
    details = {"log_loss_from_probabilities": float(probability_loss.mean()),
               "log_loss_from_logits": float(losses.mean()),
               "fraction_confidence_ge99": float((confidence >= .99).mean()),
               "error_fraction_conf_ge90": float(((~correct) & (confidence >= .90)).sum()/(~correct).sum())}
    return metrics, details


def load_light_sources():
    manifest = read_json(BASE/"archive_manifest.json")
    require(manifest["n_files"] == 78 and manifest["n_integrated"] == 62, "Inventaire source inattendu")
    for entry in manifest["entries"]:
        if entry["integrated"]:
            require(file_hash(BASE/entry["path"]) == entry["sha256"], f"Source modifiée : {entry['path']}")
    protocol = read_json(SOURCES/"protocol.json")
    require(object_hash(protocol["protocol"]) == protocol["protocol_sha256"], "Signature de protocole incorrecte")
    require(protocol["protocol"]["source_split"] == "train", "Split source incorrect")
    baseline = read_json(ROOT/"results/tfidf_metrics.json")["hyperparameters"]
    require(protocol["protocol"]["tfidf"] == baseline["tfidf"], "Paramètres TF-IDF différents de la référence")
    require(protocol["protocol"]["logistic_regression"] == baseline["logistic_regression"], "Paramètres LR différents")
    tfidf = pd.DataFrame([read_json(SOURCES/f"tfidf/fold_{fold}/metrics.json") for fold in (1, 2, 3)])
    bert = pd.DataFrame([read_json(SOURCES/f"bert/fold_{fold}/epoch_{epoch}/metrics.json")
                         for fold in (1, 2, 3) for epoch in (1, 2, 3, 4)])
    require(len(tfidf) == 3 and len(bert) == 12, "Évaluations manquantes")
    for table, group, filename in [(tfidf, "model", "tfidf_summary.csv"), (bert, "epoch", "bert_epoch_summary.csv")]:
        summary = pd.read_csv(SOURCES/filename)
        for row in summary.itertuples(index=False):
            values = table.loc[table[group].eq(getattr(row, group)), row.metric]
            require(len(values) == row.n_folds == 3, "Une synthèse doit couvrir trois folds")
            close(row.mean, values.mean(), f"{filename}/{row.metric}/moyenne")
            close(row.std_ddof1, values.std(ddof=1), f"{filename}/{row.metric}/écart-type")
    for table, filename in [(tfidf, "tfidf_fold_metrics.csv"), (bert, "bert_fold_epoch_metrics.csv")]:
        exported = pd.read_csv(SOURCES/filename)
        require(len(exported) == len(table), f"Table incomplète : {filename}")
        for col in exported:
            if pd.api.types.is_numeric_dtype(exported[col]):
                close(exported[col], table[col], f"{filename}/{col}")
    # Vérifications du suivi, sans confondre moyenne en ligne et fenêtre de logs.
    for row in bert.to_dict("records"):
        comp = row["compatibility"]
        require(object_hash(comp) == row["compatibility_sha256"], "Signature BERT invalide")
        require(comp["protocol_sha256"] == protocol["protocol_sha256"], "Protocole BERT différent")
        require(row["training_examples_observed"] == row["n_train"], "Train du fold incomplet dans le suivi")
        require(comp["plan"] == protocol["protocol"]["bert"], "Plan BERT différent")
        require(row["global_step"] == row["epoch"]*comp["steps_per_epoch"], "Budget d'étapes incohérent")
        history = pd.read_csv(SOURCES/f"bert/fold_{row['fold']}/epoch_{row['epoch']}/training_history.csv")
        train_logs = history.loc[history.metric.eq("loss") & history.epoch.le(row["epoch"])]
        close(row["training_loss_last_log"], train_logs.iloc[-1].value, "dernière fenêtre train")
        for key in ("accuracy", "f1", "log_loss", "brier", "ece_10_bins"):
            value = history.loc[history.metric.eq("eval_"+key) & history.epoch.eq(row["epoch"]), "value"]
            require(len(value) == 1, f"Validation historique absente : {key}")
            close(row[key], value.iloc[0], f"historique/{key}")
    return manifest, protocol, tfidf, bert


def audit_archive(path, manifest, protocol, tfidf, bert):
    """Recalcule depuis les CSV ; retourne des analyses, sans écrire de fichier."""
    require(file_hash(path) == manifest["archive_sha256"], "Archive différente de la source authentifiée")
    diagnostics, transitions = [], []
    archive_table = {e["path"]: e for e in manifest["entries"]}
    with ZipFile(path) as archive:
        require(archive.testzip() is None, "CRC ZIP invalide")
        require(set(archive.namelist()) == set(archive_table), "Contenu ZIP inattendu")
        for name, item in archive_table.items():
            require(hashlib.sha256(archive.read(name)).hexdigest() == item["sha256"], f"Empreinte ZIP : {name}")
        def raw(name):
            return archive.read(RUN_ID+"/"+name)
        def csv(name):
            return pd.read_csv(io.BytesIO(raw(name)), keep_default_na=False)
        assignments = csv("fold_assignments.csv")
        require(len(assignments) == 67349 and assignments.idx.is_unique
                and sorted(assignments.idx) == list(range(67349)), "Couverture du train incorrecte")
        require(hashlib.sha256(raw("fold_assignments.csv")).hexdigest() == protocol["protocol"]["assignments_sha256"], "Affectations modifiées")
        normalized = assignments.sentence.map(lambda text: " ".join(text.lower().split()))
        groups = normalized.map(lambda text: hashlib.sha256(text.encode()).hexdigest())
        require(normalized.equals(assignments.normalized_sentence) and groups.equals(assignments.group_id), "Groupes non déterministes")
        require(groups.nunique() == normalized.nunique() == 66978, "Groupes ou collision SHA-256 incorrects")
        require(assignments.groupby("group_id").fold.nunique().eq(1).all(), "Groupe partagé entre folds")
        train_identity_verified = False
        cached_train = list((ROOT/".cache/huggingface/datasets/nyu-mll___glue/sst2").rglob("glue-train.arrow"))
        if cached_train:
            import pyarrow as pa
            with pa.memory_map(str(cached_train[0]), "r") as handle:
                original = pa.ipc.open_stream(handle).read_all().to_pandas()[["idx", "sentence", "label"]]
            pd.testing.assert_frame_equal(assignments[["idx", "sentence", "label"]], original, check_dtype=False)
            train_identity_verified = True
        expected = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42).split(assignments.idx, assignments.label, groups))
        saved_audit = csv("fold_audit.csv")
        pooled_tfidf, pooled_bert = [], {epoch: [] for epoch in (1, 2, 3, 4)}
        hashes, bundles, steps, counts = set(), 0, [], []
        for fold, (train, valid) in enumerate(expected, 1):
            source = assignments.iloc[valid]
            require(source.fold.eq(fold).all(), "Fold différent de StratifiedGroupKFold")
            require(not set(groups.iloc[train]) & set(groups.iloc[valid]), "Fuite de groupes")
            require(not set(normalized.iloc[train]) & set(normalized.iloc[valid]), "Fuite de textes normalisés")
            saved = saved_audit.loc[saved_audit.fold.eq(fold)].iloc[0]
            require(saved.n_train == len(train) and saved.n_validation_internal == len(valid), "Effectifs incorrects")
            for split, indices in [("train", train), ("validation", valid)]:
                labels = assignments.iloc[indices].label
                require(getattr(saved, split+"_negative") == labels.eq(0).sum()
                        and getattr(saved, split+"_positive") == labels.eq(1).sum(), "Distribution de classes incorrecte")
            require(saved.train_idx_sha256 == index_hash(assignments.iloc[train].idx)
                    and saved.validation_idx_sha256 == index_hash(source.idx), "Empreinte des indices différente")
            fold_tables = {}
            for model, epochs in [("tfidf", [None]), ("bert", (1, 2, 3, 4))]:
                for epoch in epochs:
                    folder = f"{model}/fold_{fold}"+(f"/epoch_{epoch}" if epoch else "")
                    predictions = csv(folder+"/predictions.csv")
                    record = json.loads(raw(folder+"/metrics.json"))
                    marker = json.loads(raw(folder+"/complete.json"))
                    for name, digest in marker["files"].items():
                        require(hashlib.sha256(raw(folder+"/"+name)).hexdigest() == digest, "Bundle modifié")
                    bundles += 1
                    require(len(predictions) == len(source) and predictions.idx.is_unique
                            and np.array_equal(predictions.idx, source.idx)
                            and np.array_equal(predictions.true_label, source.label)
                            and predictions.fold.eq(fold).all(), "Prédictions désalignées")
                    recalculated, detail = prediction_metrics(predictions)
                    for key, value in recalculated.items():
                        close(value, record[key], f"{folder}/{key}")
                    if model == "tfidf":
                        provenance = record["provenance"]
                        require(provenance["protocol"] == protocol["protocol_sha256"]
                                and marker["compatibility_sha256"] == object_hash(provenance), "Provenance TF-IDF incorrecte")
                        require(provenance["train_idx"] == index_hash(assignments.iloc[train].idx)
                                and provenance["valid_idx"] == index_hash(source.idx), "Indices TF-IDF incorrects")
                        pooled_tfidf.append(predictions)
                    else:
                        comp = record["compatibility"]
                        require(predictions.epoch.eq(epoch).all() and object_hash(comp) == marker["compatibility_sha256"], "Provenance époque incorrecte")
                        require(comp["train_idx_sha256"] == index_hash(assignments.iloc[train].idx)
                                and comp["validation_idx_sha256"] == index_hash(source.idx), "Indices BERT incorrects")
                        hashes.add(record["initial_head_sha256"])
                        diagnostics.append({"fold": fold, "epoch": epoch, "n_examples": len(predictions),
                            **detail, "trainer_validation_loss": record["validation_loss"],
                            "trainer_minus_logits": record["validation_loss"]-recalculated["log_loss"],
                            "probabilities_minus_logits": detail["log_loss_from_probabilities"]-recalculated["log_loss"]})
                        pooled_bert[epoch].append(predictions)
                        fold_tables[epoch] = predictions
            complete = json.loads(raw(f"bert/fold_{fold}/fold_complete.json"))
            started = json.loads(raw(f"bert/fold_{fold}/started.json"))
            initial = json.loads(raw("bert/initial_head.json"))
            require(complete["epoch"] == 4 and complete["global_step"] == 4*math.ceil(len(train)/16), "Fold BERT incomplet")
            require(complete["initial_head_sha256"] == started["initial_head_sha256"] == initial["sha256"], "Tête initiale incohérente")
            for first, last in [(1, 2), (2, 3), (3, 4), (2, 4)]:
                previous = fold_tables[first].correct.to_numpy()
                current = fold_tables[last].correct.to_numpy()
                transitions.append({"fold": fold, "epoch_before": first, "epoch_after": last,
                    "both_correct": int((previous & current).sum()), "both_wrong": int((~previous & ~current).sum()),
                    "corrected": int((~previous & current).sum()), "regressed": int((previous & ~current).sum()),
                    "net_corrected": int(current.sum()-previous.sum())})
            counts.append({"fold": fold, "n_train": len(train), "n_validation": len(valid), "group_overlap": 0})
            steps.append(complete["global_step"])
        require(len(hashes) == 1, "Têtes initiales différentes entre folds")
        contradiction = assignments.groupby("group_id").label.nunique().gt(1)
        conflicts = csv("conflicting_groups.csv")
        require(set(conflicts.group_id) == set(contradiction[contradiction].index)
                and len(conflicts) == 5 and conflicts.n_rows.sum() == 10, "Groupes contradictoires différents")
        for tables, saved in [(pooled_tfidf, json.loads(raw("tfidf_oof_metrics.json")))]+[
            (pooled_bert[epoch], json.loads(raw("bert_oof_epoch_metrics.json"))[epoch-1]) for epoch in (1, 2, 3, 4)]:
            pooled = pd.concat(tables).sort_values("idx")
            require(len(pooled) == 67349 and pooled.idx.is_unique and np.array_equal(pooled.idx, assignments.idx), "OOF incomplet")
            values, _ = prediction_metrics(pooled)
            for key, value in values.items():
                close(value, saved[key], "OOF/"+key)
        verification = {"status": "passed", "full_prediction_audit": True, "training_launched": False,
            "archive_sha256": manifest["archive_sha256"], "n_examples": 67349, "n_groups": 66978,
            "n_conflicting_groups": 5, "n_rows_in_conflicting_groups": 10,
            "assignment_sha256": protocol["protocol"]["assignments_sha256"],
            "official_train_cached_identity_verified": train_identity_verified,
            "n_verified_bundles": bundles, "n_tfidf_predictions": 67349, "n_bert_predictions": 269396,
            "steps_per_fold": steps, "folds": counts, "std_ddof": 1,
            "training_loss_scope": "exported online example-weighted epoch mean; full batch trace unavailable",
            "training_loss_independently_reconstructible_from_sparse_history": False,
            "checkpoint_weights_present": False}
        return verification, pd.DataFrame(diagnostics), pd.DataFrame(transitions)
