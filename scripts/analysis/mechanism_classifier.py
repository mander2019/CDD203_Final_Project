#!/usr/bin/env python3
"""Classify a drug's mechanism from its response profile.

Inputs are the averaged response table (results/averaged/averaged.h5ad),
the drug master list (results/h5ad_summary/drug_master_list.csv), and
PubChem SMILES for the 188 drugs (data/drug_smiles.csv).

Design, agreed with Matthew Dec 10, 2026:
- One row per drug per cell line at the top dose (10 uM): 564 rows.
  Vehicle rows are all zeros in the response layer and stay out.
- Primary run drops unreliable rows: thin conditions and replicate
  correlation under 0.9 or missing. A sensitivity run keeps everything.
- Genes are preselected once, before the folds: the 200 most variable
  genes across the primary rows. The selection uses no labels, so the
  leakage is small; an overlap check per fold quantifies it.
- Splits are by drug, five folds, stratified by label, so no drug is
  in training and testing at the same time.
- Models on the response profiles: logistic regression, random forest,
  and a small MLP. Baselines: majority class, and the same classifiers
  trained on Morgan fingerprints instead of response. A combined
  variant concatenates the 200 response genes with the 2048-bit Morgan
  fingerprint and trains the same three models on the joint features.
- Follow-ups: leave-one-target-out for HDAC, JAK, and Aurora Kinase;
  a dose check applying the top-dose model to lower doses; and the
  high-confidence wrong predictions as repurposing leads.

Outputs (default results/mechanism/):
- mechanism_summary.md, metrics.json, confusion matrices,
  leads.csv, selected_genes.csv

Usage:
    python scripts/mechanism_classifier.py results/averaged/averaged.h5ad
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048, includeChirality=True
)
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TOP_DOSE = 10000
BIG_TARGETS = ["HDAC", "JAK", "Aurora Kinase"]
LOW_DOSES = [10, 100, 1000]


def stratified_group_folds(drug_labels, n_splits=5, seed=42):
    """Assign each drug to one fold, stratified by label.

    Drugs sharing a label are dealt round-robin across folds, so each
    fold holds a proportional share of every label. Labels with fewer
    drugs than folds simply miss some folds. Returns a list of 5 sets
    of drug names, one per test fold.
    """
    rng = np.random.default_rng(seed)
    folds = [set() for _ in range(n_splits)]
    by_label = {}
    for drug, label in drug_labels.items():
        by_label.setdefault(label, []).append(drug)
    for label, drugs in sorted(by_label.items()):
        order = rng.permutation(drugs)
        for i, drug in enumerate(order):
            folds[i % n_splits].add(drug)
    return folds


def make_response_models(seed):
    return {
        "logreg": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=2000, random_state=seed
            ),
        ),
        "rf": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
        "mlp": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=20,
                max_iter=500,
                random_state=seed,
            ),
        ),
    }


def make_structure_models(seed):
    return {
        "logreg_fp": LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=2000, random_state=seed
        ),
        "rf_fp": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
    }


def run_cv(X, y, drugs, folds, models, class_names):
    """Grouped CV with pooled out-of-fold predictions.

    Returns per-model dicts with OOF predictions, probabilities, and
    metrics computed on all OOF rows at once.
    """
    y = np.asarray(y)
    drugs = np.asarray(drugs)
    results = {}
    for name, model in models.items():
        oof_pred = np.empty(len(y), dtype=object)
        oof_proba = np.zeros((len(y), len(class_names)))
        fold_id = np.full(len(y), -1, dtype=int)
        for fold_no, test_drugs in enumerate(folds):
            test_idx = np.array([d in test_drugs for d in drugs])
            train_idx = ~test_idx
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model_clone = _clone(model)
                model_clone.fit(X[train_idx], y[train_idx])
            fold_id[test_idx] = fold_no
            oof_pred[test_idx] = model_clone.predict(X[test_idx])
            proba = model_clone.predict_proba(X[test_idx])
            for j, cls in enumerate(model_clone.classes_):
                oof_proba[test_idx, class_names.index(cls)] = proba[:, j]
        results[name] = {
            "oof_pred": oof_pred,
            "oof_proba": oof_proba,
            "metrics": metrics_from_oof(y, oof_pred, oof_proba, class_names, fold_id),
            "confusion": confusion_matrix(y, oof_pred, labels=class_names).tolist(),
        }
    return results


def _clone(model):
    from sklearn.base import clone

    return clone(model)


def _fold_stats(values):
    """Mean, sd, and approximate 95% CI across CV folds (small n, so rough)."""
    values = np.asarray(values, dtype=float)
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    half = 1.96 * sd / np.sqrt(len(values)) if len(values) > 1 else 0.0
    return {
        "per_fold": [float(v) for v in values],
        "mean": float(values.mean()),
        "sd": sd,
        "ci95": [float(values.mean() - half), float(values.mean() + half)],
    }


def metrics_from_oof(y_true, y_pred, y_proba, class_names, fold_id):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    class_index = {cls: i for i, cls in enumerate(class_names)}
    y_idx = np.array([class_index[v] for v in y_true])
    one_hot = np.zeros_like(y_proba)
    one_hot[np.arange(len(y_idx)), y_idx] = 1.0
    # Calibration: bin rows by top-label confidence, compare bin accuracy
    # with mean confidence. ECE is the weighted mean absolute gap.
    conf = y_proba.max(axis=1)
    correct = (y_pred == y_true).astype(float)
    ece, bins = 0.0, []
    for lo in np.arange(0.0, 1.0, 0.1):
        in_bin = (conf >= lo) & (conf < lo + 0.1 if lo < 0.9 else conf <= 1.0)
        if in_bin.sum():
            gap = abs(correct[in_bin].mean() - conf[in_bin].mean())
            ece += gap * in_bin.mean()
            bins.append({
                "bin_lo": float(lo), "n": int(in_bin.sum()),
                "mean_confidence": float(conf[in_bin].mean()),
                "accuracy": float(correct[in_bin].mean()),
            })
    fold_acc, fold_f1 = [], []
    for fold_no in sorted(set(fold_id.tolist())):
        in_fold = fold_id == fold_no
        fold_acc.append(accuracy_score(y_true[in_fold], y_pred[in_fold]))
        fold_f1.append(f1_score(y_true[in_fold], y_pred[in_fold],
                                 average="macro", zero_division=0))
    per_class = lambda scores: {
        cls: float(v) for cls, v in zip(class_names, scores)
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "top2_accuracy": float(top_k_accuracy_score(
            y_true, y_proba, k=2, labels=class_names))
        if len(class_names) > 2 else None,
        "top3_accuracy": float(top_k_accuracy_score(
            y_true, y_proba, k=3, labels=class_names))
        if len(class_names) > 3 else None,
        "log_loss": float(log_loss(y_true, y_proba, labels=class_names)),
        "brier_score": float(np.mean(np.sum((y_proba - one_hot) ** 2, axis=1))),
        "calibration_ece": float(ece),
        "calibration_bins": bins,
        "fold_accuracy": _fold_stats(fold_acc),
        "fold_macro_f1": _fold_stats(fold_f1),
        "per_class_precision": per_class(precision_score(
            y_true, y_pred, labels=class_names, average=None, zero_division=0)),
        "per_class_recall": per_class(recall_score(
            y_true, y_pred, labels=class_names, average=None, zero_division=0)),
        "per_class_f1": per_class(f1_score(
            y_true, y_pred, labels=class_names, average=None, zero_division=0)),
        "per_class_support": {
            cls: int((y_true == cls).sum()) for cls in class_names
        },
    }


def morgan_fp(smiles, n_bits=2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits, dtype=np.float32)
    return np.asarray(_MORGAN_GEN.GetFingerprint(mol), dtype=np.float32)


def plot_confusion(cm, class_names, title, path):
    fig, ax = plt.subplots(figsize=(11, 9))
    disp = ConfusionMatrixDisplay(confusion_matrix=np.asarray(cm), display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("averaged", type=Path, help="Path to averaged.h5ad")
    parser.add_argument(
        "--drug-master",
        type=Path,
        default=Path("results/h5ad_summary/drug_master_list.csv"),
        help="Drug master list with target/pathway labels",
    )
    parser.add_argument(
        "--smiles",
        type=Path,
        default=Path("data/drug_smiles.csv"),
        help="PubChem SMILES per drug",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/mechanism"),
        help="Where to write results",
    )
    parser.add_argument("--n-genes", type=int, default=200, help="Genes preselected by variance")
    parser.add_argument(
        "--rep-corr-min",
        type=float,
        default=0.9,
        help="Drop rows with replicate correlation under this (primary run)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    outdir = args.output_dir
    outdir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(args.averaged)
    master = pd.read_csv(args.drug_master)
    smiles_df = pd.read_csv(args.smiles)
    print(f"Conditions: {adata.n_obs:,}; genes: {adata.n_vars:,}")

    obs = adata.obs
    resp = adata.layers["response"]
    label_cols = {
        "pathway_level_1": "pathway_level_1",
        "pathway": "pathway",
        "target": "target",
    }
    labels = master.set_index("product_name")[
        ["pathway_level_1", "pathway", "target"]
    ]
    smiles = smiles_df.set_index("product_name")["smiles"]

    # --- Modeling rows: top-dose drugged conditions only ---
    is_top = (obs["dose"].to_numpy() == TOP_DOSE) & (~obs["is_vehicle"].to_numpy())
    top_idx = np.flatnonzero(is_top)
    top_obs = obs.iloc[top_idx].copy()
    missing_labels = set(top_obs["product_name"]) - set(labels.index)
    missing_smiles = set(top_obs["product_name"]) - set(smiles.index)
    if missing_labels:
        parser.error(f"Drugs missing labels: {sorted(missing_labels)}")
    if missing_smiles:
        parser.error(f"Drugs missing SMILES: {sorted(missing_smiles)}")
    for col in label_cols:
        top_obs[col] = top_obs["product_name"].map(labels[col])
    if top_obs["pathway_level_1"].isna().any():
        parser.error("Some top-dose rows have no pathway_level_1 label")

    # --- Quality filter (primary run) ---
    bad_qc = (
        top_obs["thin"].to_numpy()
        | (top_obs["rep_corr"].to_numpy() < args.rep_corr_min)
        | np.isnan(top_obs["rep_corr"].to_numpy())
    )
    primary_idx = top_idx[~bad_qc]
    print(
        f"Top-dose drugged rows: {len(top_idx)}; "
        f"primary (quality filter on): {len(primary_idx)}; "
        f"dropped by filter: {int(bad_qc.sum())}"
    )

    # --- Preselect genes once, by variance across the primary rows ---
    resp_primary = np.asarray(resp[primary_idx, :].toarray(), dtype=np.float64)
    gene_var = resp_primary.var(axis=0)
    top_genes = np.argsort(gene_var)[::-1][: args.n_genes]
    gene_names = adata.var_names[top_genes].tolist()
    pd.DataFrame({"gene": gene_names, "variance": gene_var[top_genes]}).to_csv(
        outdir / "selected_genes.csv", index=False
    )
    print(f"Preselected {len(gene_names)} genes by variance")

    # Overlap check: reselect leaving out each fold's drugs, compare.
    primary_obs = top_obs[~bad_qc]
    drug_labels_primary = dict(
        zip(
            primary_obs["product_name"],
            primary_obs["pathway_level_1"],
        )
    )
    folds = stratified_group_folds(drug_labels_primary, n_splits=5, seed=args.seed)
    full_set = set(gene_names)
    overlaps = []
    primary_drugs = primary_obs["product_name"].to_numpy()
    for test_drugs in folds:
        keep = np.array([d not in test_drugs for d in primary_drugs])
        v = resp_primary[keep].var(axis=0)
        sub = set(adata.var_names[np.argsort(v)[::-1][: args.n_genes]].tolist())
        overlaps.append(len(full_set & sub) / args.n_genes)
    overlap = {"median": float(np.median(overlaps)), "min": float(np.min(overlaps))}
    print(f"Gene-set overlap leaving one fold out: median {overlap['median']:.3f}, min {overlap['min']:.3f}")

    X_primary = resp_primary[:, top_genes]
    y_primary = primary_obs["pathway_level_1"].to_numpy()
    drugs_primary = primary_drugs
    class_names = sorted(set(y_primary.tolist()))

    # --- Primary CV: response models ---
    models = make_response_models(args.seed)
    primary = run_cv(X_primary, y_primary, drugs_primary, folds, models, class_names)

    # --- Baselines: majority class and structure (fingerprints) ---
    dummy = DummyClassifier(strategy="most_frequent")
    dummy_res = run_cv(
        X_primary, y_primary, drugs_primary, folds, {"majority": dummy}, class_names
    )
    fp_by_drug = {
        drug: morgan_fp(smiles[drug])
        for drug in sorted(set(top_obs["product_name"].tolist()))
    }
    X_fp = np.stack([fp_by_drug[d] for d in drugs_primary])
    structure = run_cv(
        X_fp, y_primary, drugs_primary, folds,
        make_structure_models(args.seed), class_names,
    )

    # --- Combined: response genes + Morgan fingerprint ---
    X_comb = np.hstack([X_primary, X_fp])
    combined = {
        f"{n}_comb": r
        for n, r in run_cv(
            X_comb, y_primary, drugs_primary, folds,
            make_response_models(args.seed), class_names,
        ).items()
    }

    # --- Sensitivity run: all top-dose rows, same genes ---
    resp_all = np.asarray(resp[top_idx, :].toarray(), dtype=np.float64)
    X_all = resp_all[:, top_genes]
    y_all = top_obs["pathway_level_1"].to_numpy()
    drugs_all = top_obs["product_name"].to_numpy()
    drug_labels_all = dict(zip(drugs_all, y_all))
    folds_all = stratified_group_folds(drug_labels_all, n_splits=5, seed=args.seed)
    sensitivity = run_cv(X_all, y_all, drugs_all, folds_all, models, class_names)
    X_fp_all = np.stack([fp_by_drug[d] for d in drugs_all])
    X_all_comb = np.hstack([X_all, X_fp_all])
    sensitivity_comb = {
        f"{n}_comb": r
        for n, r in run_cv(
            X_all_comb, y_all, drugs_all, folds_all,
            make_response_models(args.seed), class_names,
        ).items()
    }

    # --- Secondary label sets (response models only) ---
    secondary = {}
    y_pathway = top_obs["pathway"].to_numpy()
    pw_names = sorted(set(y_pathway[~bad_qc].tolist()))
    secondary["pathway"] = run_cv(
        X_primary, y_pathway[~bad_qc], drugs_primary, folds,
        models, pw_names,
    )
    secondary["pathway_comb"] = {
        f"{n}_comb": r
        for n, r in run_cv(
            X_comb, y_pathway[~bad_qc], drugs_primary, folds,
            make_response_models(args.seed), pw_names,
        ).items()
    }
    big_mask = top_obs["target"].isin(BIG_TARGETS).to_numpy() & (~bad_qc)
    big_idx = np.flatnonzero(big_mask)
    y_target = top_obs.iloc[big_idx]["target"].to_numpy()
    drugs_target = top_obs.iloc[big_idx]["product_name"].to_numpy()
    tg_names = sorted(set(y_target.tolist()))
    folds_tg = stratified_group_folds(
        dict(zip(drugs_target, y_target)), n_splits=5, seed=args.seed
    )
    resp_big = np.asarray(resp[top_idx[big_idx], :].toarray(), dtype=np.float64)
    secondary["target_big3"] = run_cv(
        resp_big[:, top_genes], y_target, drugs_target, folds_tg, models, tg_names
    )
    X_fp_big = np.stack([fp_by_drug[d] for d in drugs_target])
    X_big_comb = np.hstack([resp_big[:, top_genes], X_fp_big])
    secondary["target_big3_comb"] = {
        f"{n}_comb": r
        for n, r in run_cv(
            X_big_comb, y_target, drugs_target, folds_tg,
            make_response_models(args.seed), tg_names,
        ).items()
    }

    # --- Leave-one-target-out (primary labels) ---
    target_of_drug = dict(zip(master["product_name"], master["target"]))
    loto = {}
    combined_models = make_response_models(args.seed)
    for target in BIG_TARGETS:
        test_drugs = {d for d, t in target_of_drug.items() if t == target}
        test_mask = np.array([d in test_drugs for d in drugs_primary])
        train_mask = ~test_mask
        entry = {}
        for name, model in models.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = _clone(model)
                m.fit(X_primary[train_mask], y_primary[train_mask])
            pred = m.predict(X_primary[test_mask])
            acc = float(accuracy_score(y_primary[test_mask], pred))
            true_label = y_primary[test_mask][0]
            frac_right_label = float(np.mean(pred == true_label))
            entry[name] = {
                "accuracy": acc,
                "n_test_drugs": len(test_drugs),
                "n_test_rows": int(test_mask.sum()),
                "true_pathway": str(true_label),
                "frac_predicted_as_true_pathway": frac_right_label,
            }
        for name, model in combined_models.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = _clone(model)
                m.fit(X_comb[train_mask], y_primary[train_mask])
            pred = m.predict(X_comb[test_mask])
            acc = float(accuracy_score(y_primary[test_mask], pred))
            true_label = y_primary[test_mask][0]
            frac_right_label = float(np.mean(pred == true_label))
            entry[f"{name}_comb"] = {
                "accuracy": acc,
                "n_test_drugs": len(test_drugs),
                "n_test_rows": int(test_mask.sum()),
                "true_pathway": str(true_label),
                "frac_predicted_as_true_pathway": frac_right_label,
            }
        loto[target] = entry

    # --- Dose check: train on all primary top-dose rows, predict lower doses ---
    # Response models only. The combined models are excluded on purpose:
    # the fingerprint is the same at every dose, and the dose check trains
    # on the same drugs it tests, so a combined model just recognizes the
    # drug from its fingerprint and repeats the memorized label. That gave
    # 0.99-1.00 accuracy, which is leakage, not signal.
    dose_check = {}
    trained = {}
    for name, model in models.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = _clone(model)
            m.fit(X_primary, y_primary)
        trained[name] = m
    top_pred = {}
    for name, m in trained.items():
        top_pred[name] = m.predict(X_primary)
    for dose in LOW_DOSES:
        is_dose = (obs["dose"].to_numpy() == dose) & (~obs["is_vehicle"].to_numpy())
        d_idx = np.flatnonzero(is_dose)
        d_obs = obs.iloc[d_idx].copy()
        d_bad = (
            d_obs["thin"].to_numpy()
            | (d_obs["rep_corr"].to_numpy() < args.rep_corr_min)
            | np.isnan(d_obs["rep_corr"].to_numpy())
        )
        keep = d_idx[~d_bad]
        d_obs = obs.iloc[keep].copy()
        d_obs["pathway_level_1"] = d_obs["product_name"].map(
            labels["pathway_level_1"]
        )
        X_d = np.asarray(resp[keep, :].toarray(), dtype=np.float64)[:, top_genes]
        y_d = d_obs["pathway_level_1"].to_numpy()
        key = f"{dose}nM"
        dose_check[key] = {"n_rows": int(len(keep))}
        for name, m in trained.items():
            pred_d = m.predict(X_d)
            acc = float(accuracy_score(y_d, pred_d))
            # Agreement with the same drug-line's top-dose prediction.
            agree_num, agree_den = 0, 0
            top_map = {
                (d, c): p
                for d, c, p in zip(
                    drugs_primary, primary_obs["cell_type"], top_pred[name]
                )
            }
            for d, c, p in zip(
                d_obs["product_name"], d_obs["cell_type"], pred_d
            ):
                if (d, c) in top_map:
                    agree_den += 1
                    agree_num += int(top_map[(d, c)] == p)
            dose_check[key][name] = {
                "accuracy": acc,
                "agree_with_top_dose": float(agree_num / agree_den) if agree_den else None,
            }

    # --- Leads: high-confidence wrong OOF predictions, best overall model ---
    all_primary = {**primary, **combined}
    best_name = max(all_primary, key=lambda n: all_primary[n]["metrics"]["macro_f1"])
    best = all_primary[best_name]
    wrong = best["oof_pred"] != y_primary
    conf = best["oof_proba"].max(axis=1)
    lead_mask = wrong & (conf >= 0.7)
    leads = pd.DataFrame(
        {
            "drug": drugs_primary[lead_mask],
            "cell_type": primary_obs["cell_type"].to_numpy()[lead_mask],
            "true_label": y_primary[lead_mask],
            "predicted_label": best["oof_pred"][lead_mask],
            "confidence": conf[lead_mask],
            "model": best_name,
        }
    ).sort_values("confidence", ascending=False)
    leads.to_csv(outdir / "leads.csv", index=False)

    # --- Confusion figures (primary labels) ---
    for name in ["logreg", "rf", "mlp", "logreg_comb", "logreg_fp"]:
        src = all_primary[name] if name in all_primary else structure[name]
        plot_confusion(
            src["confusion"],
            class_names,
            f"{name} on pathway_level_1 (out-of-fold)",
            outdir / f"confusion_{name}.png",
        )

    # --- Save metrics and summary ---
    metrics = {
        "setup": {
            "top_dose_rows": int(len(top_idx)),
            "primary_rows": int(len(primary_idx)),
            "n_drugs_primary": int(len(set(drugs_primary.tolist()))),
            "n_genes_selected": int(args.n_genes),
            "gene_overlap_leave_fold_out": overlap,
            "classes_pathway_level_1": class_names,
        },
        "primary": {n: r["metrics"] for n, r in primary.items()},
        "combined": {n: r["metrics"] for n, r in combined.items()},
        "majority_baseline": {n: r["metrics"] for n, r in dummy_res.items()},
        "structure_fingerprints": {n: r["metrics"] for n, r in structure.items()},
        "sensitivity_all_rows": {n: r["metrics"] for n, r in sensitivity.items()},
        "sensitivity_combined": {n: r["metrics"] for n, r in sensitivity_comb.items()},
        "secondary_pathway": {n: r["metrics"] for n, r in secondary["pathway"].items()},
        "secondary_pathway_comb": {
            n: r["metrics"] for n, r in secondary["pathway_comb"].items()
        },
        "secondary_target_big3": {
            n: r["metrics"] for n, r in secondary["target_big3"].items()
        },
        "secondary_target_big3_comb": {
            n: r["metrics"] for n, r in secondary["target_big3_comb"].items()
        },
        "leave_one_target_out": loto,
        "dose_check": dose_check,
        "best_model": best_name,
        "n_leads": int(len(leads)),
    }
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    lines = [
        "# Mechanism-from-response summary",
        "",
        f"Top-dose drugged rows: {len(top_idx)}; primary (quality filter on): "
        f"{len(primary_idx)}; dropped by filter: {int(bad_qc.sum())}",
        f"Genes preselected by variance: {args.n_genes}; "
        f"leave-one-fold-out overlap median {overlap['median']:.3f}, min {overlap['min']:.3f}",
        "",
        "## Primary: pathway_level_1, grouped 5-fold CV by drug",
        "",
        "| model | accuracy | balanced accuracy | macro F1 | kappa | top-3 acc | log loss |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in ["logreg", "rf", "mlp", "logreg_comb", "rf_comb", "mlp_comb"]:
        m = all_primary[name]["metrics"]
        lines.append(
            f"| {name} | {m['accuracy']:.3f} | {m['balanced_accuracy']:.3f} | {m['macro_f1']:.3f} | "
            f"{m['cohen_kappa']:.3f} | {m['top3_accuracy']:.3f} | {m['log_loss']:.3f} |"
        )
    for name, res in [("majority", dummy_res), ("logreg_fp", structure), ("rf_fp", structure)]:
        m = res[name]["metrics"]
        lines.append(
            f"| {name} | {m['accuracy']:.3f} | {m['balanced_accuracy']:.3f} | {m['macro_f1']:.3f} | "
            f"{m['cohen_kappa']:.3f} | {m['top3_accuracy']:.3f} | {m['log_loss']:.3f} |"
        )
    lines += [
        "",
        "Full metrics (per-class precision/recall/F1/support, weighted F1, "
        "top-2/top-3 accuracy, Brier score, calibration ECE and bins, "
        "per-fold accuracy and macro F1 with 95% CIs) are in metrics.json.",
        "",
        "## Sensitivity: all top-dose rows, same genes",
        "",
        "| model | accuracy | macro F1 |",
        "|---|---|---|",
    ]
    for name in ["logreg", "rf", "mlp"]:
        m = sensitivity[name]["metrics"]
        lines.append(f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} |")
    for name in ["logreg_comb", "rf_comb", "mlp_comb"]:
        m = sensitivity_comb[name]["metrics"]
        lines.append(f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} |")
    lines += [
        "",
        "## Secondary label sets (response models)",
        "",
        "### Fine pathway (20 groups)",
        "",
        "| model | accuracy | macro F1 |",
        "|---|---|---|",
    ]
    for name in ["logreg", "rf", "mlp"]:
        m = secondary["pathway"][name]["metrics"]
        lines.append(f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} |")
    for name in ["logreg_comb", "rf_comb", "mlp_comb"]:
        m = secondary["pathway_comb"][name]["metrics"]
        lines.append(f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} |")
    lines += [
        "",
        "### Target, HDAC vs JAK vs Aurora Kinase only",
        "",
        "| model | accuracy | macro F1 |",
        "|---|---|---|",
    ]
    for name in ["logreg", "rf", "mlp"]:
        m = secondary["target_big3"][name]["metrics"]
        lines.append(f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} |")
    for name in ["logreg_comb", "rf_comb", "mlp_comb"]:
        m = secondary["target_big3_comb"][name]["metrics"]
        lines.append(f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} |")
    lines += ["", "## Leave-one-target-out (accuracy on held-out target's drugs)", ""]
    for target, entry in loto.items():
        lines.append(f"- {target}: " + ", ".join(
            f"{n} {e['accuracy']:.3f} ({e['n_test_drugs']} drugs)"
            for n, e in entry.items()
        ))
    lines += ["", "## Dose check (models trained on top dose)", ""]
    for dose_key, entry in dose_check.items():
        lines.append(f"- {dose_key} ({entry['n_rows']} rows): " + ", ".join(
            f"{n} acc {v['accuracy']:.3f}, agree {v['agree_with_top_dose']:.3f}"
            for n, v in entry.items() if isinstance(v, dict)
        ))
    lines += [
        "",
        f"## Leads: {len(leads)} high-confidence wrong predictions "
        f"(best model {best_name}, confidence >= 0.7)",
        "",
        "See leads.csv for the full list.",
        "",
    ]
    (outdir / "mechanism_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"Results written to {outdir}")


if __name__ == "__main__":
    main()
