"""End-to-end training, evaluation, and artifact export pipeline for OncoVigil RACE-XGB."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.features import CANONICAL_FEATURES, FEATURE_SPECS, SKLEARN_TO_CANONICAL
from backend.race_xgb import (
    LeafProximityIndex,
    MondrianConformalCalibrator,
    compute_binary_metrics,
    compute_specificity,
    explain_sample_shap,
    optimize_race_xgb_hyperparams,
    predict_lrc_proba,
    select_features_shap_stability,
    sigmoid,
    train_lrc_boost,
)

RANDOM_SEED = 42
RECALL_TARGET = 0.98
ALPHA_BENIGN = 0.05
ALPHA_MALIGNANT = 0.03
MODEL_VERSION = "RACE-XGB 1.0.0"

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def load_canonical_wdbc() -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    raw = load_breast_cancer(as_frame=True)
    df = raw.data.rename(columns=SKLEARN_TO_CANONICAL)
    df = df[CANONICAL_FEATURES].copy()
    # sklearn target: 0 = malignant, 1 = benign -> flip to 1 = malignant, 0 = benign
    y = (1 - raw.target.to_numpy()).astype(int)
    case_ids = [f"WDBC-{i + 1:04d}" for i in range(len(df))]
    return df, y, case_ids


def summarize_fold_metrics(fold_metrics: List[Dict[str, float]]) -> Dict[str, Any]:
    keys = [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1_score",
        "f2_score",
        "roc_auc",
        "brier_score",
        "abstention_rate",
    ]
    summary: Dict[str, Any] = {}
    n = len(fold_metrics)
    for k in keys:
        vals = np.array([m[k] for m in fold_metrics], dtype=float)
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        ci95 = float(1.96 * std / np.sqrt(max(1, n)))
        summary[k] = {
            "mean": mean,
            "std": std,
            "ci95_half": ci95,
            "ci95_low": float(max(0.0, mean - ci95)),
            "ci95_high": float(min(1.0, mean + ci95)) if k != "brier_score" else float(mean + ci95),
        }
    return summary


def build_roc_and_calibration(
    y_true: np.ndarray, y_prob: np.ndarray
) -> Tuple[List[Dict[str, float]], List[Dict[str, Any]]]:
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    # Downsample to <= 120 points preserving endpoints for smooth UI rendering
    if len(fpr) > 120:
        idx = np.unique(np.linspace(0, len(fpr) - 1, 120, dtype=int))
        fpr, tpr, thr = fpr[idx], tpr[idx], thr[idx]
    roc_points = [
        {
            "fpr": float(f),
            "tpr": float(t),
            "threshold": float(min(max(th, 0.0), 1.0)) if np.isfinite(th) else 1.0,
        }
        for f, t, th in zip(fpr, tpr, thr)
    ]

    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=8, strategy="uniform")
    bins = np.linspace(0.0, 1.0, 9)
    bin_indices = np.clip(np.digitize(y_prob, bins[1:-1]), 0, 7)
    counts = [int(np.sum(bin_indices == i)) for i in range(8)]
    cal_points = [
        {
            "mean_predicted_prob": float(mp),
            "fraction_of_positives": float(fp),
            "bin_count": int(counts[i]) if i < len(counts) else 0,
        }
        for i, (mp, fp) in enumerate(zip(prob_true, prob_pred))
    ]
    return roc_points, cal_points


def build_dataset_insights(df: pd.DataFrame, y: np.ndarray) -> Dict[str, Any]:
    benign_mask = y == 0
    mal_mask = y == 1
    feature_stats: List[Dict[str, Any]] = []
    distributions: Dict[str, Any] = {}

    for spec in FEATURE_SPECS:
        col = df[spec.name].to_numpy()
        b_col = col[benign_mask]
        m_col = col[mal_mask]

        feature_stats.append(
            {
                "name": spec.name,
                "label": spec.label,
                "group": spec.group,
                "unit": spec.unit,
                "description": spec.description,
                "min_valid": spec.min_valid,
                "max_valid": spec.max_valid,
                "overall": {
                    "mean": float(np.mean(col)),
                    "std": float(np.std(col)),
                    "median": float(np.median(col)),
                    "min": float(np.min(col)),
                    "max": float(np.max(col)),
                    "p05": float(np.percentile(col, 5)),
                    "p95": float(np.percentile(col, 95)),
                },
                "benign": {
                    "mean": float(np.mean(b_col)),
                    "std": float(np.std(b_col)),
                    "median": float(np.median(b_col)),
                    "min": float(np.min(b_col)),
                    "max": float(np.max(b_col)),
                },
                "malignant": {
                    "mean": float(np.mean(m_col)),
                    "std": float(np.std(m_col)),
                    "median": float(np.median(m_col)),
                    "min": float(np.min(m_col)),
                    "max": float(np.max(m_col)),
                },
            }
        )

        # Shared 14-bin histogram across Benign and Malignant
        edges = np.linspace(float(np.min(col)), float(np.max(col)), 15)
        b_hist, _ = np.histogram(b_col, bins=edges)
        m_hist, _ = np.histogram(m_col, bins=edges)
        bins_data = []
        for i in range(len(b_hist)):
            bins_data.append(
                {
                    "bin_start": float(edges[i]),
                    "bin_end": float(edges[i + 1]),
                    "bin_center": float(0.5 * (edges[i] + edges[i + 1])),
                    "benign_count": int(b_hist[i]),
                    "malignant_count": int(m_hist[i]),
                }
            )
        distributions[spec.name] = bins_data

    corr_df = df.corr(method="pearson")
    return {
        "summary": {
            "dataset_name": "Wisconsin Diagnostic Breast Cancer (WDBC)",
            "total_samples": int(len(df)),
            "num_features": int(df.shape[1]),
            "benign_samples": int(np.sum(benign_mask)),
            "malignant_samples": int(np.sum(mal_mask)),
            "benign_ratio": float(np.mean(benign_mask)),
            "malignant_ratio": float(np.mean(mal_mask)),
            "missing_values": int(df.isna().sum().sum()),
        },
        "feature_stats": feature_stats,
        "distributions": distributions,
        "correlation": {
            "features": CANONICAL_FEATURES,
            "matrix": [[float(v) for v in row] for row in corr_df.to_numpy()],
        },
    }


def run_cv_evaluation(
    X_all: np.ndarray, y: np.ndarray
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Evaluate all 9 models across identical Repeated Stratified 5-Fold x 3 Repeats (15 folds).
    No data leakage: feature selection, threshold tuning, LRC-Boost, and conformal calibration
    are strictly nested inside each training fold.
    """
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_SEED)

    # First run Optuna joint Bayesian optimization on a dedicated stratified split
    sss_opt = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_SEED)
    opt_tr_idx, _ = next(sss_opt.split(X_all, y))
    sel_opt_names, sel_opt_idx, _ = select_features_shap_stability(
        X_all[opt_tr_idx], y[opt_tr_idx], CANONICAL_FEATURES, top_k=15, n_bootstraps=10, random_state=RANDOM_SEED
    )
    best_race_params = optimize_race_xgb_hyperparams(
        X_all[opt_tr_idx][:, sel_opt_idx],
        y[opt_tr_idx],
        recall_target=RECALL_TARGET,
        n_trials=20,
        random_state=RANDOM_SEED,
    )

    model_names = [
        "Default XGBoost",
        "Tuned XGBoost",
        "XGBoost (scale_pos_weight)",
        "XGBoost (OOF Threshold Tuning)",
        "Logistic Regression",
        "Random Forest",
        "LightGBM",
        "CatBoost",
        "RACE-XGB",
    ]

    fold_records: Dict[str, List[Dict[str, float]]] = {m: [] for m in model_names}
    oof_probs_sum: Dict[str, np.ndarray] = {m: np.zeros(len(y), dtype=float) for m in model_names}
    oof_preds_sum: Dict[str, np.ndarray] = {m: np.zeros(len(y), dtype=float) for m in model_names}
    oof_counts = np.zeros(len(y), dtype=float)

    race_abstained_total = 0
    race_total_eval = 0
    race_3way = {
        "true_benign": {"benign": 0, "malignant": 0, "uncertain": 0},
        "true_malignant": {"benign": 0, "malignant": 0, "uncertain": 0},
    }
    race_accepted_y_true: List[int] = []
    race_accepted_y_pred: List[int] = []
    race_all_y_true: List[int] = []
    race_all_probs: List[float] = []
    race_cal_sweep_accum: List[List[Dict[str, Any]]] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(rskf.split(X_all, y)):
        X_tr_full, y_tr = X_all[tr_idx], y[tr_idx]
        X_te_full, y_te = X_all[te_idx], y[te_idx]
        oof_counts[te_idx] += 1.0

        neg_cnt = float(np.sum(y_tr == 0))
        pos_cnt = float(np.sum(y_tr == 1))
        spw = neg_cnt / max(1.0, pos_cnt)

        # 1. Default XGBoost
        m1 = xgb.XGBClassifier(random_state=RANDOM_SEED + fold_idx, eval_metric="logloss", n_jobs=1)
        m1.fit(X_tr_full, y_tr)
        p1 = m1.predict_proba(X_te_full)[:, 1]
        oof_probs_sum["Default XGBoost"][te_idx] += p1
        oof_preds_sum["Default XGBoost"][te_idx] += (p1 >= 0.5).astype(float)
        met1 = compute_binary_metrics(y_te, p1, 0.5)
        met1["abstention_rate"] = 0.0
        fold_records["Default XGBoost"].append(met1)

        # 2. Tuned XGBoost
        m2 = xgb.XGBClassifier(
            n_estimators=int(best_race_params.get("n_estimators", 110)),
            max_depth=int(best_race_params.get("max_depth", 3)),
            learning_rate=float(best_race_params.get("learning_rate", 0.06)),
            subsample=float(best_race_params.get("subsample", 0.85)),
            colsample_bytree=float(best_race_params.get("colsample_bytree", 0.85)),
            min_child_weight=float(best_race_params.get("min_child_weight", 2.0)),
            reg_alpha=float(best_race_params.get("reg_alpha", 0.1)),
            reg_lambda=float(best_race_params.get("reg_lambda", 1.0)),
            random_state=RANDOM_SEED + fold_idx,
            eval_metric="logloss",
            n_jobs=1,
        )
        m2.fit(X_tr_full, y_tr)
        p2 = m2.predict_proba(X_te_full)[:, 1]
        oof_probs_sum["Tuned XGBoost"][te_idx] += p2
        oof_preds_sum["Tuned XGBoost"][te_idx] += (p2 >= 0.5).astype(float)
        met2 = compute_binary_metrics(y_te, p2, 0.5)
        met2["abstention_rate"] = 0.0
        fold_records["Tuned XGBoost"].append(met2)

        # 3. XGBoost (scale_pos_weight)
        m3 = xgb.XGBClassifier(
            n_estimators=int(best_race_params.get("n_estimators", 110)),
            max_depth=int(best_race_params.get("max_depth", 3)),
            learning_rate=float(best_race_params.get("learning_rate", 0.06)),
            subsample=float(best_race_params.get("subsample", 0.85)),
            colsample_bytree=float(best_race_params.get("colsample_bytree", 0.85)),
            scale_pos_weight=spw,
            random_state=RANDOM_SEED + fold_idx,
            eval_metric="logloss",
            n_jobs=1,
        )
        m3.fit(X_tr_full, y_tr)
        p3 = m3.predict_proba(X_te_full)[:, 1]
        oof_probs_sum["XGBoost (scale_pos_weight)"][te_idx] += p3
        oof_preds_sum["XGBoost (scale_pos_weight)"][te_idx] += (p3 >= 0.5).astype(float)
        met3 = compute_binary_metrics(y_te, p3, 0.5)
        met3["abstention_rate"] = 0.0
        fold_records["XGBoost (scale_pos_weight)"].append(met3)

        # 4. XGBoost (OOF Threshold Tuning inside training fold)
        inner_skf = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_SEED + fold_idx)
        itr, iva = next(inner_skf.split(X_tr_full, y_tr))
        m4_inner = xgb.XGBClassifier(
            n_estimators=int(best_race_params.get("n_estimators", 110)),
            max_depth=int(best_race_params.get("max_depth", 3)),
            learning_rate=float(best_race_params.get("learning_rate", 0.06)),
            random_state=RANDOM_SEED + fold_idx,
            eval_metric="logloss",
            n_jobs=1,
        )
        m4_inner.fit(X_tr_full[itr], y_tr[itr])
        p4_val = m4_inner.predict_proba(X_tr_full[iva])[:, 1]
        best_thr4 = 0.5
        best_u4 = -1.0
        for thr in np.linspace(0.15, 0.65, 51):
            yp = (p4_val >= thr).astype(int)
            rec = recall_score(y_tr[iva], yp, zero_division=0)
            spec = compute_specificity(y_tr[iva], yp)
            u = fbeta_score(y_tr[iva], yp, beta=2.0, zero_division=0) + 0.25 * spec - 2.0 * max(0.0, RECALL_TARGET - rec)
            if u > best_u4:
                best_u4 = u
                best_thr4 = float(thr)
        m4_inner.fit(X_tr_full, y_tr)
        p4 = m4_inner.predict_proba(X_te_full)[:, 1]
        oof_probs_sum["XGBoost (OOF Threshold Tuning)"][te_idx] += p4
        oof_preds_sum["XGBoost (OOF Threshold Tuning)"][te_idx] += (p4 >= best_thr4).astype(float)
        met4 = compute_binary_metrics(y_te, p4, best_thr4)
        met4["abstention_rate"] = 0.0
        fold_records["XGBoost (OOF Threshold Tuning)"].append(met4)

        # 5. Logistic Regression
        m5 = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1500, C=1.0, random_state=RANDOM_SEED + fold_idx),
        )
        m5.fit(X_tr_full, y_tr)
        p5 = m5.predict_proba(X_te_full)[:, 1]
        oof_probs_sum["Logistic Regression"][te_idx] += p5
        oof_preds_sum["Logistic Regression"][te_idx] += (p5 >= 0.5).astype(float)
        met5 = compute_binary_metrics(y_te, p5, 0.5)
        met5["abstention_rate"] = 0.0
        fold_records["Logistic Regression"].append(met5)

        # 6. Random Forest
        m6 = RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED + fold_idx, n_jobs=1)
        m6.fit(X_tr_full, y_tr)
        p6 = m6.predict_proba(X_te_full)[:, 1]
        oof_probs_sum["Random Forest"][te_idx] += p6
        oof_preds_sum["Random Forest"][te_idx] += (p6 >= 0.5).astype(float)
        met6 = compute_binary_metrics(y_te, p6, 0.5)
        met6["abstention_rate"] = 0.0
        fold_records["Random Forest"].append(met6)

        # 7. LightGBM
        m7 = LGBMClassifier(
            n_estimators=120,
            learning_rate=0.06,
            num_leaves=15,
            random_state=RANDOM_SEED + fold_idx,
            verbose=-1,
            n_jobs=1,
        )
        m7.fit(X_tr_full, y_tr)
        p7 = m7.predict_proba(X_te_full)[:, 1]
        oof_probs_sum["LightGBM"][te_idx] += p7
        oof_preds_sum["LightGBM"][te_idx] += (p7 >= 0.5).astype(float)
        met7 = compute_binary_metrics(y_te, p7, 0.5)
        met7["abstention_rate"] = 0.0
        fold_records["LightGBM"].append(met7)

        # 8. CatBoost
        m8 = CatBoostClassifier(
            iterations=150,
            depth=4,
            learning_rate=0.06,
            random_seed=RANDOM_SEED + fold_idx,
            verbose=0,
            thread_count=1,
        )
        m8.fit(X_tr_full, y_tr)
        p8 = m8.predict_proba(X_te_full)[:, 1]
        oof_probs_sum["CatBoost"][te_idx] += p8
        oof_preds_sum["CatBoost"][te_idx] += (p8 >= 0.5).astype(float)
        met8 = compute_binary_metrics(y_te, p8, 0.5)
        met8["abstention_rate"] = 0.0
        fold_records["CatBoost"].append(met8)

        # 9. RACE-XGB (Strictly nested inside outer training fold)
        # Split outer train into (fit+val) and (conformal calibration)
        sss_cal = StratifiedShuffleSplit(n_splits=1, test_size=0.22, random_state=RANDOM_SEED + fold_idx)
        fit_val_idx, cal_idx = next(sss_cal.split(X_tr_full, y_tr))
        sss_val = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=RANDOM_SEED + fold_idx)
        fit_sub_idx, val_sub_idx = next(sss_val.split(X_tr_full[fit_val_idx], y_tr[fit_val_idx]))
        fit_idx = fit_val_idx[fit_sub_idx]
        val_idx = fit_val_idx[val_sub_idx]

        # Feature selection inside outer training fold (30 -> 15)
        _, sel_idx_fold, _ = select_features_shap_stability(
            X_tr_full[fit_val_idx],
            y_tr[fit_val_idx],
            CANONICAL_FEATURES,
            top_k=15,
            n_bootstraps=8,
            random_state=RANDOM_SEED + fold_idx,
        )

        booster_fold, _, _ = train_lrc_boost(
            X_tr_full[fit_idx][:, sel_idx_fold],
            y_tr[fit_idx],
            X_tr_full[val_idx][:, sel_idx_fold],
            y_tr[val_idx],
            params=best_race_params,
            recall_target=RECALL_TARGET,
            dual_lr=float(best_race_params.get("dual_lr", 0.8)),
            initial_pos_weight=float(best_race_params.get("initial_pos_weight", 1.5)),
            num_boost_round=int(best_race_params.get("n_estimators", 110)),
            random_state=RANDOM_SEED + fold_idx,
        )

        p_cal = predict_lrc_proba(booster_fold, X_tr_full[cal_idx][:, sel_idx_fold])
        calibrator_fold = MondrianConformalCalibrator.fit(
            y_tr[cal_idx],
            p_cal,
            alpha_benign=ALPHA_BENIGN,
            alpha_malignant=ALPHA_MALIGNANT,
            recall_target=RECALL_TARGET,
        )

        p_race = predict_lrc_proba(booster_fold, X_te_full[:, sel_idx_fold])
        conformal_preds = calibrator_fold.predict_batch(p_race)
        oof_probs_sum["RACE-XGB"][te_idx] += p_race
        oof_preds_sum["RACE-XGB"][te_idx] += (p_race >= calibrator_fold.threshold).astype(float)

        met_race = compute_binary_metrics(y_te, p_race, calibrator_fold.threshold)
        abstained_mask = np.array([c["abstained"] for c in conformal_preds], dtype=bool)
        met_race["abstention_rate"] = float(np.mean(abstained_mask))
        fold_records["RACE-XGB"].append(met_race)

        race_abstained_total += int(np.sum(abstained_mask))
        race_total_eval += len(y_te)
        race_all_y_true.extend(y_te.tolist())
        race_all_probs.extend(p_race.tolist())
        race_cal_sweep_accum.append(calibrator_fold.sweep_coverage_abstention(y_te, p_race))

        for yt, cp in zip(y_te, conformal_preds):
            key_true = "true_malignant" if int(yt) == 1 else "true_benign"
            if cp["abstained"]:
                race_3way[key_true]["uncertain"] += 1
            else:
                pred_cls = cp["conformal_set"][0].lower()
                race_3way[key_true][pred_cls] += 1
                race_accepted_y_true.append(int(yt))
                race_accepted_y_pred.append(1 if pred_cls == "malignant" else 0)

    comparison_models: List[Dict[str, Any]] = []
    roc_curves: Dict[str, List[Dict[str, float]]] = {}
    calibration_curves: Dict[str, List[Dict[str, Any]]] = {}

    for m_name in model_names:
        summary = summarize_fold_metrics(fold_records[m_name])
        avg_probs = oof_probs_sum[m_name] / np.maximum(1.0, oof_counts)
        avg_preds = (oof_preds_sum[m_name] / np.maximum(1.0, oof_counts) >= 0.5).astype(int)
        cm = confusion_matrix(y, avg_preds, labels=[0, 1])
        tn, fp, fn, tp = [int(x) for x in cm.ravel()]
        roc_pts, cal_pts = build_roc_and_calibration(y, avg_probs)
        roc_curves[m_name] = roc_pts
        calibration_curves[m_name] = cal_pts

        comparison_models.append(
            {
                "model": m_name,
                "status": "completed",
                "evaluation_protocol": "Repeated Stratified 5-Fold CV (3 repeats, 15 folds)",
                "metrics": summary,
                "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            }
        )

    # Aggregate coverage vs abstention curve across the 15 folds
    coverage_sweep: List[Dict[str, Any]] = []
    if race_cal_sweep_accum:
        n_alphas = len(race_cal_sweep_accum[0])
        for ai in range(n_alphas):
            alpha_val = race_cal_sweep_accum[0][ai]["alpha"]
            coverage_sweep.append(
                {
                    "alpha": float(alpha_val),
                    "target_coverage": float(1.0 - alpha_val),
                    "empirical_coverage": float(
                        np.mean([f[ai]["empirical_coverage"] for f in race_cal_sweep_accum])
                    ),
                    "abstention_rate": float(
                        np.mean([f[ai]["abstention_rate"] for f in race_cal_sweep_accum])
                    ),
                    "accepted_accuracy": float(
                        np.mean([f[ai]["accepted_accuracy"] for f in race_cal_sweep_accum])
                    ),
                }
            )

    # Selective metrics on non-abstained RACE-XGB cases
    y_acc_t = np.array(race_accepted_y_true, dtype=int)
    y_acc_p = np.array(race_accepted_y_pred, dtype=int)
    selective_metrics = {
        "accepted_samples": int(len(y_acc_t)),
        "total_eval_samples": int(race_total_eval),
        "abstention_rate": float(race_abstained_total / max(1, race_total_eval)),
        "accepted_accuracy": float(accuracy_score(y_acc_t, y_acc_p)) if len(y_acc_t) else 0.0,
        "accepted_recall": float(recall_score(y_acc_t, y_acc_p, zero_division=0)) if len(y_acc_t) else 0.0,
        "accepted_specificity": float(compute_specificity(y_acc_t, y_acc_p)) if len(y_acc_t) else 0.0,
    }

    race_entry = next(c for c in comparison_models if c["model"] == "RACE-XGB")

    metrics_payload = {
        "model_version": MODEL_VERSION,
        "evaluation_protocol": "Repeated Stratified 5-Fold Cross-Validation (3 repeats = 15 folds)",
        "recall_target": RECALL_TARGET,
        "alpha_benign": ALPHA_BENIGN,
        "alpha_malignant": ALPHA_MALIGNANT,
        "best_hyperparameters": best_race_params,
        "race_xgb_summary": race_entry,
        "race_xgb_selective": selective_metrics,
        "race_xgb_3way_confusion": race_3way,
        "comparison": comparison_models,
        "roc_curves": roc_curves,
        "calibration_curves": calibration_curves,
        "coverage_abstention_sweep": coverage_sweep,
    }

    return metrics_payload, best_race_params


def train_and_export() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    trained_at = datetime.now(timezone.utc).isoformat()

    print("1/5 Loading canonical WDBC dataset...")
    df, y, case_ids = load_canonical_wdbc()
    X_all = df.to_numpy(dtype=float)

    print("2/5 Computing dataset statistics, distributions, and correlation matrix...")
    dataset_insights = build_dataset_insights(df, y)

    print("3/5 Running Repeated Stratified 5-Fold x 3 CV across 9 models...")
    metrics_payload, best_race_params = run_cv_evaluation(X_all, y)

    print("4/5 Training production RACE-XGB pipeline (SHAP selection + LRC-Boost + Mondrian + Leaf-Proximity)...")
    # Split into fit (68%), val (14%), calibration (18%)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=RANDOM_SEED)
    trainval_idx, cal_idx = next(sss1.split(X_all, y))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.17, random_state=RANDOM_SEED)
    fit_sub, val_sub = next(sss2.split(X_all[trainval_idx], y[trainval_idx]))
    fit_idx = trainval_idx[fit_sub]
    val_idx = trainval_idx[val_sub]

    selected_features, selected_indices, stability_report = select_features_shap_stability(
        X_all[trainval_idx],
        y[trainval_idx],
        CANONICAL_FEATURES,
        top_k=15,
        n_bootstraps=15,
        random_state=RANDOM_SEED,
    )

    booster, training_history, final_pos_weight = train_lrc_boost(
        X_all[fit_idx][:, selected_indices],
        y[fit_idx],
        X_all[val_idx][:, selected_indices],
        y[val_idx],
        params=best_race_params,
        recall_target=RECALL_TARGET,
        dual_lr=float(best_race_params.get("dual_lr", 0.8)),
        initial_pos_weight=float(best_race_params.get("initial_pos_weight", 1.5)),
        num_boost_round=int(best_race_params.get("n_estimators", 110)),
        random_state=RANDOM_SEED,
    )

    p_cal = predict_lrc_proba(booster, X_all[cal_idx][:, selected_indices])
    calibrator = MondrianConformalCalibrator.fit(
        y[cal_idx],
        p_cal,
        alpha_benign=ALPHA_BENIGN,
        alpha_malignant=ALPHA_MALIGNANT,
        recall_target=RECALL_TARGET,
    )

    # Build Leaf-Proximity Reference Index on full labeled dataset
    p_all = predict_lrc_proba(booster, X_all[:, selected_indices])
    leaf_index = LeafProximityIndex.build(
        booster=booster,
        X_selected=X_all[:, selected_indices],
        y=y,
        probs=p_all,
        case_ids=case_ids,
        selected_features=selected_features,
    )

    print("5/5 Computing global & sample SHAP explanations and exporting artifacts...")
    explainer = shap.TreeExplainer(booster)
    X_sel_all = X_all[:, selected_indices]
    shap_all = np.asarray(explainer.shap_values(X_sel_all))

    global_importance = []
    for i, feat in enumerate(selected_features):
        vals = shap_all[:, i]
        stab_entry = next(r for r in stability_report if r["feature"] == feat)
        global_importance.append(
            {
                "feature": feat,
                "mean_abs_shap": float(np.mean(np.abs(vals))),
                "mean_shap": float(np.mean(vals)),
                "stability_score": stab_entry["stability_score"],
                "selection_frequency": stab_entry["selection_frequency"],
                "mean_rank": stab_entry["mean_rank"],
                "std_importance": stab_entry["std_importance"],
            }
        )
    global_importance.sort(key=lambda x: x["mean_abs_shap"], reverse=True)

    # Representative beeswarm points (120 stratified samples for fast interactive Plotly rendering)
    sss_bee = StratifiedShuffleSplit(n_splits=1, test_size=120, random_state=RANDOM_SEED)
    _, bee_idx = next(sss_bee.split(X_all, y))
    beeswarm_points: List[Dict[str, Any]] = []
    for fi, feat in enumerate(selected_features):
        f_vals = X_sel_all[bee_idx, fi]
        f_min, f_max = float(np.min(f_vals)), float(np.max(f_vals))
        denom = (f_max - f_min) if (f_max - f_min) > 1e-9 else 1.0
        for row_pos, idx in enumerate(bee_idx):
            beeswarm_points.append(
                {
                    "feature": feat,
                    "case_id": case_ids[idx],
                    "true_label": "Malignant" if int(y[idx]) == 1 else "Benign",
                    "shap_value": float(shap_all[idx, fi]),
                    "feature_value": float(X_sel_all[idx, fi]),
                    "normalized_value": float((X_sel_all[idx, fi] - f_min) / denom),
                }
            )

    # Identify real sample cases from calibration/validation cohorts (Benign, Malignant, Uncertain)
    conformal_all = calibrator.predict_batch(p_all)
    eval_pool = np.concatenate([cal_idx, val_idx])
    benign_candidates = [i for i in eval_pool if conformal_all[i]["decision"] == "BENIGN" and y[i] == 0]
    mal_candidates = [i for i in eval_pool if conformal_all[i]["decision"] == "MALIGNANT" and y[i] == 1]
    unc_candidates = [i for i in range(len(y)) if conformal_all[i]["abstained"]]

    # Pick up to 3 benign, 3 malignant, 3 uncertain real samples
    sample_indices: List[int] = []
    sample_indices.extend(benign_candidates[:2])
    sample_indices.extend(mal_candidates[:2])
    sample_indices.extend(unc_candidates[:3])
    if len(sample_indices) < 6:
        # Add borderline samples nearest threshold
        borderline = np.argsort(np.abs(p_all - calibrator.threshold))
        for b_idx in borderline:
            if int(b_idx) not in sample_indices:
                sample_indices.append(int(b_idx))
            if len(sample_indices) >= 7:
                break

    sample_cases_full: List[Dict[str, Any]] = []
    sample_explanations: List[Dict[str, Any]] = []
    for s_idx in sample_indices:
        conf_res = conformal_all[s_idx]
        shap_exp = explain_sample_shap(booster, X_sel_all[s_idx], selected_features)
        neighbors = leaf_index.query(booster, X_sel_all[s_idx], top_k=5)
        feat_dict = {feat: float(X_all[s_idx, fi]) for fi, feat in enumerate(CANONICAL_FEATURES)}

        sample_cases_full.append(
            {
                "case_id": case_ids[s_idx],
                "true_label": "Malignant" if int(y[s_idx]) == 1 else "Benign",
                "predicted_class": conf_res["decision"],
                "malignant_probability": float(p_all[s_idx]),
                "features": feat_dict,
            }
        )
        sample_explanations.append(
            {
                "case_id": case_ids[s_idx],
                "true_label": "Malignant" if int(y[s_idx]) == 1 else "Benign",
                "predicted_class": conf_res["decision"],
                "abstained": conf_res["abstained"],
                "conformal_set": conf_res["conformal_set"],
                "malignant_probability": float(p_all[s_idx]),
                "threshold": calibrator.threshold,
                "shap": shap_exp,
                "similar_cases": neighbors,
            }
        )

    # Save artifacts
    booster_path = ARTIFACTS_DIR / "race_xgb_booster.json"
    booster.save_model(str(booster_path))

    bundle = {
        "model_version": MODEL_VERSION,
        "trained_at": trained_at,
        "random_seed": RANDOM_SEED,
        "recall_target": RECALL_TARGET,
        "final_pos_weight": final_pos_weight,
        "canonical_features": CANONICAL_FEATURES,
        "selected_features": selected_features,
        "selected_indices": selected_indices,
        "best_hyperparameters": best_race_params,
        "calibrator": calibrator,
        "leaf_index": leaf_index,
    }
    joblib.dump(bundle, ARTIFACTS_DIR / "model_bundle.joblib")

    runtime_bundle = {
        "model_version": MODEL_VERSION,
        "trained_at": trained_at,
        "random_seed": RANDOM_SEED,
        "recall_target": RECALL_TARGET,
        "canonical_features": CANONICAL_FEATURES,
        "selected_features": selected_features,
        "selected_indices": [int(i) for i in selected_indices],
        "calibrator": {
            "scores_benign": [float(x) for x in calibrator.scores_benign],
            "scores_malignant": [float(x) for x in calibrator.scores_malignant],
            "alpha_benign": float(calibrator.alpha_benign),
            "alpha_malignant": float(calibrator.alpha_malignant),
            "threshold": float(calibrator.threshold),
        },
        "leaf_index": {
            "ref_leaves": [[int(v) for v in row] for row in leaf_index.ref_leaves],
            "ref_ids": list(leaf_index.ref_ids),
            "ref_labels": [int(x) for x in leaf_index.ref_labels],
            "ref_probs": [float(x) for x in leaf_index.ref_probs],
            "ref_X_selected": [[float(v) for v in row] for row in leaf_index.ref_X_selected],
            "selected_features": list(leaf_index.selected_features),
        },
    }
    with open(ARTIFACTS_DIR / "runtime_bundle.json", "w", encoding="utf-8") as f:
        json.dump(runtime_bundle, f)

    metrics_payload["trained_at"] = trained_at
    metrics_payload["random_seed"] = RANDOM_SEED
    metrics_payload["final_pos_weight"] = final_pos_weight
    metrics_payload["selected_features"] = selected_features
    metrics_payload["training_history"] = training_history
    metrics_payload["conformal_quantiles"] = {
        "q_benign": calibrator.quantile_thresholds()[0],
        "q_malignant": calibrator.quantile_thresholds()[1],
        "threshold": calibrator.threshold,
        "calibration_size": int(len(cal_idx)),
    }

    with open(ARTIFACTS_DIR / "metrics_report.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    dataset_insights["sample_cases"] = sample_cases_full
    dataset_insights["selected_features"] = selected_features
    dataset_insights["feature_selection_report"] = stability_report
    with open(ARTIFACTS_DIR / "dataset_insights.json", "w", encoding="utf-8") as f:
        json.dump(dataset_insights, f, indent=2)

    explainability_payload = {
        "model_version": MODEL_VERSION,
        "trained_at": trained_at,
        "selected_features": selected_features,
        "stability_report": stability_report,
        "global_importance": global_importance,
        "beeswarm_points": beeswarm_points,
        "sample_explanations": sample_explanations,
    }
    with open(ARTIFACTS_DIR / "explainability.json", "w", encoding="utf-8") as f:
        json.dump(explainability_payload, f, indent=2)

    print(f"Training complete! Artifacts exported to {ARTIFACTS_DIR}")
    print(
        f"RACE-XGB CV Recall: {metrics_payload['race_xgb_summary']['metrics']['recall']['mean']:.4f}, "
        f"ROC-AUC: {metrics_payload['race_xgb_summary']['metrics']['roc_auc']['mean']:.4f}, "
        f"Abstention rate: {metrics_payload['race_xgb_selective']['abstention_rate']:.4f}"
    )


if __name__ == "__main__":
    train_and_export()
