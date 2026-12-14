"""RACE-XGB framework: SHAP-stability selection, Optuna tuning, LRC-Boost, Mondrian conformal prediction, leaf-proximity, and SHAP explainability."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import optuna
import shap
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

optuna.logging.set_verbosity(optuna.logging.WARNING)


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable logistic sigmoid conversion from raw XGBoost margins."""
    z_clipped = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def compute_specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, _, _ = cm.ravel()
    denom = tn + fp
    return float(tn / denom) if denom > 0 else 0.0


def compute_binary_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2_score": float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def select_features_shap_stability(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    top_k: int = 15,
    n_bootstraps: int = 15,
    random_state: int = 42,
) -> Tuple[List[str], List[int], List[Dict[str, Any]]]:
    """
    Component A: SHAP-Stability Feature Selection.
    Runs stratified bootstrap resamples, computes TreeExplainer SHAP values on OOB samples,
    and ranks features by importance magnitude and bootstrap stability.
    """
    rng = np.random.default_rng(random_state)
    n_samples, n_features = X.shape

    imp_matrix = np.zeros((n_bootstraps, n_features), dtype=float)
    rank_matrix = np.zeros((n_bootstraps, n_features), dtype=float)
    top_k_hits = np.zeros(n_features, dtype=float)

    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]

    for b in range(n_bootstraps):
        boot_pos = rng.choice(idx_pos, size=len(idx_pos), replace=True)
        boot_neg = rng.choice(idx_neg, size=len(idx_neg), replace=True)
        boot_idx = np.concatenate([boot_pos, boot_neg])

        in_bag = np.zeros(n_samples, dtype=bool)
        in_bag[boot_idx] = True
        oob_idx = np.where(~in_bag)[0]
        if len(oob_idx) < 20:
            oob_idx = np.arange(n_samples)

        clf = xgb.XGBClassifier(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state + b,
            eval_metric="logloss",
            n_jobs=1,
        )
        clf.fit(X[boot_idx], y[boot_idx])

        explainer = shap.TreeExplainer(clf)
        shap_vals = np.asarray(explainer.shap_values(X[oob_idx]))
        if shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]

        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        total = float(np.sum(mean_abs))
        norm_imp = mean_abs / total if total > 0 else mean_abs
        imp_matrix[b] = norm_imp

        order = np.argsort(-norm_imp)
        ranks = np.empty(n_features, dtype=float)
        ranks[order] = np.arange(1, n_features + 1)
        rank_matrix[b] = ranks
        top_k_hits[order[:top_k]] += 1.0

    mean_imp = np.mean(imp_matrix, axis=0)
    std_imp = np.std(imp_matrix, axis=0)
    mean_rank = np.mean(rank_matrix, axis=0)
    std_rank = np.std(rank_matrix, axis=0)
    sel_freq = top_k_hits / float(n_bootstraps)

    # Combined stability-weighted score
    cv_penalty = std_imp / (mean_imp + 1e-6)
    stability_score = (mean_imp * sel_freq) / (1.0 + 0.5 * cv_penalty)

    sorted_indices = np.argsort(-stability_score)
    selected_indices = sorted_indices[:top_k].tolist()
    selected_names = [feature_names[i] for i in selected_indices]

    report: List[Dict[str, Any]] = []
    for rank_pos, idx in enumerate(sorted_indices, start=1):
        report.append(
            {
                "feature": feature_names[idx],
                "rank": rank_pos,
                "selected": idx in selected_indices,
                "mean_importance": float(mean_imp[idx]),
                "std_importance": float(std_imp[idx]),
                "mean_rank": float(mean_rank[idx]),
                "std_rank": float(std_rank[idx]),
                "selection_frequency": float(sel_freq[idx]),
                "stability_score": float(stability_score[idx]),
                "bootstrap_importances": [float(v) for v in imp_matrix[:, idx]],
            }
        )

    return selected_names, selected_indices, report


class LRCBoostCallback(xgb.callback.TrainingCallback):
    """Dual-update recall-constrained training callback for XGBoost."""

    def __init__(
        self,
        dtrain: xgb.DMatrix,
        dval: xgb.DMatrix,
        y_train: np.ndarray,
        y_val: np.ndarray,
        state: Dict[str, float],
        recall_target: float = 0.98,
        dual_lr: float = 0.8,
        threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.dtrain = dtrain
        self.dval = dval
        self.y_train = y_train
        self.y_val = y_val
        self.state = state
        self.recall_target = recall_target
        self.dual_lr = dual_lr
        self.threshold = threshold
        self.history: List[Dict[str, Any]] = []

    def after_iteration(
        self, model: xgb.Booster, epoch: int, evals_log: Dict[str, Any]
    ) -> bool:
        train_margins = model.predict(self.dtrain, output_margin=True)
        val_margins = model.predict(self.dval, output_margin=True)

        p_train = np.clip(sigmoid(train_margins), 1e-7, 1.0 - 1e-7)
        p_val = np.clip(sigmoid(val_margins), 1e-7, 1.0 - 1e-7)

        w_pos = self.state["pos_weight"]
        w_train = np.where(self.y_train == 1.0, w_pos, 1.0)
        w_val = np.where(self.y_val == 1.0, w_pos, 1.0)

        train_loss = float(
            np.mean(
                -w_train
                * (
                    self.y_train * np.log(p_train)
                    + (1.0 - self.y_train) * np.log(1.0 - p_train)
                )
            )
        )
        val_loss = float(
            np.mean(
                -w_val
                * (
                    self.y_val * np.log(p_val)
                    + (1.0 - self.y_val) * np.log(1.0 - p_val)
                )
            )
        )

        val_pred = (p_val >= self.threshold).astype(int)
        val_recall = float(recall_score(self.y_val, val_pred, zero_division=0))
        val_spec = compute_specificity(self.y_val, val_pred)

        self.history.append(
            {
                "round": int(epoch + 1),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_recall": val_recall,
                "val_specificity": val_spec,
                "pos_weight": float(w_pos),
                "dual_lambda": float(self.state["dual_lambda"]),
            }
        )

        # Dual ascent update on malignant weight multiplier
        gap = self.recall_target - val_recall
        new_lambda = float(
            np.clip(self.state["dual_lambda"] + self.dual_lr * gap, 0.0, 20.0)
        )
        self.state["dual_lambda"] = new_lambda
        self.state["pos_weight"] = 1.0 + new_lambda
        return False


def train_lrc_boost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: Dict[str, Any],
    recall_target: float = 0.98,
    dual_lr: float = 0.8,
    initial_pos_weight: float = 1.5,
    num_boost_round: int = 120,
    random_state: int = 42,
) -> Tuple[xgb.Booster, List[Dict[str, Any]], float]:
    """
    Component C: LRC-Boost recall-constrained training with custom weighted log-loss
    and dual-updated malignant-class weight.
    """
    y_tr = y_train.astype(float)
    y_va = y_val.astype(float)
    dtrain = xgb.DMatrix(X_train, label=y_tr)
    dval = xgb.DMatrix(X_val, label=y_va)

    state: Dict[str, float] = {
        "pos_weight": float(initial_pos_weight),
        "dual_lambda": max(0.0, float(initial_pos_weight) - 1.0),
    }

    def lrc_objective(
        preds: np.ndarray, dmatrix: xgb.DMatrix
    ) -> Tuple[np.ndarray, np.ndarray]:
        labels = dmatrix.get_label()
        p = sigmoid(preds)
        weights = np.where(labels == 1.0, state["pos_weight"], 1.0)
        grad = weights * (p - labels)
        hess = np.maximum(weights * p * (1.0 - p), 1e-6)
        return grad, hess

    xgb_params = {
        "max_depth": int(params.get("max_depth", 3)),
        "eta": float(params.get("learning_rate", 0.06)),
        "subsample": float(params.get("subsample", 0.85)),
        "colsample_bytree": float(params.get("colsample_bytree", 0.85)),
        "min_child_weight": float(params.get("min_child_weight", 2.0)),
        "alpha": float(params.get("reg_alpha", 0.1)),
        "lambda": float(params.get("reg_lambda", 1.0)),
        "base_score": 0.5,
        "seed": int(random_state),
        "nthread": 1,
        "disable_default_eval_metric": 1,
    }

    callback = LRCBoostCallback(
        dtrain=dtrain,
        dval=dval,
        y_train=y_tr,
        y_val=y_va,
        state=state,
        recall_target=recall_target,
        dual_lr=dual_lr,
    )

    booster = xgb.train(
        params=xgb_params,
        dtrain=dtrain,
        num_boost_round=int(num_boost_round),
        obj=lrc_objective,
        callbacks=[callback],
        verbose_eval=False,
    )

    return booster, callback.history, float(state["pos_weight"])


def predict_lrc_proba(booster: xgb.Booster, X: np.ndarray) -> np.ndarray:
    """Predict malignant probabilities from raw margins of custom-objective booster."""
    dmat = xgb.DMatrix(X)
    raw_margins = booster.predict(dmat, output_margin=True)
    return np.asarray(sigmoid(raw_margins), dtype=float)


def optimize_race_xgb_hyperparams(
    X_train: np.ndarray,
    y_train: np.ndarray,
    recall_target: float = 0.98,
    n_trials: int = 25,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Component B: Joint Bayesian optimization of XGBoost and LRC-Boost parameters via Optuna.
    """
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 6.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 2.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.2, 5.0, log=True),
        }
        num_rounds = trial.suggest_int("n_estimators", 70, 160)
        dual_lr = trial.suggest_float("dual_lr", 0.2, 2.0)
        initial_pos_weight = trial.suggest_float("initial_pos_weight", 1.0, 3.0)

        oof_probs = np.zeros(len(y_train), dtype=float)
        for tr_idx, va_idx in skf.split(X_train, y_train):
            booster, _, _ = train_lrc_boost(
                X_train[tr_idx],
                y_train[tr_idx],
                X_train[va_idx],
                y_train[va_idx],
                params=params,
                recall_target=recall_target,
                dual_lr=dual_lr,
                initial_pos_weight=initial_pos_weight,
                num_boost_round=num_rounds,
                random_state=random_state,
            )
            oof_probs[va_idx] = predict_lrc_proba(booster, X_train[va_idx])

        metrics = compute_binary_metrics(y_train, oof_probs, threshold=0.5)
        recall_gap = max(0.0, recall_target - metrics["recall"])
        return (
            metrics["f2_score"]
            + 0.35 * metrics["specificity"]
            + 0.2 * metrics["roc_auc"]
            - 2.5 * recall_gap
        )

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params)


@dataclass
class MondrianConformalCalibrator:
    """
    Component D: Class-conditional (Mondrian) Conformal Predictor for uncertainty-aware abstention.
    Nonconformity score:
      - Benign (0): p_malignant
      - Malignant (1): 1 - p_malignant
    """

    scores_benign: np.ndarray
    scores_malignant: np.ndarray
    alpha_benign: float = 0.05
    alpha_malignant: float = 0.03
    threshold: float = 0.5

    @classmethod
    def fit(
        cls,
        y_cal: np.ndarray,
        p_cal: np.ndarray,
        alpha_benign: float = 0.05,
        alpha_malignant: float = 0.03,
        recall_target: float = 0.98,
    ) -> "MondrianConformalCalibrator":
        scores_0 = np.sort(p_cal[y_cal == 0])
        scores_1 = np.sort(1.0 - p_cal[y_cal == 1])

        # Calibrate operating decision threshold on calibration set to satisfy recall target
        best_thr = 0.5
        best_score = -1.0
        for thr in np.linspace(0.25, 0.65, 81):
            y_pred = (p_cal >= thr).astype(int)
            rec = recall_score(y_cal, y_pred, zero_division=0)
            spec = compute_specificity(y_cal, y_pred)
            f2 = fbeta_score(y_cal, y_pred, beta=2.0, zero_division=0)
            utility = f2 + 0.3 * spec - (2.0 * max(0.0, recall_target - rec))
            if utility > best_score:
                best_score = utility
                best_thr = float(thr)

        return cls(
            scores_benign=scores_0,
            scores_malignant=scores_1,
            alpha_benign=alpha_benign,
            alpha_malignant=alpha_malignant,
            threshold=best_thr,
        )

    def quantile_thresholds(
        self, alpha_b: Optional[float] = None, alpha_m: Optional[float] = None
    ) -> Tuple[float, float]:
        ab = self.alpha_benign if alpha_b is None else alpha_b
        am = self.alpha_malignant if alpha_m is None else alpha_m

        n0 = len(self.scores_benign)
        n1 = len(self.scores_malignant)

        q0_level = min(1.0, math.ceil((n0 + 1) * (1.0 - ab)) / max(1, n0))
        q1_level = min(1.0, math.ceil((n1 + 1) * (1.0 - am)) / max(1, n1))

        q0 = float(np.quantile(self.scores_benign, q0_level, method="higher"))
        q1 = float(np.quantile(self.scores_malignant, q1_level, method="higher"))
        return q0, q1

    def p_values(self, p_malignant: float) -> Tuple[float, float]:
        n0 = len(self.scores_benign)
        n1 = len(self.scores_malignant)
        p_b = float((np.sum(self.scores_benign >= p_malignant) + 1) / (n0 + 1))
        p_m = float((np.sum(self.scores_malignant >= (1.0 - p_malignant)) + 1) / (n1 + 1))
        return p_b, p_m

    def predict_one(
        self,
        p_malignant: float,
        alpha_b: Optional[float] = None,
        alpha_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        ab = self.alpha_benign if alpha_b is None else alpha_b
        am = self.alpha_malignant if alpha_m is None else alpha_m

        p_b, p_m = self.p_values(p_malignant)
        conformal_set: List[str] = []
        if p_b > ab:
            conformal_set.append("Benign")
        if p_m > am:
            conformal_set.append("Malignant")

        if conformal_set == ["Benign"]:
            decision = "BENIGN"
            abstained = False
            reason = "Singleton Benign conformal set within Mondrian significance bound."
        elif conformal_set == ["Malignant"]:
            decision = "MALIGNANT"
            abstained = False
            reason = "Singleton Malignant conformal set within Mondrian significance bound."
        elif len(conformal_set) == 2:
            decision = "UNCERTAIN — REFER FOR REVIEW"
            abstained = True
            reason = (
                "Both Benign and Malignant remain plausible at the calibrated conformal "
                "significance level; abstaining for specialist review."
            )
        else:
            decision = "UNCERTAIN — REFER FOR REVIEW"
            abstained = True
            reason = (
                "Empty conformal prediction set (borderline / out-of-distribution "
                "nonconformity profile); abstaining for specialist review."
            )

        return {
            "decision": decision,
            "conformal_set": conformal_set,
            "abstained": abstained,
            "abstention_reason": reason,
            "p_value_benign": p_b,
            "p_value_malignant": p_m,
            "alpha_benign": ab,
            "alpha_malignant": am,
            "threshold": self.threshold,
        }

    def predict_batch(
        self,
        probs: np.ndarray,
        alpha_b: Optional[float] = None,
        alpha_m: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        return [self.predict_one(float(p), alpha_b=alpha_b, alpha_m=alpha_m) for p in probs]

    def sweep_coverage_abstention(
        self, y_true: np.ndarray, probs: np.ndarray
    ) -> List[Dict[str, Any]]:
        alphas = [0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20]
        rows: List[Dict[str, Any]] = []
        for alpha in alphas:
            preds = self.predict_batch(probs, alpha_b=alpha, alpha_m=alpha)
            covered = 0
            abstained = 0
            accepted_correct = 0
            accepted_total = 0
            for yt, res in zip(y_true, preds):
                true_name = "Malignant" if int(yt) == 1 else "Benign"
                cset = res["conformal_set"]
                if true_name in cset:
                    covered += 1
                if res["abstained"]:
                    abstained += 1
                else:
                    accepted_total += 1
                    if cset[0] == true_name:
                        accepted_correct += 1
            n = len(y_true)
            rows.append(
                {
                    "alpha": float(alpha),
                    "target_coverage": float(1.0 - alpha),
                    "empirical_coverage": float(covered / n),
                    "abstention_rate": float(abstained / n),
                    "accepted_accuracy": float(accepted_correct / accepted_total)
                    if accepted_total > 0
                    else 1.0,
                    "accepted_count": int(accepted_total),
                }
            )
        return rows


class LeafProximityIndex:
    """
    Component E: XGBoost terminal leaf-proximity engine for similar-case second opinion.
    """

    def __init__(
        self,
        ref_leaves: np.ndarray,
        ref_ids: List[str],
        ref_labels: np.ndarray,
        ref_probs: np.ndarray,
        ref_X_selected: np.ndarray,
        selected_features: List[str],
    ) -> None:
        self.ref_leaves = ref_leaves
        self.ref_ids = ref_ids
        self.ref_labels = ref_labels
        self.ref_probs = ref_probs
        self.ref_X_selected = ref_X_selected
        self.selected_features = selected_features

    @classmethod
    def build(
        cls,
        booster: xgb.Booster,
        X_selected: np.ndarray,
        y: np.ndarray,
        probs: np.ndarray,
        case_ids: List[str],
        selected_features: List[str],
    ) -> "LeafProximityIndex":
        dmat = xgb.DMatrix(X_selected)
        leaves = booster.predict(dmat, pred_leaf=True)
        return cls(
            ref_leaves=leaves,
            ref_ids=case_ids,
            ref_labels=y.astype(int),
            ref_probs=probs.astype(float),
            ref_X_selected=X_selected.astype(float),
            selected_features=selected_features,
        )

    def query(
        self, booster: xgb.Booster, x_selected: np.ndarray, top_k: int = 5
    ) -> List[Dict[str, Any]]:
        dmat = xgb.DMatrix(x_selected.reshape(1, -1))
        q_leaves = booster.predict(dmat, pred_leaf=True)[0]
        proximities = np.mean(self.ref_leaves == q_leaves, axis=1)
        top_idx = np.argsort(-proximities)[:top_k]

        neighbors: List[Dict[str, Any]] = []
        for idx in top_idx:
            # Find top 3 closest relative features for interpretability
            diffs = np.abs(self.ref_X_selected[idx] - x_selected) / (
                np.abs(self.ref_X_selected[idx]) + 1e-6
            )
            closest_feat_idx = np.argsort(diffs)[:3]
            matching_features = [
                {
                    "feature": self.selected_features[fi],
                    "query_value": float(x_selected[fi]),
                    "case_value": float(self.ref_X_selected[idx, fi]),
                }
                for fi in closest_feat_idx
            ]
            neighbors.append(
                {
                    "case_id": self.ref_ids[idx],
                    "true_label": "Malignant" if int(self.ref_labels[idx]) == 1 else "Benign",
                    "leaf_similarity": float(proximities[idx]),
                    "model_probability": float(self.ref_probs[idx]),
                    "matching_features": matching_features,
                }
            )
        return neighbors


def explain_sample_shap(
    booster: xgb.Booster,
    x_selected: np.ndarray,
    selected_features: List[str],
) -> Dict[str, Any]:
    """
    Component F: Exact TreeExplainer SHAP attribution on raw margins + additive probability projection.
    """
    explainer = shap.TreeExplainer(booster)
    x_2d = x_selected.reshape(1, -1)
    shap_vals = np.asarray(explainer.shap_values(x_2d))[0]
    base_margin = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    raw_margin = float(booster.predict(xgb.DMatrix(x_2d), output_margin=True)[0])

    base_prob = float(sigmoid(base_margin))
    pred_prob = float(sigmoid(raw_margin))

    total_shap_margin = float(np.sum(shap_vals))
    delta_prob = pred_prob - base_prob

    contributions: List[Dict[str, Any]] = []
    for i, feat in enumerate(selected_features):
        s_margin = float(shap_vals[i])
        if abs(total_shap_margin) > 1e-9:
            s_prob = float(delta_prob * (s_margin / total_shap_margin))
        else:
            s_prob = 0.0
        contributions.append(
            {
                "feature": feat,
                "feature_value": float(x_selected[i]),
                "shap_margin": s_margin,
                "shap_probability": s_prob,
                "direction": "malignant" if s_margin >= 0 else "benign",
                "abs_shap": abs(s_margin),
            }
        )

    contributions_sorted = sorted(
        contributions, key=lambda c: c["abs_shap"], reverse=True
    )

    return {
        "base_margin": base_margin,
        "raw_margin": raw_margin,
        "base_probability": base_prob,
        "predicted_probability": pred_prob,
        "contributions": contributions_sorted,
        "pushing_malignant": [
            c for c in contributions_sorted if c["shap_margin"] > 0
        ],
        "pushing_benign": [
            c for c in contributions_sorted if c["shap_margin"] < 0
        ],
    }
