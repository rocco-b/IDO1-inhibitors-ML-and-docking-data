# ============================================================
# A Reproducible Hierarchical Virtual Screening Framework Integrating Scaffold-Aware Machine Learning, Ensemble Docking, and Molecular Dynamics: Application to IDO1
# Authors: Elisabetta Grazia Tomarchio, Rocco Buccheri, Antonio Rescifina 
# XGBoost QSAR 
# ============================================================

import matplotlib
matplotlib.use("Agg")

import os
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from collections import Counter
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    roc_curve, auc, precision_recall_curve,
    brier_score_loss
)

# ===============================
# Config
# ===============================
RANDOM_SEED = 42
CV_OUTER = 5
CV_INNER = 3
N_BOOTSTRAP = 1000
MAX_SHAP_SAMPLES = 500
TOP_FEATURES = 20

TRAIN_CSV = "train_scaffold.csv"
TEST_CSV = "test_scaffold.csv"

LABEL_COL = "label"
SMILES_COL = "canonical_smiles"
PCHEMBL_COL = "pChEMBL Value"

OUTPUT_DIR = "XGB_results"
MODEL_DIR = f"{OUTPUT_DIR}/models"
PRED_DIR = f"{OUTPUT_DIR}/predictions"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)

PARAM_GRID = {
    "max_depth": [4, 5, 6],
    "learning_rate": [0.05, 0.07, 0.1],
    "n_estimators": [300, 500, 800, 1000],
    "subsample": [0.6, 0.7, 0.8],
    "colsample_bytree": [0.6, 0.7, 0.8]
}

# ===============================
# Metrics
# ===============================
def compute_all_metrics(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "Brier": brier_score_loss(y_true, y_prob)
    }

# ===============================
# Plot utilities
# ===============================
def plot_roc_curves(y_true_dict, y_prob_dict):
    plt.figure(figsize=(8,6))
    for b in y_true_dict:
        fpr, tpr, _ = roc_curve(y_true_dict[b], y_prob_dict[b])
        plt.plot(fpr, tpr, label=f"{b} (AUC={auc(fpr,tpr):.3f})")
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.legend(); plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/ROC_Comparison.png", dpi=300)
    plt.close()

def plot_pr_curves(y_true_dict, y_prob_dict):
    plt.figure(figsize=(8,6))
    for b in y_true_dict:
        p, r, _ = precision_recall_curve(y_true_dict[b], y_prob_dict[b])
        plt.plot(r, p, label=b)
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.legend(); plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/PR_Comparison.png", dpi=300)
    plt.close()

def plot_nested_cv_metrics(stats, block):
    keys = list(stats.keys())
    means = [stats[k]["mean"] for k in keys]
    stds = [stats[k]["std"] for k in keys]
    plt.figure(figsize=(10,6))
    plt.bar(keys, means, yerr=stds, capsize=5)
    plt.ylim(0,1.05)
    plt.title(f"Nested CV Metrics – {block}")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/NestedCV_{block}.png", dpi=300)
    plt.close()

def plot_test_metrics_bar(test_ci, block):
    keys = list(test_ci.keys())
    vals = [test_ci[k]["value"] for k in keys]
    err = np.array([
        [vals[i] - test_ci[keys[i]]["95CI"][0] for i in range(len(keys))],
        [test_ci[keys[i]]["95CI"][1] - vals[i] for i in range(len(keys))]
    ])
    plt.figure(figsize=(10,6))
    plt.bar(keys, vals, yerr=err, capsize=5)
    plt.ylim(0,1.05)
    plt.title(f"Test Metrics (95% CI) – {block}")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/TestMetrics_{block}.png", dpi=300)
    plt.close()

def plot_combined_metric_bar(all_metrics, metric):
    blocks = list(all_metrics.keys())
    vals = [all_metrics[b][metric]["value"] for b in blocks]
    err = np.array([
        [vals[i] - all_metrics[blocks[i]][metric]["95CI"][0] for i in range(len(blocks))],
        [all_metrics[blocks[i]][metric]["95CI"][1] - vals[i] for i in range(len(blocks))]
    ])
    plt.figure(figsize=(8,6))
    plt.bar(blocks, vals, yerr=err, capsize=5)
    plt.ylim(0,1.05)
    plt.title(f"Test {metric} Comparison")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Comparison_{metric}.png", dpi=300)
    plt.close()

def plot_feature_importance(booster, block):
    imp = booster.get_score(importance_type="gain")
    if not imp:
        return
    df = pd.DataFrame(imp.items(), columns=["Feature","Gain"]).sort_values("Gain", ascending=False).head(TOP_FEATURES)
    plt.figure(figsize=(8,6))
    sns.barplot(data=df, x="Gain", y="Feature", color="teal")
    plt.title(f"Top {TOP_FEATURES} Feature Importance – {block}")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Importance_{block}.png", dpi=300)
    plt.close()

# ===============================
# Main
# ===============================
def train_xgb():
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)

    physchem = ["MolWt","LogP","TPSA","NumHDonors","NumHAcceptors","NumRotatableBonds"]
    ecfp4 = [c for c in train_df.columns if c.startswith("ecfp4_")]
    fcfp4 = [c for c in train_df.columns if c.startswith("fcfp4_")]
    maccs = [c for c in train_df.columns if c.startswith("maccs_")]
    mordred = [c for c in train_df.columns if c not in physchem + ecfp4 + fcfp4 + maccs + [LABEL_COL, SMILES_COL, PCHEMBL_COL]]

    BLOCKS = {
        "PhysChem": physchem,
        "Mordred": mordred,
        "ECFP4": ecfp4,
        "FCFP4": fcfp4,
        "MACCS": maccs
    }

    y_true_test_dict, y_prob_test_dict = {}, {}
    all_metrics = {}

    for block, cols in BLOCKS.items():
        if not cols:
            continue

        X = train_df[cols].astype(np.float32)
        y = train_df[LABEL_COL]
        X_test = test_df[cols].astype(np.float32)
        y_test = test_df[LABEL_COL]

        scale_pos_weight = (y == 0).sum() / (y == 1).sum()

        base = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="auc",
            random_state=RANDOM_SEED,
            scale_pos_weight=scale_pos_weight,
            n_jobs=1,
            tree_method="hist"
        )

        outer = StratifiedKFold(CV_OUTER, shuffle=True, random_state=RANDOM_SEED)
        nested_scores = {k: [] for k in compute_all_metrics(y, np.ones(len(y))).keys()}
        best_params = []

        for tr, va in outer.split(X, y):
            grid = GridSearchCV(
                base,
                PARAM_GRID,
                scoring="roc_auc",
                cv=StratifiedKFold(CV_INNER, shuffle=True, random_state=RANDOM_SEED),
                n_jobs=min(4, os.cpu_count())
            )
            grid.fit(X.iloc[tr], y.iloc[tr])

            y_val_prob = grid.best_estimator_.predict_proba(X.iloc[va])[:,1]
            m = compute_all_metrics(y.iloc[va], y_val_prob)
            for k in nested_scores:
                nested_scores[k].append(m[k])

            best_params.append(tuple(sorted(grid.best_params_.items())))

        nested_stats = {k: {"mean": np.mean(v), "std": np.std(v)} for k,v in nested_scores.items()}
        best_p = dict(Counter(best_params).most_common(1)[0][0])

        plot_nested_cv_metrics(nested_stats, block)

        final_base = xgb.XGBClassifier(**best_p,
            objective="binary:logistic",
            eval_metric="auc",
            random_state=RANDOM_SEED,
            scale_pos_weight=scale_pos_weight,
            n_jobs=1,
            tree_method="hist"
        )
        final_base.fit(X, y)

        final_model = CalibratedClassifierCV(final_base, method="sigmoid", cv=5)
        final_model.fit(X, y)

        joblib.dump(final_base, f"{MODEL_DIR}/xgb_base_{block}.joblib")
        joblib.dump(final_model, f"{MODEL_DIR}/xgb_calibrated_{block}.joblib")

        y_prob = final_model.predict_proba(X_test)[:,1]
        y_pred = (y_prob >= 0.5).astype(int)

        y_true_test_dict[block] = y_test
        y_prob_test_dict[block] = y_prob

        pred_df = pd.DataFrame({"y_true": y_test, "y_prob": y_prob, "y_pred": y_pred})
        pred_df.to_csv(f"{PRED_DIR}/predictions_{block}.csv", index=False)

        rng = np.random.default_rng(RANDOM_SEED)
        test_ci = {}
        for k in nested_scores:
            vals = []
            for _ in range(N_BOOTSTRAP):
                idx = rng.integers(0, len(y_test), len(y_test))
                vals.append(compute_all_metrics(y_test.iloc[idx], y_prob[idx])[k])
            test_ci[k] = {
                "value": compute_all_metrics(y_test, y_prob)[k],
                "95CI": np.percentile(vals, [2.5,97.5])
            }

        all_metrics[block] = test_ci
        plot_test_metrics_bar(test_ci, block)
        plot_feature_importance(final_base.get_booster(), block)

        # Calibration
        pt, pp = calibration_curve(y_test, y_prob, n_bins=10)
        brier = brier_score_loss(y_test, y_prob)
        plt.figure(figsize=(6,6))
        plt.plot([0,1],[0,1],'k--')
        plt.plot(pp, pt, 's-', label=f"Brier={brier:.3f}")
        plt.legend(); plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/Calibration_{block}.png", dpi=300)
        plt.close()

        # SHAP
        X_shap = X_test.sample(min(MAX_SHAP_SAMPLES, len(X_test)), random_state=RANDOM_SEED)
        explainer = shap.TreeExplainer(final_base)
        shap_vals = explainer.shap_values(X_shap)
        shap.summary_plot(shap_vals, X_shap, show=False)
        plt.savefig(f"{OUTPUT_DIR}/SHAP_{block}.png", dpi=300)
        plt.close()

        # TXT OUTPUT
        with open(f"{OUTPUT_DIR}/results_{block}.txt", "w") as f:
            f.write(f"BLOCK: {block}\n\n")
            f.write("Best hyperparameters:\n")
            for k,v in best_p.items():
                f.write(f"{k}: {v}\n")
            f.write("\nNested CV (mean ± std):\n")
            for k,v in nested_stats.items():
                f.write(f"{k}: {v['mean']:.3f} ± {v['std']:.3f}\n")
            f.write("\nTest set (95% CI):\n")
            for k,v in test_ci.items():
                f.write(f"{k}: {v['value']:.3f} ({v['95CI'][0]:.3f}–{v['95CI'][1]:.3f})\n")

    plot_roc_curves(y_true_test_dict, y_prob_test_dict)
    plot_pr_curves(y_true_test_dict, y_prob_test_dict)
    plot_combined_metric_bar(all_metrics, "MCC")
    plot_combined_metric_bar(all_metrics, "ROC-AUC")

    print("PIPELINE COMPLETA – TUTTO INCLUSO")

if __name__ == "__main__":
    train_xgb()
