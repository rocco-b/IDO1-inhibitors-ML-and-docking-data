# ============================================================
# A Reproducible Hierarchical Virtual Screening Framework Integrating Scaffold-Aware Machine Learning, Ensemble Docking, and Molecular Dynamics: Application to IDO1
# Authors: Elisabetta Grazia Tomarchio, Rocco Buccheri, Antonio Rescifina 
# Random Forest QSAR 
# Metrics, Nested CV, Calibration, Brier, Bootstrap CI,
# SHAP, Importance, Model Save, Prediction CSV, All Plots
# ============================================================

import matplotlib
matplotlib.use("Agg")

import os
import numpy as np
import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from collections import Counter
from sklearn.ensemble import RandomForestClassifier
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

OUTPUT_DIR = "RF_calibrated_results"
MODEL_DIR = f"{OUTPUT_DIR}/models"
PRED_DIR = f"{OUTPUT_DIR}/predictions"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)


PARAM_GRID = {
    "n_estimators": [300, 500, 800, 1000],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 5],
    "max_features": ["sqrt", "log2"]
}

# ===============================
# Utilities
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

def plot_feature_importance(model, feature_names, block):
    imp = model.feature_importances_
    df = (
        pd.DataFrame({"Feature": feature_names, "Importance": imp})
        .sort_values("Importance", ascending=False)
        .head(TOP_FEATURES)
    )
    plt.figure(figsize=(8, 6))
    sns.barplot(data=df, x="Importance", y="Feature", color="teal")
    plt.title(f"Top {TOP_FEATURES} Features – {block}")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Importance_{block}.png", dpi=300)
    plt.close()

def plot_roc_curves(y_true_dict, y_prob_dict, outfile):
    plt.figure(figsize=(8,6))
    for block in y_true_dict:
        fpr, tpr, _ = roc_curve(y_true_dict[block], y_prob_dict[block])
        plt.plot(fpr, tpr, label=f"{block} (AUC={auc(fpr,tpr):.3f})")
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.legend(); plt.tight_layout()
    plt.savefig(outfile, dpi=300); plt.close()

def plot_pr_curves(y_true_dict, y_prob_dict, outfile):
    plt.figure(figsize=(8,6))
    for block in y_true_dict:
        p, r, _ = precision_recall_curve(y_true_dict[block], y_prob_dict[block])
        plt.plot(r, p, label=block)
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.legend(); plt.tight_layout()
    plt.savefig(outfile, dpi=300); plt.close()

def plot_bar_metrics(stats, title, outfile):
    metrics = list(stats.keys())
    means = [stats[m]["mean"] for m in metrics]
    stds = [stats[m]["std"] for m in metrics]
    plt.figure(figsize=(10,6))
    plt.bar(metrics, means, yerr=stds, capsize=5)
    plt.title(title); plt.ylim(0,1.05)
    plt.tight_layout()
    plt.savefig(outfile, dpi=300); plt.close()

def plot_test_ci(test_ci, title, outfile):
    metrics = list(test_ci.keys())
    vals = [test_ci[m]["value"] for m in metrics]
    low = [vals[i] - test_ci[m]["95CI"][0] for i,m in enumerate(metrics)]
    up = [test_ci[m]["95CI"][1] - vals[i] for i,m in enumerate(metrics)]
    plt.figure(figsize=(10,6))
    plt.bar(metrics, vals, yerr=[low,up], capsize=5)
    plt.title(title); plt.ylim(0,1.05)
    plt.tight_layout()
    plt.savefig(outfile, dpi=300); plt.close()

# ===============================
# Main
# ===============================
def train_rf():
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

    y_true_test_dict, y_prob_test_dict, all_metrics = {}, {}, {}

    for block, cols in BLOCKS.items():
        if len(cols) == 0:
            continue

        X = train_df[cols].astype(np.float32)
        y = train_df[LABEL_COL]
        X_test = test_df[cols].astype(np.float32)
        y_test = test_df[LABEL_COL]

        base_rf = RandomForestClassifier(
            random_state=RANDOM_SEED,
            class_weight="balanced",
            n_jobs=1
        )

        outer_cv = StratifiedKFold(CV_OUTER, shuffle=True, random_state=RANDOM_SEED)
        nested_scores = {k: [] for k in compute_all_metrics(y, np.ones(len(y))).keys()}
        best_params_outer = []

        for tr, val in outer_cv.split(X, y):
            grid = GridSearchCV(
                base_rf,
                PARAM_GRID,
                scoring="roc_auc",
                cv=StratifiedKFold(CV_INNER, shuffle=True, random_state=RANDOM_SEED),
                n_jobs=min(4, os.cpu_count())
            )
            grid.fit(X.iloc[tr], y.iloc[tr])

            best_model = grid.best_estimator_
            y_val_prob = best_model.predict_proba(X.iloc[val])[:,1]
            m = compute_all_metrics(y.iloc[val], y_val_prob)

            for k in nested_scores:
                nested_scores[k].append(m[k])

            best_params_outer.append(tuple(sorted(grid.best_params_.items())))

        nested_stats = {k: {"mean": np.mean(v), "std": np.std(v)} for k,v in nested_scores.items()}
        best_params = dict(Counter(best_params_outer).most_common(1)[0][0])

        final_base = RandomForestClassifier(
            **best_params,
            random_state=RANDOM_SEED,
            class_weight="balanced",
            n_jobs=1
        )
        final_base.fit(X, y)

        final_model = CalibratedClassifierCV(final_base, method="sigmoid", cv=5)
        final_model.fit(X, y)

        joblib.dump(final_base, f"{MODEL_DIR}/rf_base_{block}.joblib")
        joblib.dump(final_model, f"{MODEL_DIR}/rf_calibrated_{block}.joblib")

        y_prob = final_model.predict_proba(X_test)[:,1]
        y_pred = (y_prob >= 0.5).astype(int)

        y_true_test_dict[block] = y_test
        y_prob_test_dict[block] = y_prob

        pd.DataFrame({
            "y_true": y_test,
            "y_prob": y_prob,
            "y_pred": y_pred
        }).to_csv(f"{PRED_DIR}/predictions_{block}.csv", index=False)

        rng = np.random.default_rng(RANDOM_SEED)
        test_ci = {}
        for m in nested_scores:
            vals = []
            for _ in range(N_BOOTSTRAP):
                idx = rng.integers(0, len(y_test), len(y_test))
                vals.append(compute_all_metrics(y_test.iloc[idx], y_prob[idx])[m])
            test_ci[m] = {
                "value": compute_all_metrics(y_test, y_prob)[m],
                "95CI": np.percentile(vals, [2.5,97.5])
            }

        all_metrics[block] = test_ci

        prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10)
        brier = brier_score_loss(y_test, y_prob)
        plt.figure(figsize=(6,6))
        plt.plot([0,1],[0,1],'k--')
        plt.plot(prob_pred, prob_true, 's-', label=f"Brier={brier:.3f}")
        plt.legend(); plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/Calibration_{block}.png", dpi=300)
        plt.close()

        plot_feature_importance(final_base, cols, block)

        X_shap = X_test.sample(min(MAX_SHAP_SAMPLES, len(X_test)), random_state=RANDOM_SEED)
        explainer = shap.TreeExplainer(final_base)
        shap_vals = explainer.shap_values(X_shap, check_additivity=False)
        shap_vals = shap_vals[1] if isinstance(shap_vals, list) else shap_vals
        shap.summary_plot(shap_vals, X_shap, show=False)
        plt.savefig(f"{OUTPUT_DIR}/SHAP_{block}.png", dpi=300)
        plt.close()

        with open(f"{OUTPUT_DIR}/results_{block}.txt", "w") as f:
            f.write("Best hyperparameters:\n")
            for k,v in best_params.items():
                f.write(f"{k}: {v}\n")
            f.write("\nNested CV (mean ± std):\n")
            for k,v in nested_stats.items():
                f.write(f"{k}: {v['mean']:.3f} ± {v['std']:.3f}\n")
            f.write("\nTest set (95% CI):\n")
            for k,v in test_ci.items():
                f.write(f"{k}: {v['value']:.3f} ({v['95CI'][0]:.3f}–{v['95CI'][1]:.3f})\n")

        plot_bar_metrics(nested_stats, f"Nested CV – {block}", f"{OUTPUT_DIR}/Bar_NestedCV_{block}.png")
        plot_test_ci(test_ci, f"Test Set – {block}", f"{OUTPUT_DIR}/Bar_Test_{block}.png")

    plot_roc_curves(y_true_test_dict, y_prob_test_dict, f"{OUTPUT_DIR}/ROC_Comparison.png")
    plot_pr_curves(y_true_test_dict, y_prob_test_dict, f"{OUTPUT_DIR}/PR_Comparison.png")

    mcc_stats = {b: all_metrics[b]["MCC"] for b in all_metrics}
    plot_test_ci(mcc_stats, "MCC Comparison", f"{OUTPUT_DIR}/Comparison_MCC.png")

    auc_stats = {b: all_metrics[b]["ROC-AUC"] for b in all_metrics}
    plot_test_ci(auc_stats, "ROC-AUC Comparison", f"{OUTPUT_DIR}/Comparison_ROCAUC.png")

    print("RF pipeline COMPLETATA. Output coerente al 100% con XGB.")

if __name__ == "__main__":
    train_rf()
