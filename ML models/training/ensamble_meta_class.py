# ============================================
# A Reproducible Hierarchical Virtual Screening Framework Integrating Scaffold-Aware Machine Learning, Ensemble Docking, and Molecular Dynamics: Application to IDO1
# Authors: Elisabetta Grazia Tomarchio, Rocco Buccheri, Antonio Rescifina
# Weighted Ensemble for Classification
# ============================================

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    confusion_matrix, roc_curve, auc, precision_recall_curve
)


# ============================================
# Paths & parameters
# ============================================

BASE_DIR = "/home/antonio/Documenti/tomarchio/IDO1/ML model"
TEST_CSV = "test_scaffold.csv"
LABEL_COL = "label"

OUTPUT_DIR = "ENSEMBLE_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_SEED = 42
N_BOOTSTRAP = 1000

ENSEMBLE_MODELS = [
    {
        "name": "RF_ECFP4",
        "path": f"{BASE_DIR}/RF_calibrated_results/models/rf_calibrated_ECFP4.joblib",
        "weight": 0.698
    },
    {
        "name": "XGB_ECFP4",
        "path": f"{BASE_DIR}/XGB_results/models/xgb_calibrated_ECFP4.joblib",
        "weight": 0.701
    },
    {
        "name": "XGB_Mordred",
        "path": f"{BASE_DIR}/XGB_results/models/xgb_calibrated_Mordred.joblib",
        "weight": 0.662
    },
    {
        "name": "SVM_Mordred",
        "path": f"{BASE_DIR}/SVM_calibrated_results/models/svm_calibrated_Mordred.joblib",
        "weight": 0.610
    }
]

# Normalize weights
w_sum = sum(m["weight"] for m in ENSEMBLE_MODELS)
for m in ENSEMBLE_MODELS:
    m["weight"] /= w_sum

# ============================================
# Utilities
# ============================================

def extract_feature_names(model):
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    if hasattr(model, "get_booster"):
        return model.get_booster().feature_names
    raise RuntimeError(
        "Model does not expose feature names. Ensemble not reproducible."
    )

def compute_metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "Specificity": tn / (tn + fp),
        "F1": f1_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred)
    }

# ============================================
# Weighted Ensemble Class
# ============================================

class WeightedEnsembleClassifier:
    def __init__(self, models):
        self.models = []

        for m in models:
            model = joblib.load(m["path"])
            features = extract_feature_names(model)
            self.models.append({
                "name": m["name"],
                "model": model,
                "features": features,
                "weight": m["weight"]
            })

    def get_all_features(self):
        return sorted(set(f for m in self.models for f in m["features"]))

    def predict_proba(self, X_input):
        # Accept both DataFrame and numpy array
        if isinstance(X_input, np.ndarray):
            X_df = pd.DataFrame(X_input, columns=self.get_all_features())
        else:
            X_df = X_input.copy()

        probs = []
        for m in self.models:
            missing = [f for f in m["features"] if f not in X_df.columns]
            if missing:
                raise RuntimeError(f"Missing features for model {m['name']}: {missing}")
            X = X_df[m["features"]].astype(np.float32)
            p = m["model"].predict_proba(X)[:, 1]
            probs.append(p * m["weight"])

        p_ens = np.sum(probs, axis=0)
        return np.column_stack([1 - p_ens, p_ens])

# ============================================
# Main
# ============================================

def run_ensemble():

    test_df = pd.read_csv(TEST_CSV)
    y_test = test_df[LABEL_COL].values

    ensemble = WeightedEnsembleClassifier(ENSEMBLE_MODELS)

    # Check that all required features exist
    all_features = ensemble.get_all_features()
    missing = [f for f in all_features if f not in test_df.columns]
    if missing:
        raise RuntimeError(f"Test set is missing these features: {missing}")

    y_prob = ensemble.predict_proba(test_df)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    # ===============================
    # Metrics + Bootstrap CI
    # ===============================
    rng = np.random.default_rng(RANDOM_SEED)
    metrics_ci = {}
    base_metrics = compute_metrics(y_test, y_pred, y_prob)

    for metric in base_metrics:
        vals = []
        for _ in range(N_BOOTSTRAP):
            idx = rng.integers(0, len(y_test), len(y_test))
            m = compute_metrics(
                y_test[idx],
                (y_prob[idx] >= 0.5).astype(int),
                y_prob[idx]
            )[metric]
            vals.append(m)
        metrics_ci[metric] = {
            "value": base_metrics[metric],
            "95CI": np.percentile(vals, [2.5, 97.5])
        }

    # Save CSV
    pd.DataFrame(metrics_ci).T.to_csv(f"{OUTPUT_DIR}/ensemble_test_metrics.csv")
    
    # Save TXT
    with open(f"{OUTPUT_DIR}/ensemble_test_metrics.txt", "w") as f:
        for metric, vals in metrics_ci.items():
            f.write(f"{metric}: {vals['value']:.4f} (95% CI: {vals['95CI'][0]:.4f} - {vals['95CI'][1]:.4f})\n")

    # ===============================
    # Plots
    # ===============================
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={auc(fpr,tpr):.3f}")
    plt.plot([0,1],[0,1],"k--")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/ROC_ensemble.png", dpi=300)
    plt.close()

    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    plt.figure()
    plt.plot(recall, precision)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/PR_ensemble.png", dpi=300)
    plt.close()

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/ConfusionMatrix_ensemble.png", dpi=300)
    plt.close()

    # ===============================
    # Save ensemble
    # ===============================
    joblib.dump(ensemble, f"{OUTPUT_DIR}/WeightedEnsembleClassifier.joblib")

    pd.DataFrame([
        {"name": m["name"], "weight": m["weight"], "n_features": len(m["features"])}
        for m in ensemble.models
    ]).to_csv(f"{OUTPUT_DIR}/ensemble_components.csv", index=False)



    print("Ensemble evaluation completed.")

# ============================================
if __name__ == "__main__":
    run_ensemble()
