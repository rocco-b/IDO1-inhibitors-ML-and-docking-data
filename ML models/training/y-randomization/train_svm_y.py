# ============================================================
# A Reproducible Hierarchical Virtual Screening Framework Integrating Scaffold-Aware Machine Learning, Ensemble Docking, and Molecular Dynamics: Application to IDO1
# Authors: Elisabetta Grazia Tomarchio, Rocco Buccheri, Antonio Rescifina 
# SVM QSAR – Y-RANDOMIZATION WITH DISTRIBUTION PLOTS
# Nested CV + Hyperparameter Optimization + Calibration
# External Scaffold-Based Test Evaluation
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from collections import Counter
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    brier_score_loss
)

# ===============================
# Config
# ===============================
RANDOM_SEED = 42
CV_OUTER = 5
CV_INNER = 3
N_PERMUTATIONS = 100

TRAIN_CSV = "train_scaffold.csv"
TEST_CSV = "test_scaffold.csv"

SMILES_COL = "canonical_smiles"
LABEL_COL = "label"
PCHEMBL_COL = "pChEMBL Value"

PARAM_GRID = {
    "svm__C": [0.01, 0.1, 1, 10]
}

OUTPUT_DIR = "SVM_y_randomization"
os.makedirs(OUTPUT_DIR, exist_ok=True)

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
# Main
# ===============================
def y_randomization():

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

    for block, cols in BLOCKS.items():
        if len(cols) == 0:
            continue

        print(f"\n=== Y-RANDOMIZATION: {block} ===")

        X = train_df[cols].astype(np.float32)
        y_original = train_df[LABEL_COL].values
        X_test = test_df[cols].astype(np.float32)
        y_test = test_df[LABEL_COL].values

        perm_metrics = []

        for perm in range(N_PERMUTATIONS):

            rng = np.random.default_rng(RANDOM_SEED + perm)
            y_perm = rng.permutation(y_original)

            outer_cv = StratifiedKFold(
                CV_OUTER, shuffle=True, random_state=RANDOM_SEED
            )

            best_params_outer = []

            for tr, val in outer_cv.split(X, y_perm):

                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("svm", SVC(
                        kernel="linear",
                        probability=True,
                        class_weight="balanced",
                        random_state=RANDOM_SEED
                    ))
                ])

                grid = GridSearchCV(
                    pipe,
                    PARAM_GRID,
                    scoring="roc_auc",
                    cv=StratifiedKFold(
                        CV_INNER,
                        shuffle=True,
                        random_state=RANDOM_SEED
                    ),
                    n_jobs=min(4, os.cpu_count())
                )

                grid.fit(X.iloc[tr], y_perm[tr])
                best_params_outer.append(
                    tuple(sorted(grid.best_params_.items()))
                )

            best_params = dict(
                Counter(best_params_outer).most_common(1)[0][0]
            )

            final_base = Pipeline([
                ("scaler", StandardScaler()),
                ("svm", SVC(
                    kernel="linear",
                    probability=True,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                    C=best_params["svm__C"]
                ))
            ])

            final_base.fit(X, y_perm)

            final_model = CalibratedClassifierCV(
                final_base,
                method="sigmoid",
                cv=5
            )

            final_model.fit(X, y_perm)

            y_prob = final_model.predict_proba(X_test)[:,1]
            m = compute_all_metrics(y_test, y_prob)

            perm_metrics.append(m)

            print(f"Permutation {perm+1}/{N_PERMUTATIONS} done")

        df_perm = pd.DataFrame(perm_metrics)
        df_perm.to_csv(f"{OUTPUT_DIR}/distribution_{block}.csv", index=False)

        # ===== ROC-AUC distribution plot =====
        plt.figure(figsize=(8,6))
        sns.histplot(df_perm["ROC-AUC"], bins=20, kde=True)
        plt.axvline(df_perm["ROC-AUC"].mean(), linestyle="--")
        plt.title(f"ROC-AUC Distribution – Y-Random ({block})")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/AUC_distribution_{block}.png", dpi=300)
        plt.close()

        # ===== MCC distribution plot =====
        plt.figure(figsize=(8,6))
        sns.histplot(df_perm["MCC"], bins=20, kde=True)
        plt.axvline(df_perm["MCC"].mean(), linestyle="--")
        plt.title(f"MCC Distribution – Y-Random ({block})")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/MCC_distribution_{block}.png", dpi=300)
        plt.close()

        # ===== Summary file =====
        with open(f"{OUTPUT_DIR}/y_randomization_{block}.txt", "w") as f:
            for metric in df_perm.columns:
                f.write(
                    f"{metric}: "
                    f"{df_perm[metric].mean():.3f} ± "
                    f"{df_perm[metric].std():.3f}\n"
                )

    print("\nY-randomization COMPLETED.")

if __name__ == "__main__":
    y_randomization()
