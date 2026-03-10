# ============================================================
# A Reproducible Hierarchical Virtual Screening Framework Integrating Scaffold-Aware Machine Learning, Ensemble Docking, and Molecular Dynamics: Application to IDO1
# Authors: Elisabetta Grazia Tomarchio, Rocco Buccheri, Antonio Rescifina 
# XGBoost QSAR – Y-RANDOMIZATION 
# Nested CV + Hyperparameter Optimization + Calibration
# Distribution plots (ROC-AUC, MCC)
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb

from collections import Counter
from sklearn.model_selection import StratifiedKFold, GridSearchCV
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

LABEL_COL = "label"
SMILES_COL = "canonical_smiles"
PCHEMBL_COL = "pChEMBL Value"

OUTPUT_DIR = "XGB_y_randomization"
os.makedirs(OUTPUT_DIR, exist_ok=True)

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
        if not cols:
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

            scale_pos_weight = (y_perm == 0).sum() / (y_perm == 1).sum()

            base = xgb.XGBClassifier(
                objective="binary:logistic",
                eval_metric="auc",
                random_state=RANDOM_SEED,
                scale_pos_weight=scale_pos_weight,
                n_jobs=1,
                tree_method="hist"
            )

            outer = StratifiedKFold(
                CV_OUTER, shuffle=True, random_state=RANDOM_SEED
            )

            best_params_outer = []

            for tr, va in outer.split(X, y_perm):

                grid = GridSearchCV(
                    base,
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

            best_p = dict(
                Counter(best_params_outer).most_common(1)[0][0]
            )

            final_base = xgb.XGBClassifier(
                **best_p,
                objective="binary:logistic",
                eval_metric="auc",
                random_state=RANDOM_SEED,
                scale_pos_weight=scale_pos_weight,
                n_jobs=1,
                tree_method="hist"
            )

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

        # ===== ROC-AUC distribution =====
        plt.figure(figsize=(8,6))
        sns.histplot(df_perm["ROC-AUC"], bins=20, kde=True)
        plt.axvline(df_perm["ROC-AUC"].mean(), linestyle="--")
        plt.title(f"ROC-AUC Distribution – Y-Random ({block})")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/AUC_distribution_{block}.png", dpi=300)
        plt.close()

        # ===== MCC distribution =====
        plt.figure(figsize=(8,6))
        sns.histplot(df_perm["MCC"], bins=20, kde=True)
        plt.axvline(df_perm["MCC"].mean(), linestyle="--")
        plt.title(f"MCC Distribution – Y-Random ({block})")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/MCC_distribution_{block}.png", dpi=300)
        plt.close()

        # ===== Summary txt =====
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
