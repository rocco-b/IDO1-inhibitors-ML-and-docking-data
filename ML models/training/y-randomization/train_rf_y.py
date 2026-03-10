# ============================================================
# A Reproducible Hierarchical Virtual Screening Framework Integrating Scaffold-Aware Machine Learning, Ensemble Docking, and Molecular Dynamics: Application to IDO1
# Authors: Elisabetta Grazia Tomarchio, Rocco Buccheri, Antonio Rescifina 
# Random Forest QSAR – Y-RANDOMIZATION 
# 100 permutations, Nested CV, Calibration, External test
# Distribution plots + Mean ROC curve
# ============================================================

import matplotlib
matplotlib.use("Agg")

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, matthews_corrcoef,
    roc_curve, auc
)

# ===============================
# Config (IDENTICAL TO ORIGINAL)
# ===============================
RANDOM_SEED = 42
CV_OUTER = 5
CV_INNER = 3
N_PERMUTATIONS = 100

TRAIN_CSV = "train_scaffold.csv"
TEST_CSV = "test_scaffold.csv"
LABEL_COL = "label"

OUTPUT_DIR = "RF_Y_RANDOMIZATION"
os.makedirs(OUTPUT_DIR, exist_ok=True)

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
def compute_metrics(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    return (
        roc_auc_score(y_true, y_prob),
        matthews_corrcoef(y_true, y_pred)
    )

# ===============================
# Main
# ===============================
def rf_y_randomization():

    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)

    physchem = ["MolWt","LogP","TPSA","NumHDonors","NumHAcceptors","NumRotatableBonds"]
    ecfp4 = [c for c in train_df.columns if c.startswith("ecfp4_")]
    fcfp4 = [c for c in train_df.columns if c.startswith("fcfp4_")]
    maccs = [c for c in train_df.columns if c.startswith("maccs_")]
    mordred = [c for c in train_df.columns if c not in physchem + ecfp4 + fcfp4 + maccs + [LABEL_COL]]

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
        y = train_df[LABEL_COL].copy()
        X_test = test_df[cols].astype(np.float32)
        y_test = test_df[LABEL_COL]

        # ===============================
        # 1) REAL MODEL (NO SHUFFLE)
        # ===============================

        base_rf = RandomForestClassifier(
            random_state=RANDOM_SEED,
            class_weight="balanced",
            n_jobs=1
        )

        outer_cv = StratifiedKFold(CV_OUTER, shuffle=True, random_state=RANDOM_SEED)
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
            best_params_outer.append(tuple(sorted(grid.best_params_.items())))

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

        y_prob_real = final_model.predict_proba(X_test)[:,1]
        auc_real, mcc_real = compute_metrics(y_test, y_prob_real)

        fpr_real, tpr_real, _ = roc_curve(y_test, y_prob_real)

        # ===============================
        # 2) Y-RANDOMIZATION
        # ===============================

        auc_random = []
        mcc_random = []
        mean_fpr = np.linspace(0, 1, 100)
        tprs = []

        rng = np.random.default_rng(RANDOM_SEED)

        for i in range(N_PERMUTATIONS):

            print(f"Permutation {i+1}/{N_PERMUTATIONS}")

            y_perm = y.sample(frac=1, random_state=rng.integers(1e9)).reset_index(drop=True)

            best_params_outer = []

            for tr, val in outer_cv.split(X, y_perm):

                grid = GridSearchCV(
                    base_rf,
                    PARAM_GRID,
                    scoring="roc_auc",
                    cv=StratifiedKFold(CV_INNER, shuffle=True, random_state=RANDOM_SEED),
                    n_jobs=min(4, os.cpu_count())
                )

                grid.fit(X.iloc[tr], y_perm.iloc[tr])
                best_params_outer.append(tuple(sorted(grid.best_params_.items())))

            best_params_perm = dict(Counter(best_params_outer).most_common(1)[0][0])

            model_perm = RandomForestClassifier(
                **best_params_perm,
                random_state=RANDOM_SEED,
                class_weight="balanced",
                n_jobs=1
            )

            model_perm.fit(X, y_perm)

            model_perm = CalibratedClassifierCV(model_perm, method="sigmoid", cv=5)
            model_perm.fit(X, y_perm)

            y_prob_perm = model_perm.predict_proba(X_test)[:,1]

            auc_p, mcc_p = compute_metrics(y_test, y_prob_perm)

            auc_random.append(auc_p)
            mcc_random.append(mcc_p)

            fpr, tpr, _ = roc_curve(y_test, y_prob_perm)
            tpr_interp = np.interp(mean_fpr, fpr, tpr)
            tpr_interp[0] = 0.0
            tprs.append(tpr_interp)

        # ===============================
        # 3) DISTRIBUTION PLOTS
        # ===============================

        plt.figure()
        plt.hist(auc_random, bins=20)
        plt.axvline(auc_real)
        plt.title(f"AUC Distribution – {block}")
        plt.savefig(f"{OUTPUT_DIR}/AUC_distribution_{block}.png", dpi=300)
        plt.close()

        plt.figure()
        plt.hist(mcc_random, bins=20)
        plt.axvline(mcc_real)
        plt.title(f"MCC Distribution – {block}")
        plt.savefig(f"{OUTPUT_DIR}/MCC_distribution_{block}.png", dpi=300)
        plt.close()

        # ===============================
        # 4) ROC CURVE (REAL + MEAN RANDOM)
        # ===============================

        mean_tpr = np.mean(tprs, axis=0)
        mean_auc = np.mean(auc_random)

        plt.figure()
        plt.plot(fpr_real, tpr_real,
                 label=f"Real model (AUC={auc_real:.3f})")

        plt.plot(mean_fpr, mean_tpr,
                 label=f"Mean Y-random (AUC={mean_auc:.3f})")

        plt.plot([0,1],[0,1],'k--')

        plt.xlabel("FPR")
        plt.ylabel("TPR")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/ROC_real_vs_mean_random_{block}.png", dpi=300)
        plt.close()

        print(f"\nREAL AUC: {auc_real:.3f}")
        print(f"MEAN RANDOM AUC: {np.mean(auc_random):.3f}")
        print(f"REAL MCC: {mcc_real:.3f}")
        print(f"MEAN RANDOM MCC: {np.mean(mcc_random):.3f}")

    print("\nY-randomization RF COMPLETED.")

if __name__ == "__main__":
    rf_y_randomization()
