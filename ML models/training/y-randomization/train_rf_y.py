# ============================================================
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
import seaborn as sns

from collections import Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    brier_score_loss, roc_curve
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
def rf_y_randomization():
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

      
        X = train_df[cols].apply(pd.to_numeric, errors='coerce').fillna(0).astype(np.float32)
        y_original = train_df[LABEL_COL].values
        X_test = test_df[cols].apply(pd.to_numeric, errors='coerce').fillna(0).astype(np.float32)
        y_test = test_df[LABEL_COL].values

        perm_metrics = []

        for perm in range(N_PERMUTATIONS):
            rng = np.random.default_rng(RANDOM_SEED + perm)
            y_perm = rng.permutation(y_original)

            base_rf = RandomForestClassifier(
                random_state=RANDOM_SEED,
                class_weight="balanced",
                n_jobs=1
            )

            outer_cv = StratifiedKFold(CV_OUTER, shuffle=True, random_state=RANDOM_SEED)
            best_params_outer = []

            for tr, val in outer_cv.split(X, y_perm):
                grid = GridSearchCV(
                    base_rf,
                    PARAM_GRID,
                    scoring="roc_auc",
                    cv=StratifiedKFold(CV_INNER, shuffle=True, random_state=RANDOM_SEED),
                    n_jobs=min(8, os.cpu_count()) 
                )
                grid.fit(X.iloc[tr], y_perm[tr])
                best_params_outer.append(tuple(sorted(grid.best_params_.items())))

            best_p = dict(Counter(best_params_outer).most_common(1)[0][0])

            final_base = RandomForestClassifier(
                **best_p,
                random_state=RANDOM_SEED,
                class_weight="balanced",
                n_jobs=1
            )
            final_base.fit(X, y_perm)

            final_model = CalibratedClassifierCV(final_base, method="sigmoid", cv=5)
            final_model.fit(X, y_perm)

            y_prob = final_model.predict_proba(X_test)[:,1]
            m = compute_all_metrics(y_test, y_prob)
            perm_metrics.append(m)

            print(f"Permutation {perm+1}/{N_PERMUTATIONS} done")

    
        df_perm = pd.DataFrame(perm_metrics)
        df_perm.to_csv(f"{OUTPUT_DIR}/distribution_{block}.csv", index=False)

        
        # ===== ROC-AUC distribution =====
        for metric_name in ["ROC-AUC", "MCC"]:
            plt.figure(figsize=(8,6))
            sns.histplot(df_perm[metric_name], bins=20, kde=True)
            plt.axvline(df_perm[metric_name].mean(), linestyle="--")
            plt.title(f"{metric_name} Distribution – Y-Random RF ({block})")
            plt.tight_layout()
            plt.savefig(f"{OUTPUT_DIR}/{metric_name.replace('-','')}_distribution_{block}.png", dpi=300)
            plt.close()

        # ===== Summary txt =====
        with open(f"{OUTPUT_DIR}/y_randomization_{block}.txt", "w") as f:
            for m_key in df_perm.columns:
                f.write(f"{m_key}: {df_perm[m_key].mean():.3f} ± {df_perm[m_key].std():.3f}\n")

    print("\nY-randomization RF COMPLETATA.")

if __name__ == "__main__":
    rf_y_randomization()
