# ============================================
# A Reproducible Hierarchical Virtual Screening Framework Integrating Scaffold-Aware Machine Learning, Ensemble Docking, and Molecular Dynamics: Application to IDO1
# Authors: Elisabetta Grazia Tomarchio, Rocco Buccheri, Antonio Rescifina 
# Dataset splitting
# ============================================

import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import seaborn as sns

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from collections import defaultdict

# ====================================
# Parameters
# ====================================

RANDOM_SEED = 42
TEST_SIZE = 0.2
SMILES_COL = "canonical_smiles"
LABEL_COL = "label"

# ====================================
# Scaffold generation
# ====================================

def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return MurckoScaffold.MurckoScaffoldSmiles(
        mol=mol, includeChirality=False
    )

# ====================================
# Random split
# ====================================

def random_split(df):
    return train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=df[LABEL_COL]
    )

# ====================================
# Scaffold split
# ====================================

def scaffold_split(df):
    scaffolds = defaultdict(list)

    for idx, smi in enumerate(df[SMILES_COL]):
        scaffolds[get_scaffold(smi)].append(idx)

    scaffold_sets = sorted(
        scaffolds.values(),
        key=len,
        reverse=True
    )

    train_idx, test_idx = [], []
    n_test = int(len(df) * TEST_SIZE)

    for scaffold_set in scaffold_sets:
        if len(test_idx) + len(scaffold_set) <= n_test:
            test_idx.extend(scaffold_set)
        else:
            train_idx.extend(scaffold_set)

    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[test_idx].reset_index(drop=True)
    )

# ====================================
# PCA + t-SNE plots
# ====================================

def plot_pca_tsne(train_df, test_df, desc_cols, prefix):
    train_df = train_df.copy()
    test_df = test_df.copy()

    train_df["set"] = "Train"
    test_df["set"] = "Test"

    combined = pd.concat([train_df, test_df], axis=0)

    X = combined[desc_cols].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ---------- PCA ----------
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    X_pca = pca.fit_transform(X_scaled)

    combined["PCA1"] = X_pca[:, 0]
    combined["PCA2"] = X_pca[:, 1]

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=combined,
        x="PCA1",
        y="PCA2",
        hue="set",
        style="set",
        alpha=0.7
    )
    plt.title(f"PCA – {prefix}")
    plt.tight_layout()
    plt.savefig(f"PCA_{prefix}.png", dpi=300)
    plt.close()

    # ---------- t-SNE ----------
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        max_iter=1000,
        random_state=RANDOM_SEED
    )

    X_tsne = tsne.fit_transform(X_scaled)
    combined["TSNE1"] = X_tsne[:, 0]
    combined["TSNE2"] = X_tsne[:, 1]

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=combined,
        x="TSNE1",
        y="TSNE2",
        hue="set",
        style="set",
        alpha=0.7
    )
    plt.title(f"t-SNE – {prefix}")
    plt.tight_layout()
    plt.savefig(f"TSNE_{prefix}.png", dpi=300)
    plt.close()

# ====================================
# Main
# ====================================

def main(input_csv):
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    df = pd.read_csv(input_csv)

    # ===============================
    # Force numeric descriptors only
    # ===============================

    meta_cols = [SMILES_COL, LABEL_COL]

    descriptor_cols = [c for c in df.columns if c not in meta_cols]

    # Convert everything to numeric, force errors to NaN
    df[descriptor_cols] = df[descriptor_cols].apply(
        pd.to_numeric, errors="coerce"
    )

    # Remove columns with any NaN or infinite values
    n_before = df.shape[1]
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(axis=1)
    n_after = df.shape[1]

    print(f"Removed {n_before - n_after} non-numeric or invalid descriptor columns")


    # descriptor columns = everything except metadata
    meta_cols = [SMILES_COL, LABEL_COL]
    desc_cols = [c for c in df.columns if c not in meta_cols]

    # ---------- Random split ----------
    train_rnd, test_rnd = random_split(df)
    train_rnd.to_csv("train_random.csv", index=False)
    test_rnd.to_csv("test_random.csv", index=False)

    plot_pca_tsne(train_rnd, test_rnd, desc_cols, "RandomSplit")

    # ---------- Scaffold split ----------
    train_scf, test_scf = scaffold_split(df)
    train_scf.to_csv("train_scaffold.csv", index=False)
    test_scf.to_csv("test_scaffold.csv", index=False)

    plot_pca_tsne(train_scf, test_scf, desc_cols, "ScaffoldSplit")

    print("Splits and plots generated successfully.")

if __name__ == "__main__":
    main("ido1_descriptors_final.csv")
