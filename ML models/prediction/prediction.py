# ============================================
# A Reproducible Hierarchical Virtual Screening Framework Integrating Scaffold-Aware Machine Learning, Ensemble Docking, and Molecular Dynamics: Application to IDO1
# Authors: Elisabetta Grazia Tomarchio, Rocco Buccheri, Antonio Rescifina 
# Ensamble model prediction
# ============================================

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from collections import Counter

# ============================================
# Required class definitions
# ============================================

def extract_feature_names(model):
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    if hasattr(model, "get_booster"):
        return model.get_booster().feature_names
    raise RuntimeError("Model does not expose feature names.")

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
        X_df = X_input.copy()
        probs = []
        
        for m in self.models:
            X = X_df[m["features"]].copy()
            X = X.apply(pd.to_numeric, errors='coerce').fillna(0)
            p = m["model"].predict_proba(X.astype(np.float32))[:, 1]
            probs.append(p * m["weight"])

        p_ens = np.sum(probs, axis=0)
        return np.column_stack([1 - p_ens, p_ens])

# ============================================
# Parameters
# ============================================

INPUT_CSV = "input.csv" # your input csv
SMILES_COL = "canonical_smiles"
OUTPUT_DIR = "output" # your output
os.makedirs(OUTPUT_DIR, exist_ok=True)

ENSEMBLE_MODEL_PATH = "path" #your ensamble model input path

# ============================================
# Load data and ensemble
# ============================================

df = pd.read_csv(INPUT_CSV, low_memory=False)

ensemble = joblib.load(ENSEMBLE_MODEL_PATH)

all_features = ensemble.get_all_features()

missing = [f for f in all_features if f not in df.columns]
if missing:
    for m_col in missing:
        df[m_col] = 0.0

# ============================================
# Prediction
# ============================================

probs = ensemble.predict_proba(df)[:, 1]
preds = (probs >= 0.5).astype(int)

df["Predicted_Class"] = preds
df["Predicted_Probability"] = probs
df.to_csv(f"{OUTPUT_DIR}/predictions.csv", index=False)

# ============================================
# Statistics and plots
# ============================================

print(f"Prediction completed: {sum(preds)} active compounds out of {len(df)} molecules.")

X_numeric = df[all_features].apply(pd.to_numeric, errors='coerce').fillna(0)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_numeric)

plt.figure(figsize=(8,6))
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=df["Predicted_Class"], palette={0:"blue", 1:"red"})
plt.title("PCA - Predicted Classes")
plt.savefig(f"{OUTPUT_DIR}/PCA_plot.png")
plt.close()

# ============================================
# Substructure visualization
# ============================================

active_smiles = df.loc[df["Predicted_Class"]==1, SMILES_COL].dropna().tolist()
if active_smiles:
    bit_counters = Counter()
    mol_dict = {}
    
    for smi in active_smiles[:500]:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            on_bits = list(fp.GetOnBits())
            bit_counters.update(on_bits)
            for bit in on_bits:
                if bit not in mol_dict:
                    mol_dict[bit] = mol
    
    most_common = bit_counters.most_common(10)
    if most_common:
        grid = Draw.MolsToGridImage(
            [mol_dict[b] for b, f in most_common],
            molsPerRow=5,
            legends=[f"Bit {b}: {f}" for b, f in most_common]
        )
        grid.save(f"{OUTPUT_DIR}/top_substructures.png")

print(f"All results have been saved in: {OUTPUT_DIR}")
