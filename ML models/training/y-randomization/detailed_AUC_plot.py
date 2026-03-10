# ===============================
# A Reproducible Hierarchical Virtual Screening Framework Integrating Scaffold-Aware Machine Learning, Ensemble Docking, and Molecular Dynamics: Application to IDO1
# Authors: Elisabetta Grazia Tomarchio, Rocco Buccheri, Antonio Rescifina 
# AUC distribution plot in y-randomization
# ===============================
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ===============================
# Config
# ===============================
BLOCK = "ECFP4"   # <-- change with your block
INPUT_DIR = "SVM_y_randomization" # add your input path
OUTPUT_DIR = "SVM_y_randomization" # add your output path

csv_path = os.path.join(INPUT_DIR, f"distribution_{BLOCK}.csv")
df = pd.read_csv(csv_path)

mean_auc = df["ROC-AUC"].mean()
std_auc = df["ROC-AUC"].std()

plt.figure(figsize=(8,6))
sns.histplot(df["ROC-AUC"], bins=20, kde=True)
plt.axvline(mean_auc, linestyle="--")
plt.title(f"ROC-AUC Distribution – Y-Random ({BLOCK})\nMean = {mean_auc:.3f} ± {std_auc:.3f}")
plt.xlabel("ROC-AUC")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, f"AUC_distribution_with_mean_{BLOCK}.png"), dpi=300)
plt.close()

print("Plot ready")
