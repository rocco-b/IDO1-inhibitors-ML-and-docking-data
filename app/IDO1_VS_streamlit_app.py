# ============================================
# IDO1 Discovery Tool 
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, PandasTools
from rdkit.Chem.MolStandardize import rdMolStandardize
from mordred import Calculator, descriptors
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from chembl_webresource_client.new_client import new_client
import io
import tempfile
import warnings

# Suppress Sklearn feature name warnings and RDKit logs
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

# --------------------------------------------
# SESSION STATE INITIALIZATION
# --------------------------------------------
for k in ["screening_done", "master_results", "tsne_png"]:
    if k not in st.session_state:
        st.session_state[k] = None

# --------------------------------------------
# PAGE CONFIG
# --------------------------------------------
st.set_page_config(page_title="IDO1 Discovery Tool", layout="wide", page_icon="🧬")



# --------------------------------------------
# 1. CLASS DEFINITION 
# --------------------------------------------

class WeightedEnsembleClassifier:
    def __init__(self, models): 
        self.models = models
        
        
    def predict_detailed(self, X):
        
        probs = [m["model"].predict_proba(X.reindex(columns=m["features"], fill_value=0))[:, 1] * m["weight"] for m in self.models]
        return np.sum(probs, axis=0), None

# --------------------------------------------
# 2. ASSET LOADING
# --------------------------------------------
@st.cache_resource
def load_assets():
    # Now joblib will find the class definition above and load successfully
    model = joblib.load("models/WeightedEnsembleClassifier.joblib")
    train_df = pd.read_csv("data/training_database.csv")
    return model, train_df





# --------------------------------------------
# 1. SIMPLIFIED CHEMBL LOOKUP
# --------------------------------------------
@st.cache_data(show_spinner=False)
def get_chembl_id(smiles):
    """Checks if the molecule exists in ChEMBL and returns the ID."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if not mol: return "Invalid Structure"
        connectivity_root = Chem.MolToInchiKey(mol).split('-')[0]
        
        molecule = new_client.molecule
        res = molecule.filter(
            molecule_structures__standard_inchi_key__startswith=connectivity_root
        ).only(['molecule_chembl_id'])
        
        if res:
            return res[0]['molecule_chembl_id']
        return "ChEMBL ID not found"
    except:
        return "API Error"

# --------------------------------------------
# 2. TECHNICAL UTILITIES
# --------------------------------------------
fragment_remover = rdMolStandardize.FragmentRemover()
uncharger = rdMolStandardize.Uncharger()
normalizer = rdMolStandardize.Normalizer()
tautomer_enumerator = rdMolStandardize.TautomerEnumerator()

def standardize_molecule(smiles):
    try:
        if not isinstance(smiles, str) or smiles.strip() == "" or '?' in smiles: 
            return None
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: return None
        mol = fragment_remover.remove(mol)
        mol = normalizer.normalize(mol)
        mol = uncharger.uncharge(mol)
        return tautomer_enumerator.Canonicalize(mol)
    except: return None

def calc_lipinski_params(mol):
    """Calculates values for dynamic filtering."""
    return {
        "MW": round(Descriptors.MolWt(mol), 2),
        "LogP": round(Descriptors.MolLogP(mol), 2),
        "HBD": Descriptors.NumHDonors(mol),
        "HBA": Descriptors.NumHAcceptors(mol)
    }

def fp_to_array(mol):
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    arr = np.zeros((2048,), dtype=int)
    Chem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

@st.cache_resource
def load_assets():
    # Ensure these files are in your project directory
    return joblib.load("models/WeightedEnsembleClassifier.joblib"), pd.read_csv("data/training_database.csv")

# --------------------------------------------
# 3. SIDEBAR NAVIGATION & DYNAMIC FILTERS
# --------------------------------------------
with st.sidebar:
    st.markdown("## 🧬 IDO1 Screening")
    st.markdown("### 1. Data Input")
    uploaded_file = st.file_uploader("Upload CSV, SDF or TXT", type=["csv", "sdf", "txt"])
    run_btn = st.button("🚀 Start Screening")
    
    st.divider()
    st.markdown("### 2. ML Settings")
    prob_threshold = st.slider("Min Probability Threshold", 0.50, 0.95, 0.75, step=0.05)
    
    st.divider()
    st.markdown("### 💊 Dynamic Lipinski Filters")
    use_lipinski = st.checkbox("Enable Lipinski Filtering", value=True)
    max_mw = st.slider("Max Molecular Weight", 100, 800, 500)
    max_logp = st.slider("Max LogP", -2.0, 8.0, 5.0)
    max_hbd = st.slider("Max H-Bond Donors", 0, 10, 5)
    max_hba = st.slider("Max H-Bond Acceptors", 0, 20, 10)
    
    st.divider()
    st.markdown("### 🔍 Advanced Search")
    substructure_smiles = st.text_input("Substructure (SMILES)", placeholder="e.g. c1ccc2c(c1)ncn2")
    
    if st.button("🗑️ Reset Application"):
        for k in ["screening_done", "master_results", "tsne_png"]: st.session_state[k] = None
        st.rerun()

# --------------------------------------------
# 4. MAIN DASHBOARD & DATA ABSTRACTION
# --------------------------------------------
df_input = None
smiles_col = None

if not uploaded_file and not st.session_state.screening_done:
    st.title("🧬 IDO1 Discovery Tool")
    st.markdown("### Welcome. Please upload your molecular library in the sidebar to begin.")
    st.info("This tool predicts IDO1 activity using a ML QSAR model, results are provided only for compounds inside the model applicability domain.")
    

elif uploaded_file:
    ext = uploaded_file.name.split(".")[-1].lower()
    if ext == "csv":
        df_full = pd.read_csv(uploaded_file)
        # Abstraction Logic: Identify SMILES and drop metadata to clean the input
        cand = [c for c in df_full.columns if any(x in c.lower() for x in ["smile","smi","canon"])]
        smiles_col = cand[0] if cand else df_full.columns[0]
        # Keep only the SMILES column for the processing pipeline
        df_input = df_full[[smiles_col]].copy()
    elif ext == "sdf":
        suppl = Chem.ForwardSDMolSupplier(uploaded_file)
        df_input = pd.DataFrame([Chem.MolToSmiles(m) for m in suppl if m], columns=["smiles"])
        smiles_col = "smiles"
    else:
        df_input = pd.DataFrame([l.strip().decode() for l in uploaded_file], columns=["smiles"])
        smiles_col = "smiles"

    if not st.session_state.screening_done:
        st.title("🛡️ IDO1 Virtual Screening")
        st.success(f"✅ {len(df_input)} molecules loaded")
        st.dataframe(df_input.head(8), use_container_width=True)

# --------------------------------------------
# 5. PROCESSING PIPELINE
# --------------------------------------------
if uploaded_file and run_btn and df_input is not None:
    ensemble_model, train_df = load_assets()
    calc_mordred = Calculator(descriptors, ignore_3D=True)
    progress = st.progress(0); status = st.empty()

    # Step 1: Standardization & PhysChem Params
    status.text("Step 1/6: Standardizing molecules...")
    curated = []
    for smi in df_input[smiles_col]:
        mol = standardize_molecule(str(smi))
        if mol:
            d = {"ROMol": mol, "smiles": Chem.MolToSmiles(mol, canonical=True)}
            d.update(calc_lipinski_params(mol)) 
            curated.append(d)
    
    if not curated:
        st.error("Error: No valid molecules found.")
        st.stop()
        
    curated_df = pd.DataFrame(curated).drop_duplicates("smiles").reset_index(drop=True)
    progress.progress(20)

    # Step 2: Descriptors
    status.text("Step 2/6: Calculating Descriptors...")
    mordred_l, ecfp_l = [], []
    for i, mol in enumerate(curated_df["ROMol"]):
        ecfp_l.append(fp_to_array(mol))
        mordred_l.append(calc_mordred(mol).asdict())
        progress.progress(int(20 + (25 * i / len(curated_df))))
    
    mordred_df = pd.DataFrame(mordred_l).apply(pd.to_numeric, errors="coerce").fillna(0)
    ecfp_df = pd.DataFrame(ecfp_l).add_prefix("ecfp4_")
    X_ext_all = pd.concat([mordred_df, ecfp_df], axis=1)
    progress.progress(45)

    # Step 3: Domain of Applicability
    status.text("Step 3/6: Checking Domain of Applicability...")
    desc_cols = [c for c in X_ext_all.columns if c in train_df.columns]
    X_train = train_df[desc_cols].fillna(0.0)
    X_ext = X_ext_all[desc_cols].fillna(0.0)
    
    pca = PCA(n_components=min(20, len(desc_cols)), whiten=True, random_state=42)
    X_train_pca = pca.fit_transform(X_train)
    X_ext_pca = pca.transform(X_ext)
    thr = np.percentile(np.linalg.norm(X_train_pca, axis=1), 95)
    curated_df["Inside_DoA"] = (np.linalg.norm(X_ext_pca, axis=1) <= thr).astype(int)
    progress.progress(65)

    # Step 4: ML Prediction & ChEMBL Lookup
    status.text("Step 4/6: Running Predictions...")
    # Using the predict_detailed method from your custom Ensemble class
    probs, _ = ensemble_model.predict_detailed(X_ext)
    curated_df["Ensemble_Probability"] = probs
    curated_df["ChEMBL_ID"] = curated_df["smiles"].apply(get_chembl_id)
    progress.progress(85)

    # Step 5: Chemical Space Map
    status.text("Step 5/6: Generating Chemical Space Map...")
    tsne = TSNE(n_components=2, random_state=42)
    X_comb = np.vstack([X_train_pca[:500], X_ext_pca])
    tsne_res = tsne.fit_transform(X_comb)
    fig, ax = plt.subplots(figsize=(8,6))
    ax.scatter(tsne_res[:500,0], tsne_res[:500,1], c="#cbd5e0", alpha=0.5, label="Training")
    sc = ax.scatter(tsne_res[500:,0], tsne_res[500:,1], c=curated_df["Ensemble_Probability"], cmap="viridis", s=50, edgecolors='#2d3748', linewidth=0.5)
    plt.colorbar(sc, label="Active Probability")
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=200); st.session_state.tsne_png = buf.getvalue()

    st.session_state.master_results = curated_df
    st.session_state.screening_done = True
    st.rerun()

# --------------------------------------------
# 6. RESULTS VISUALIZATION
# --------------------------------------------
if st.session_state.screening_done and st.session_state.master_results is not None:
    master = st.session_state.master_results
    
    # Apply Dynamic Sidebar Filters
    mask = (master["Ensemble_Probability"] >= prob_threshold) & (master["Inside_DoA"] == 1)
    
    if use_lipinski:
        mask &= (master["MW"] <= max_mw)
        mask &= (master["LogP"] <= max_logp)
        mask &= (master["HBD"] <= max_hbd)
        mask &= (master["HBA"] <= max_hba)
    
    if substructure_smiles:
        p_sub = Chem.MolFromSmiles(substructure_smiles)
        if p_sub:
            mask &= master["ROMol"].apply(lambda x: x.HasSubstructMatch(p_sub))
    
    hits = master[mask].sort_values("Ensemble_Probability", ascending=False)
    
    st.title("🎯 IDO1 Screening Results")
    st.write(f"Identified **{len(hits)}** potential leads from **{len(master)}** processed molecules.")
    
    c_tab, c_map = st.columns([3, 2])
    with c_tab:
        st.header("📋 Lead Candidates")
        # Display refined columns including ChEMBL ID and PhysChem properties
        show_cols = ["smiles", "Ensemble_Probability", "ChEMBL_ID", "MW", "LogP", "HBD", "HBA"]
        st.dataframe(hits[show_cols], use_container_width=True)
        
        st.download_button("📥 Export CSV", hits.drop(columns=["ROMol"]).to_csv(index=False), "IDO1_Discovery_Results.csv")
        if not hits.empty:
            with tempfile.NamedTemporaryFile(suffix=".sdf", delete=False) as tmp:
                PandasTools.WriteSDF(hits, tmp.name, properties=list(hits.columns), molColName="ROMol")
                with open(tmp.name, "rb") as f:
                    st.download_button("📥 Export SDF", f.read(), "IDO1_Discovery_Results.sdf")
    
    with c_map:
        st.header("🗺️ Chemical Space Visualization")
        if st.session_state.tsne_png:
            st.image(st.session_state.tsne_png, use_container_width=True)
            st.caption("Grey: Training Set Distribution | Colored: Your Library (Probability Map)")
