# A Reproducible Hierarchical Virtual Screening Framework Integrating Scaffold-Aware Machine Learning, Ensemble Docking, and Molecular Dynamics: Application to IDO1
Elisabetta Grazia Tomarchioᵃᵇ, Rocco Buccheriᵃ, Antonio Rescifinaᵃ\
ᵃ*Department of Drug and Health Sciences, University of Catania, Viale A. Doria 6, 95125, Catania, Italy*\
ᵇ*Department of Biomedical and Biotechnological Sciences, University of Catania, Via Santa Sofia 97, 95123 Catania, Italy*

## Instructions for Reproducing Model Training and Predictions

This repository contains the data and scripts required to reproduce the training of the machine learning models and to perform predictions using the final ensemble model.

---

## Repository Structure

The repository is organized into several folders corresponding to the main stages of the workflow.

**Please note. Due to GitHub's 100 MB file size restriction, the following files have been compressed into .zip format and should be extracted before use:**
* /app/models/WeightedEnsembleClassifier.zip
* /notebook/models/WeightedEnsembleClassifier.zip

### `ML models/training/`

This folder contains the scripts used to train the individual machine learning models and to construct the final ensemble classifier. Each algorithm is implemented in a dedicated script, and an additional script is provided for building the weighted ensemble model from the trained base learners.

---

### `ML models/training/Y_randomization/`

This folder contains scripts used to perform **Y-randomization experiments**, including full retraining of the models with randomized labels. These experiments are computationally demanding and may require significant runtime depending on the number of repetitions performed.

---

### `ML models/prediction/`

This folder contains the script used to generate predictions with the trained ensemble model. The script reads an input dataset containing the required molecular descriptors and outputs predicted classes and probabilities for each compound.

---

### `database/`

The dataset used for model development is provided in multiple stages:

- **Raw dataset prior to data curation**  
  `IDO1_database_no_curation.csv`

- **Curated dataset obtained after the data curation workflow**  
  `IDO1_database_curated.csv`

- **Training and test sets derived from the curated dataset**

These files allow users either to directly reproduce the model training or to start from earlier stages of the data preparation process.

A script is provided to split the curated dataset into training and test sets:

`split_dataset.py`

Two splitting strategies are implemented:

- **Scaffold-based split**, which separates molecules according to their Bemis–Murcko scaffolds
- **Random split**, which randomly partitions the dataset

---

### `notebooks/`

This folder contains a complete Jupyter notebook implementing the full workflow, including:

- Data curation  
- Feature generation and preparation  
- Prediction using the ensemble model  

The notebook can be executed from start to finish to reproduce the entire pipeline.

Alternatively, users may stop after the data curation stage in order to regenerate the curated dataset and then retrain the models using the scripts provided in the `training/` folder.

---

### `app/`

This folder contains a **Streamlit application** that allows users to perform predictions on new datasets (SDF files or CSV files containing a SMILES column) through a graphical user interface.

#### Running the application

1. Install the required dependencies
2. Install **Streamlit**
3. Run the following command from the repository root:

```bash
streamlit run IDO1_VS_streamlit_app.py
```

This command will automatically open a browser page containing the graphical interface, allowing users to upload datasets and run predictions interactively.

---
### `docking_analysis/`
The folder contains all input and output files used for molecular docking analysis.
* In the case of single docked molecules, the output file is named *docked.pdb*.
* In the case of virtual screening, the output files are contained in the “outputs” subfolder and named *molecule_1, molecule_2, ..., molecule_N*.
* The *log.txt* files contain the textual output of GNINA with the *CNN score* and *CNNaffinity* values expressed.
---

## Typical Workflow

A typical workflow to reproduce the study is:

1. Use the provided **curated and pre-split dataset** to directly retrain the models using the scripts in `training/`.

2. Alternatively, reproduce the **entire data curation process** using the notebook in `notebooks/`, then generate a curated dataset and split it using the provided splitting script.

3. Train the individual models and construct the **ensemble classifier** using the scripts in `training/`.

4. Generate predictions on external datasets using the script in `prediction/`.

5. Optionally perform **Y-randomization experiments** using the scripts in `Y_randomization/` to assess model robustness.

---

## Environment and Dependencies

It is strongly recommended to create a **dedicated Conda environment** before running the scripts.

Example setup:

```bash
conda create -n ido1_env python=3.10
conda activate ido1_env
pip install -r requirements.txt
```

If the Streamlit application is used, ensure that **Streamlit** is installed in the environment.

---

## Computational Environment

All experiments were conducted on a **Linux operating system**.

Model training and Y-randomization experiments can be computationally intensive depending on dataset size and the number of repetitions performed. Users attempting to reproduce the full set of experiments should ensure that adequate computational resources are available.

Typical configurations may include:

- CPU: AMD EPYC processors  
- Multiple CPU cores for parallel processing  
- Optional GPU acceleration depending on the algorithm used

## Citation
If you find this article useful in your own research please cite:\
**A Reproducible Hierarchical Virtual Screening Framework Integrating Scaffold-Aware Machine Learning, Ensemble Docking, and Molecular Dynamics: Application to IDO1**\
Elisabetta Grazia Tomarchio, Rocco Buccheri, and Antonio Rescifina\
J. Chem. Inf. Model. 2026, 66, 12, 7003–7020; https://doi.org/10.1021/acs.jcim.6c00967