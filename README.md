<div align="center">

# Syk-QSAR-RL-Interpretability

### End-to-End QSAR Modeling, Reinforcement Learning Reproduction & Mechanistic SHAP Interpretability for Novel Syk Kinase Inhibitors

[![Course](https://img.shields.io/badge/Course-Computational%20Drug%20Design%20(Winter%201404)-0F4C81?style=flat-square)](https://github.com/AlirezaLashkar/Syk-QSAR-RL-Interpretability)
[![University](https://img.shields.io/badge/Sharif%20University%20of%20Technology-CE%20Dept.-0D9488?style=flat-square)](https://github.com/AlirezaLashkar/Syk-QSAR-RL-Interpretability)
[![Stacking R2](https://img.shields.io/badge/Stacking%20QSAR%20Test%20R²-0.780-16A34A?style=flat-square)](notebooks/Predictive_model.ipynb)
[![Novelty](https://img.shields.io/badge/RL%20Structural%20Novelty-96.5%25-7C3AED?style=flat-square)](notebooks/Property_analysis.ipynb)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP%20%2B%20RDKit%20SAR-EA580C?style=flat-square)](notebooks/Syk_Interpretability.ipynb)

*Final Project for **Computational Drug Design** — Instructed by **Dr. Mahmood Kalemati***  
*Department of Computer Engineering, Sharif University of Technology · Winter 1404 (2026)*

</div>

---

## Overview

**Spleen Tyrosine Kinase (Syk)** is an intracellular tyrosine kinase central to immune-receptor signaling and inflammatory cascades, making it a high-value therapeutic target in autoimmune, allergic, and inflammatory disorders (such as immune thrombocytopenia).

This repository comprises two tightly integrated parts:

1. **Full Pipeline Reproduction & Engineering Fixes** of Zavadskaya et al. (*Journal of Cheminformatics*, April 2025 — *"Integrating QSAR Modelling with Reinforcement Learning for Novel Syk Inhibitor Discovery"*):
   - Curating `3,176` ChEMBL Syk inhibitors (`pIC50 ∈ [4.21, 10.52]`)
   - Benchmarking **5 molecular representations** (`ECFP`, `MAP4`, `PubChem`, `MACCS`, `mol2vec`)
   - Hyperparameter-tuning and stacking **Random Forest + XGBoost + SVR** with a `LinearRegression` meta-learner (**`Test R² = 0.780`**, **`Test MSE = 0.268`**)
   - Evaluating **114 RL-generated (`FREED++`)** candidates against drug-likeness, synthetic accessibility, Brenk toxicophore filters, and ChEMBL structural novelty (**`96.5%` novel**)
   - Providing an interactive SMILES $\rightarrow$ $\text{IC}_{50}$ prediction tool (`IC50_predictor.ipynb`)
2. **Original Creative Extension — Mechanistic SAR & SHAP Interpretability (`Syk_Interpretability.ipynb`):**
   - Opening the black-box QSAR predictor with **exact `shap.TreeExplainer` values** and **RDKit substructure mapping**
   - Identifying activating vs. inhibiting pharmacophoric ECFP bits (`bit_504`, `bit_464`, `bit_490`, `bit_926`, `bit_1250`)
   - Pinpointing and mechanistically explaining the strongest **Activity Cliff** (`Tanimoto = 0.592`, `pIC50 gap = 3.641`) in terms of Syk kinase binding-pocket interactions

---

## Table of Contents

- [Repository Structure](#repository-structure)
- [1. Data Curation & Molecular Representations](#1-data-curation--molecular-representations)
- [2. Predictive QSAR Modeling (Optuna + Stacking Ensemble)](#2-predictive-qsar-modeling-optuna--stacking-ensemble)
- [3. RL Molecular Generation (`FREED++`) & Drug-Likeness Analysis](#3-rl-molecular-generation-freed--drug-likeness-analysis)
- [4. Creative Extension: SHAP Interpretability & Activity Cliff SAR](#4-creative-extension-shap-interpretability--activity-cliff-sar)
- [5. Reproduction Challenges & Engineering Fixes](#5-reproduction-challenges--engineering-fixes)
- [6. Reports & Interactive Predictor](#6-reports--interactive-predictor)
- [Getting Started](#getting-started)
- [Author & References](#author--references)

---

## Repository Structure

```text
Syk-QSAR-RL-Interpretability/
├── notebooks/
│   ├── Data_processing.ipynb            # ChEMBL IC50→pIC50 normalization, deduplication, & IQR outlier filtering
│   ├── Molecules_representation.ipynb   # 5-way molecular descriptor benchmark (ECFP, MAP4, PubChem, MACCS, mol2vec)
│   ├── Predictive_model.ipynb           # Baseline + Optuna-tuned models & final Stacking Regressor
│   ├── Generation_analysis.ipynb        # FREED++ fragment-based RL generation workflow analysis
│   ├── Property_analysis.ipynb          # QED, SAscore, Lipinski Ro5, Brenk alerts, & Tanimoto novelty analysis
│   ├── IC50_predictor.ipynb             # Interactive ipywidgets SMILES → IC50 (nM) predictor
│   └── Syk_Interpretability.ipynb       # Creative extension: SHAP TreeExplainer, RDKit bit mapping, & Activity Cliffs
├── data/
│   ├── syk_raw_dataset.csv              # Raw ChEMBL Syk bioactivity records
│   ├── processed_df.csv                 # Curated 3,176 molecules (Smiles, IC50, pIC50)
│   ├── all_mols.csv                     # Literature active molecules reference set
│   ├── promising_inhibitors.csv         # 114 filtered RL-generated inhibitor candidates
│   └── SHAP_summary_table.csv           # Top-10 SHAP-ranked ECFP bits & prevalence statistics
├── outputs/
│   └── figures/
│       ├── Figure_A1.jpg                # pIC50 distribution across curated ChEMBL dataset
│       ├── predicted_vs_experimental.png# Stacking Regressor parity plot (Train vs Test)
│       ├── Figure_5.jpg                 # Physicochemical property KDEs: Generated vs ChEMBL
│       ├── Figure_A5.jpg                # Pairwise Tanimoto similarity histogram
│       ├── Figure_A6.jpg                # QED & SAscore distributions of generated candidates
│       ├── shap_summary_beeswarm.png    # SHAP beeswarm plot (top 20 ECFP bits)
│       ├── shap_top20_bar.png           # Mean |SHAP| global feature importance bar chart
│       ├── shap_activity_cliff.png      # Activity Cliff SHAP difference (Mol A vs Mol B)
│       └── shap_waterfall_top_mol.png   # Single-molecule waterfall explanation (pIC50 7.37 → 10.04)
├── docs/
│   ├── Syk_Reproduction_Report.pdf      # Complete Persian technical reproduction report (11 pages)
│   └── SHAP_Interpretability_Report.pdf # Creative SHAP & SAR interpretability report (8 pages)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 1. Data Curation & Molecular Representations

- **Curation (`Data_processing.ipynb`):** Raw ChEMBL Syk bioactivity records were standardized to nanomolar $\text{IC}_{50}$, converted to $\text{pIC}_{50} = -\log_{10}(\text{IC}_{50} \times 10^{-9})$, deduplicated, and filtered using the $[Q_1 - 1.5\cdot\text{IQR},\ Q_3 + 1.5\cdot\text{IQR}]$ rule, yielding **`3,176` curated molecules** spanning $\text{pIC}_{50} \in [4.21,\ 10.52]$.

<p align="center">
  <img src="outputs/figures/Figure_A1.jpg" alt="pIC50 distribution across curated Syk dataset" width="62%"/>
</p>

- **Molecular Representation Benchmark (`Molecules_representation.ipynb`):** Five structural representations were evaluated under 5-fold cross-validation (`SVR`). **2048-bit ECFP (radius = 2)** achieved the strongest predictive signal and was selected for downstream QSAR modeling:

| Representation | Dimensionality | CV $R^2$ ↑ | CV MSE ↓ | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **ECFP (Morgan, $r=2$)** | `2048-bit` | **`0.72 ± 0.01`** | **`0.34 ± 0.01`** | **Selected for QSAR** (matches original paper) |
| **MAP4** | `2048-dim` | `0.69 ± 0.01` | `0.38 ± 0.02` | Strong second-best circular fingerprint |
| **PubChem Fingerprints** | `881-bit` | `0.62 ± 0.02` | `0.47 ± 0.03` | Encountered occasional featurization errors |
| **MACCS Keys** | `166-bit` | `0.60 ± 0.01` | `0.49 ± 0.02` | Insufficient bit capacity for fine SAR |
| **mol2vec** | `300-dim` | `0.47 ± 0.02` | `0.66 ± 0.03` | Weakest; depends on external pretrained `model_300dim.pkl` |

---

## 2. Predictive QSAR Modeling (Optuna + Stacking Ensemble)

Using an 80/20 split (`2,540` train / `636` test molecules) over the `3,176 × 2,048` ECFP matrix, four regression families were benchmarked before and after **Optuna** hyperparameter optimization, followed by a 5-fold **Stacking Regressor** (`RandomForest + SVR + XGBoost` with a `LinearRegression` meta-estimator):

| Model | CV $R^2$ | CV MSE | Train $R^2$ | Test $R^2$ ↑ | Test MSE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `HGBM` (baseline) | `0.70 ± 0.03` | `0.37 ± 0.04` | `0.8755` | `0.7055` | `0.3789` |
| `RandomForest` (baseline) | `0.69 ± 0.03` | `0.38 ± 0.04` | `0.9554` | `0.7287` | `0.3490` |
| `XGBoost` (baseline) | `0.70 ± 0.02` | `0.38 ± 0.03` | `0.9318` | `0.6967` | `0.3902` |
| `SVR` (baseline) | `0.71 ± 0.04` | `0.36 ± 0.05` | `0.8744` | `0.7138` | `0.3682` |
| `HGBM` (Optuna-tuned) | `0.70 ± 0.03` | `0.38 ± 0.04` | `0.8928` | `0.7092` | `0.3741` |
| `RandomForest` (Optuna-tuned) | `0.67 ± 0.03` | `0.41 ± 0.03` | `0.8085` | `0.6928` | `0.3953` |
| `XGBoost` (Optuna-tuned) | `0.72 ± 0.03` | `0.35 ± 0.03` | `0.9816` | `0.7188` | `0.3618` |
| `SVR` (Optuna-tuned) | `0.74 ± 0.04` | `0.32 ± 0.05` | `0.9793` | `0.7482` | `0.3239` |
| **`Stacking Regressor` (Final)** | **`0.74 ± 0.02`** | **`0.33 ± 0.02`** | `0.9782` | **`0.7799`** | **`0.2685`** |

<p align="center">
  <img src="outputs/figures/predicted_vs_experimental.png" alt="Predicted vs Experimental pIC50 parity plot" width="66%"/>
</p>

---

## 3. RL Molecular Generation (`FREED++`) & Drug-Likeness Analysis

To explore chemical space beyond fixed screening libraries ($\sim 10^{60}$ drug-like compounds), the pipeline couples the QSAR predictor as a reward signal inside **FREED++** (*Fragment-based REinforced Drug Design++*, Yang et al., NeurIPS 2021) alongside **QED**, **SAscore**, **Lipinski's Rule of 5**, and **Brenk toxicophore filters**.

Analyzing the `114` curated promising candidates (`promising_inhibitors.csv`) against filtered active ChEMBL Syk ligands (`pIC50 > 7.4`) in `Property_analysis.ipynb`:

| Metric | Value | Interpretation |
| :--- | :---: | :--- |
| **Promising Filtered Candidates** | **`114`** | Satisfy high predicted $\text{pIC}_{50}$, $\text{QED} > 0.67$, $\text{SAscore} < 6$, $\ge 3/4$ Lipinski, `0` toxicophores |
| **ChEMBL Pairwise Comparisons** | **`15,507`** | Tanimoto similarity checks (`ECFP`, 2048-bit) |
| **High Similarity ($\text{Tanimoto} \ge 0.8$)** | `4` (`3.5%`) | Minor overlap with known ChEMBL actives |
| **Structurally Novel ($\text{Tanimoto} < 0.8$)** | **`110` (`96.5%`)** | Confirms genuine *de novo* chemical space exploration |

<p align="center">
  <img src="outputs/figures/Figure_5.jpg" alt="Physicochemical property KDEs comparing generated molecules vs ChEMBL" width="49%"/>
  <img src="outputs/figures/Figure_A6.jpg" alt="QED and SAscore distributions of generated candidates" width="49%"/>
</p>

<p align="center">
  <img src="outputs/figures/Figure_A5.jpg" alt="Pairwise Tanimoto similarity distribution against ChEMBL actives" width="58%"/>
</p>

---

## 4. Creative Extension: SHAP Interpretability & Activity Cliff SAR

While the original Zavadskaya et al. (2025) paper reported predictive accuracy without explaining *why* a compound is predicted active or inactive, **`Syk_Interpretability.ipynb`** turns the QSAR model into an actionable **Structure–Activity Relationship (SAR)** discovery engine using exact **`shap.TreeExplainer`** attributions on the tuned `XGBRegressor` base learner (`Test R² = 0.7424`, `Test MSE = 0.3143`, `Expected Base Value = 7.3711 pIC50`) across `302` test molecules.

### Global Substructure Attribution (Top 10 of 2048 ECFP Bits)

| Rank | ECFP Bit | Mean \|SHAP\| | Effect Direction | Prevalence (`302` sample) |
| :---: | :---: | :---: | :---: | :---: |
| **1** | **`bit_504`** | **`0.19721`** | **INHIBITING ↓** | `24.2%` (`73/302`) |
| **2** | `bit_464` | `0.07466` | ACTIVATING ↑ | `17.9%` (`54/302`) |
| **3** | `bit_490` | `0.07431` | ACTIVATING ↑ | `7.6%` (`23/302`) |
| **4** | `bit_926` | `0.07252` | ACTIVATING ↑ | `66.2%` (`200/302`) |
| **5** | `bit_1250` | `0.07091` | ACTIVATING ↑ | `9.3%` (`28/302`) |
| **6** | `bit_1866` | `0.06390` | ACTIVATING ↑ | `61.9%` (`187/302`) |
| **7** | `bit_1114` | `0.05961` | ACTIVATING ↑ | `37.4%` (`113/302`) |
| **8** | `bit_1171` | `0.04647` | ACTIVATING ↑ | `19.5%` (`59/302`) |
| **9** | `bit_1019` | `0.03937` | ACTIVATING ↑ | `46.4%` (`140/302`) |
| **10** | `bit_1452` | `0.03682` | ACTIVATING ↑ | `92.1%` (`278/302`) |

<p align="center">
  <img src="outputs/figures/shap_summary_beeswarm.png" alt="SHAP Beeswarm plot of top 20 ECFP bits" width="52%"/>
  <img src="outputs/figures/shap_top20_bar.png" alt="Mean absolute SHAP ranking of top 20 ECFP bits" width="46%"/>
</p>

### Mechanistic SAR & Activity Cliff Discovery

- **Strongest Activity Cliff Found (`Tanimoto = 0.592`, `pIC50 gap = 3.641`):**
  - **Molecule A (Active, `pIC50 = 8.658`):** Shares the `trifluoromethyl-pyrimidine + methylphenyl` core, but carries a **`phenyl sulfonamide carboxylic acid`** group capable of forming polar/H-bond interactions (consistent with `Lys458` / `Asp512` in the Syk binding pocket).
  - **Molecule B (Weak, `pIC50 = 5.017`):** Substitutes a bulky lipophilic **`dimethylamino-naphthalene`** group (linked to `bit_504`), introducing steric clash inside the binding pocket.
  - Every one of the top-10 SHAP difference bits points in favor of **Molecule A** (led by `bit_807` with $\Delta\text{SHAP} \approx 0.197$).
- **Single-Molecule Waterfall Explanation:** For the most potent test molecule (`NC(=O)c1ncc(N[C@@H]2CCCC[C@@H]2N)cc1Nc1cccc(C(F)(F)F)n1`, true $\text{pIC}_{50} = 9.3010$, predicted $= 10.0364$), SHAP traces the $+2.67$ $\text{pIC}_{50}$ boost above the $7.37$ baseline directly to its **cyclohexyl-diamine** and **fluoropyridine** motifs.

<p align="center">
  <img src="outputs/figures/shap_activity_cliff.png" alt="Activity Cliff SHAP difference between Molecule A and Molecule B" width="50%"/>
  <img src="outputs/figures/shap_waterfall_top_mol.png" alt="SHAP waterfall plot for top active Syk inhibitor" width="48%"/>
</p>

---

## 5. Reproduction Challenges & Engineering Fixes

Reproducing the published repository required resolving several upstream reproducibility gaps (detailed in [`docs/Syk_Reproduction_Report.pdf`](docs/Syk_Reproduction_Report.pdf)):

| Upstream Issue | Cause | Fix Applied |
| :--- | :--- | :--- |
| Hardcoded Google Colab paths | `/content/drive/MyDrive/...` private paths | Converted to clean local relative paths |
| `PyCaret` incompatibility | `PyCaret` unsupported on Python 3.12 | Re-implemented benchmark manually with `scikit-learn` `KFold` CV |
| Missing `stacking_regressor.joblib` | Trained checkpoint omitted from upstream repo | Retrained from scratch in `Predictive_model.ipynb` (`Test R² = 0.780`) |
| `ref_alpha` typo in `XGBRegressor` | Typo in upstream parameter dictionary | Corrected to `reg_alpha=0.037` |
| Missing `tox_alerts.txt` | Stored only on authors' private Drive | Replaced with RDKit `FilterCatalog` (`Brenk`) & TeachOpenCADD SMARTS |
| Missing `FREED++` intermediate CSVs | `Base_FREED++.csv` / `Basic_Starting_fragment_*.csv` unpublished | Documented gap & reproduced downstream filtering using `promising_inhibitors.csv` |

---

## 6. Reports & Interactive Predictor

- **Technical Reports (`docs/`):**
  - [`Syk_Reproduction_Report.pdf`](docs/Syk_Reproduction_Report.pdf) — Full 11-page walkthrough of data curation, representation comparison, Stacking QSAR, `FREED++` analysis, and reproducibility audit.
  - [`SHAP_Interpretability_Report.pdf`](docs/SHAP_Interpretability_Report.pdf) — 8-page creative research report covering SHAP `TreeExplainer`, RDKit substructure visualizations, Activity Cliff mechanism, and waterfall analysis.
- **Interactive $\text{IC}_{50}$ Predictor (`notebooks/IC50_predictor.ipynb`):**
  - Loads the trained Stacking Regressor (`Models/stacking_regressor.joblib`) and exposes an `ipywidgets` UI to predict Syk $\text{IC}_{50}$ (nM) from any input SMILES string (validated against reference clinical Syk inhibitors **Fostamatinib** and **Entospletinib**).

---

## Getting Started

```bash
git clone https://github.com/AlirezaLashkar/Syk-QSAR-RL-Interpretability.git
cd Syk-QSAR-RL-Interpretability
pip install -r requirements.txt
```

### Recommended Execution Order
1. **`notebooks/Data_processing.ipynb`** — Inspects raw ChEMBL records and produces `processed_df.csv`.
2. **`notebooks/Molecules_representation.ipynb`** — Generates molecular fingerprints (`df_fp.csv`) and benchmarks 5 representations.
3. **`notebooks/Predictive_model.ipynb`** — Trains baseline/tuned models and saves `stacking_regressor.joblib`.
4. **`notebooks/Property_analysis.ipynb`** — Evaluates drug-likeness (`QED`, `SAscore`, Lipinski, Brenk) and ChEMBL Tanimoto novelty.
5. **`notebooks/Syk_Interpretability.ipynb`** — Runs exact SHAP attributions, RDKit substructure highlighting, and Activity Cliff discovery.
6. **`notebooks/IC50_predictor.ipynb`** — Interactive SMILES $\rightarrow$ $\text{IC}_{50}$ inference widget.

*(Note: When running notebooks directly from `notebooks/`, point data/model paths to `../data/` or run from the repository root with matching `Data/` / `Models/` directories.)*

---

## Author & References

- **Author:** **Alireza Lashkarbolooki** — M.Sc. Student in Bioinformatics, Sharif University of Technology  
  [Portfolio](https://alirezalashkar.github.io/) · [GitHub](https://github.com/AlirezaLashkar) · [LinkedIn](https://www.linkedin.com/in/alireza-lashkarbolooki)
- **Course:** Computational Drug Design (Winter 1404 / 2026), instructed by **Dr. Mahmood Kalemati**, Department of Computer Engineering, Sharif University of Technology.

### Key References
1. Zavadskaya, A. et al. (2025). *Integrating QSAR Modelling with Reinforcement Learning for Novel Syk Inhibitor Discovery*. Journal of Cheminformatics.
2. Yang, K. et al. (2021). *Hit and Lead Discovery with Explorative RL and Fragment-based Molecule Generation (FREED++)*. NeurIPS.
3. Lundberg, S. M. & Lee, S. I. (2017). *A Unified Approach to Interpreting Model Predictions (SHAP)*. NeurIPS.
4. Rogers, D. & Hahn, M. (2010). *Extended-Connectivity Fingerprints*. J. Chem. Inf. Model., 50(5), 742–754.
5. Akiba, T. et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework*. KDD.
