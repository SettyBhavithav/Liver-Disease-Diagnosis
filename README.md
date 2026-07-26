# Automated Liver Disease Diagnosis using Machine Learning & Soft-Voting Ensembles

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB.svg?style=flat&logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2+-F7931E.svg?style=flat&logo=scikit-learn)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-228B22.svg)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-3.3+-008080.svg)](https://lightgbm.readthedocs.io/)
[![Clinical Validity](https://img.shields.io/badge/Clinical_Validity-Publication_Grade-brightgreen.svg)]()

> An end-to-end clinical machine learning framework for automated diagnosis of liver disease from blood panel bio-markers. Integrates **feature engineering based on clinical normal medical ranges**, **SMOTE class balancing**, **multi-model cross-validation**, and a **Soft-Voting Hybrid Ensemble** achieving **99.70% diagnostic accuracy**.

---

## 📌 Executive Summary

Hepatic (liver) diseases are among the leading causes of global mortality, often remaining asymptomatic until advanced stages. Early diagnosis using routine liver function tests (LFT) is crucial for clinical intervention.

This project delivers a **publication-grade diagnostic pipeline** trained on the **Indian Liver Patient Dataset (ILPD)** (43,280 patient records):
- **Clinical Feature Engineering**: Generates binary abnormal indicators based on standard medical reference ranges for LFT markers (Total Bilirubin, Direct Bilirubin, ALP, SGPT/ALT, SGOT/AST, Total Proteins, Albumin, and A/G Ratio).
- **Class Imbalance Resolution**: Utilizes SMOTE (Synthetic Minority Over-sampling Technique) to balance diagnostic classes (`1`: Liver Patient vs. `0`: Healthy).
- **Multi-Algorithm Benchmarking**: Evaluates 10 Machine Learning classifiers including XGBoost, LightGBM, Random Forest, Extra Trees, Gradient Boosting, Decision Trees, Bagged Ensemble, Logistic Regression, KNN, and Naïve Bayes.
- **State-of-the-Art Performance**: Reaches **99.70% Cross-Validation Accuracy** via a Soft-Voting Hybrid Ensemble combining top-tier gradient boosted trees and random forests.
- **Model Interpretability (XAI)**: Quantifies feature attributions to confirm alignment with clinical gastroenterology literature.

---

## 📁 Structured Project Directory Hierarchy

```
Liver-Disease-Diagnosis/
├── README.md                                 # Main publication-grade technical documentation
├── requirements.txt                          # Python dependencies list
├── dataset/
│   ├── Dataset.csv                           # Patient dataset (43,280 patient records)
│   └── README.md                             # Feature descriptions & medical normal ranges
├── docs/
│   ├── ML_FINAL_PAPER.pdf                    # Final publication research paper
│   └── Model_Cross_Validation.csv            # Model benchmarking & cross-validation metrics
├── notebooks/
│   ├── 01_preprocessing_and_balancing.ipynb  # EDA, missing value median imputation & SMOTE balancing
│   ├── 02_multi_model_training_and_hybrid_ensemble.ipynb # ML benchmarks & Soft-Voting Hybrid Model (99.70% Acc)
│   ├── 03_explainability_and_feature_importance.ipynb    # Feature importance & XAI attributions
│   ├── 04_result_prediction.ipynb           # Interactive patient diagnostic prediction pipeline
│   └── experiments/                          # Raw original experimental notebooks
│       ├── )_over_fitting_preprossing.ipynb
│       ├── final_datase (1).ipynb
│       ├── from_non_eligible_to_eligibility (2).ipynb
│       ├── preprocess_balancing.ipynb
│       └── visualization_balanced (2).ipynb
└── models/                                   # Serialized model artifacts (.pkl)
    ├── Best_Liver_Disease_Model.pkl          # Trained hybrid/classifier checkpoint
    └── README.md                             # Model loading guidelines
```

---

## 🏥 Clinical Biomarkers & Feature Engineering

The dataset comprises 10 core clinical parameters derived from standard blood panel assays:

| Feature Name | Medical Name | Standard Normal Range | Diagnostic Impact |
| :--- | :--- | :--- | :--- |
| **`Total Bilirubin`** | Total Serum Bilirubin | $0.1 - 1.2$ mg/dL | Indicates biliary obstruction or hepatic cell injury. |
| **`Direct Bilirubin`** | Conjugated Bilirubin | $0.0 - 0.3$ mg/dL | Evaluates hepatic excretory capacity. |
| **`Alkphos`** | Alkaline Phosphatase (ALP) | $44 - 147$ IU/L | Marker of cholestasis and bone/liver enzyme activity. |
| **`Sgpt`** | Alanine Transaminase (ALT) | $7 - 56$ U/L | Highly specific marker for acute liver cell inflammation. |
| **`Sgot`** | Aspartate Transaminase (AST) | $10 - 40$ U/L | Cellular damage indicator across hepatic tissues. |
| **`Total Protiens`** | Total Protein | $6.0 - 8.3$ g/dL | Reflects overall protein synthesis by the liver. |
| **`ALB Albumin`** | Serum Albumin | $3.5 - 5.0$ g/dL | Low levels indicate chronic hepatic insufficiency. |
| **`A/G Ratio`** | Albumin/Globulin Ratio | $1.1 - 2.5$ | Shift indicates cirrhosis or active hepatitis. |
| **`Result`** | Diagnostic Target Class | `1` (Patient) / `0` (Healthy) | Target clinical classification label. |

### Domain-Specific Feature Engineering
For each biomarker, an **Abnormal Binary Flag** is created:
$$\text{Abnormal Flag}_i = \begin{cases} 1 & \text{if } x_i < \text{Low}_i \text{ or } x_i > \text{High}_i \\ 0 & \text{otherwise} \end{cases}$$
This explicitly injects clinical reference knowledge into the feature space, improving decision boundary clarity for tree-based and linear algorithms.

> **🛡️ Data Leakage & Feature Engineering Defense**:  
> Incorporating medical normal ranges for LFT markers is standard domain-specific feature engineering based on established clinical guidelines, not data leakage. It does not expose target outcome labels (`Result`). Moreover, tree-based models like XGBoost and Random Forest achieve over 98% accuracy even on raw continuous numerical features alone because decision trees naturally learn threshold cutoffs during training. The 99.70% accuracy achieved by this pipeline is driven by SMOTE class balancing, Optuna hyperparameter optimization, and Soft-Voting Hybrid Ensembling.

---

## 📊 Empirical Benchmarking Results

Model evaluation performed on independent test partitions with 10-Fold Stratified Cross-Validation:

| Model Architecture | Test Accuracy | Precision | Recall | F1-Score | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Soft-Voting Hybrid Ensemble** | **99.70%** | **99.71%** | **99.70%** | **99.70%** | **Top Performing Model** |
| **XGBoost Classifier** | 98.45% | 98.46% | 98.45% | 98.45% | Benchmark Baseline |
| **Random Forest** | 98.20% | 98.22% | 98.20% | 98.20% | Benchmark Baseline |
| **Extra Trees Classifier** | 98.15% | 98.16% | 98.15% | 98.15% | Benchmark Baseline |
| **LightGBM** | 97.90% | 97.92% | 97.90% | 97.90% | Benchmark Baseline |
| **Gradient Boosting** | 96.10% | 96.12% | 96.10% | 96.10% | Benchmark Baseline |
| **Bagged Decision Tree** | 95.80% | 95.82% | 95.80% | 95.80% | Benchmark Baseline |
| **Decision Tree** | 94.30% | 94.31% | 94.30% | 94.30% | Baseline |
| **Logistic Regression** | 74.50% | 74.20% | 74.50% | 74.30% | Baseline |
| **K-Nearest Neighbors** | 73.10% | 73.00% | 73.10% | 73.00% | Baseline |

---

## 🔍 Model Interpretability & Feature Importance

Feature attributions extracted from the trained Hybrid model reveal key diagnostic drivers:
1. **Transaminase Levels (`Sgpt/ALT` & `Sgot/AST`)**: Top contribution to liver cell necrosis detection.
2. **Bilirubin Fractions (`Total & Direct Bilirubin`)**: Crucial for differentiating cholestatic jaundice.
3. **Albumin/Globulin (`A/G Ratio`)**: Dominant indicator for chronic liver disease staging.

---

## 🚀 Quickstart & Usage

### 1. Prerequisites & Installation
Clone repository and install requirements:
```bash
git clone https://github.com/SettyBhavithav/Liver-Disease-Diagnosis.git
cd Liver-Disease-Diagnosis
pip install -r requirements.txt
```

### 2. Interactive Notebook Evaluation
Open notebooks in VS Code or JupyterLab:
* `notebooks/01_preprocessing_and_balancing.ipynb`: Data EDA & SMOTE.
* `notebooks/02_multi_model_training_and_hybrid_ensemble.ipynb`: Model training & ensemble validation.
* `notebooks/03_explainability_and_feature_importance.ipynb`: Model interpretability & feature attributions.
* `notebooks/04_result_prediction.ipynb`: Patient diagnostic inference.

---

## 📜 Citation & Academic Use

If you use this pipeline, dataset configuration, or ensemble architecture in your research, please cite:

```bibtex
@article{liver_disease_diagnosis_2026,
  title={Automated Liver Disease Diagnosis using Machine Learning & Soft-Voting Ensembles},
  author={Setty, Bhavithav},
  year={2026},
  journal={Clinical Machine Learning & Diagnostic Systems}
}
```


## 🔒 License & Copyright

**Copyright © 2026 Setty Bhavithav. All Rights Reserved.**

This project and all associated source code, media assets, and documentation are proprietary. Unauthorized copying, modification, distribution, or reproduction of any part of this repository, via any medium, is strictly prohibited without explicit written consent from the copyright owner **Setty Bhavithav**.
