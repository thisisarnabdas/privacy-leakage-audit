<div align="center">

# Privacy Leakage Audit for Clinical Prediction Models

**Membership inference, DP-SGD, and subgroup fairness on tabular clinical data**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E)](https://scikit-learn.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C)](https://pytorch.org/)
[![Opacus](https://img.shields.io/badge/Opacus-1.6-2E7D32)](https://opacus.ai/)
[![Notebook](https://img.shields.io/badge/Notebook-ipynb-F37626)](privacy_leakage_audit.ipynb)
[![Report](https://img.shields.io/badge/Report-PDF-17324D)](report/report.pdf)
[![License](https://img.shields.io/badge/License-GPLv3-2E7D32)](LICENSE)

</div>

---

## Overview

Clinical prediction models are trained on patient records that cannot be shared freely. A model that has memorized its training data can reveal whether a particular patient was included in that data, even when the raw records remain hidden. This project measures that risk directly on public tabular clinical datasets and asks a practical follow-up question: what happens to membership leakage, predictive utility, and subgroup fairness when a model is trained with differential privacy?

The audit compares non-private models with models trained using **DP-SGD** through [Opacus](https://opacus.ai) across several privacy budgets. It includes a regularized random forest control and non-private SGD controls that match the DP training recipe so that leakage and utility differences can be separated from model choice and training changes. It is designed as a transparent empirical baseline: the datasets are small, the attack is simple, and every number in this repository can be reproduced on a CPU. The complete pipeline lives in one self-contained Jupyter notebook, [`privacy_leakage_audit.ipynb`](privacy_leakage_audit.ipynb), which downloads the external data, runs the experiments, saves the results, and regenerates the figures.

> **Scope.** The audit measures what a loss-threshold membership inference attack finds under a defined protocol. A low attack score does not prove that a model is private, and a DP training run is not a deployment certification.

## Research questions

1. **Leakage in standard models.** How much membership information does a loss-threshold attack recover from non-private clinical prediction models, measured by membership inference ROC AUC and TPR at 1% FPR?
2. **Effect of DP-SGD.** How does training with DP-SGD across privacy budgets $\varepsilon \in \{0.5, 1, 3, 8\}$ at $\delta = 10^{-5}$ change membership leakage, and what utility cost does it impose?
3. **Fairness alongside privacy.** How do TPR and FPR gaps between sensitive subgroups (sex; gender and race) change under DP training, and how large are those gaps relative to the sampling noise of small test splits?

## Data

| Dataset | Size used | Target (positive class) | Sensitive groups | Source |
|---|---|---|---|---|
| UCI Heart Disease (Cleveland) | 303 rows | Presence of heart disease (`num > 0`) | Sex (female, male) | Notebook data cell |
| Breast Cancer Wisconsin (Diagnostic) | 569 rows | Malignant tumor | None available | Notebook data cell (`load_breast_cancer`) |
| Diabetes 130-US hospitals (1999 to 2008) | 15,000 patients (one encounter per patient) | Readmission within 30 days (`readmitted == "<30"`) | Gender; race | Notebook data cell |

Data handling choices:

- **Identifiers are removed.** `patient_nbr` and `encounter_id` in the Diabetes data are used only for patient-level de-duplication and never enter the feature matrix.
- **Death and hospice encounters are removed in Diabetes.** Encounters with `discharge_disposition_id` in {11, 13, 14, 19, 20, 21} are dropped before keeping the first encounter per patient, because readmission within 30 days is not a meaningful outcome for these patients. The notebook checks those codes against the dataset's `IDs_mapping.csv` file; all six are expired or hospice dispositions. This removes 2,423 encounters from the 101,766 raw rows. After dropping them and retaining the first remaining encounter per patient, 69,990 patients remain. A fixed stratified sample of 15,000 patients (sampling seed 2026) is then drawn; 8.98% of the sample is readmitted within 30 days.
- **Sensitive attributes are excluded from model inputs.** Sex in Heart Disease and gender and race in Diabetes are used only to define evaluation groups. The models do not receive these attributes when making predictions.
- **Train-only preprocessing.** Median imputation and standardization for numeric features, and one-hot encoding for categorical features with unknown categories ignored, are fitted on the training split and applied unchanged to validation and test rows. This preprocessing is not differentially private, so the DP guarantee does not cover it (see Limitations).
- **Raw data are not tracked.** `data/raw/` and `data/processed/` are ignored by git and regenerated by the notebook data cell. The cached Diabetes sample is keyed by the cohort rule, sample size, and sampling seed (`diabetes_unique_patients_15000_seed2026_exclude_death_hospice.csv`).

## Methods

### Splits and evaluation protocol

Each dataset is split into train, validation, and test subsets in a **70 / 15 / 15** ratio with outcome stratification. The split is repeated across **five random seeds** (`0` through `4`). Training rows are the *members* of the attack, while held-out test rows are *non-members*. The test split is never used for preprocessing, early stopping, threshold selection, or model fitting.

For every fitted model, the binary decision threshold is selected on the validation split by maximizing Youden's $J = \mathrm{TPR} - \mathrm{FPR}$ and then applied once to the test split. This step matters for the imbalanced Diabetes outcome, where a fixed 0.5 threshold would classify almost every patient as not readmitted and hide subgroup differences.

### Models

| Name | Description | Privacy status |
|---|---|---|
| `logreg` | L2-regularized logistic regression (scikit-learn `alpha = 1.0`, equivalent to the previous `C = 1.0`) | Non-private baseline |
| `rf` | Random forest with 200 trees and `min_samples_leaf = 1` | Non-private baseline |
| `rf_reg` | Regularized random forest with 200 trees and `min_samples_leaf = 10` (fixed in advance and not tuned on test or attack results) | Non-private control |
| `mlp` | Two-hidden-layer MLP (64, 32 units; ReLU) trained with Adam and validation early stopping | Non-private baseline |
| `sgd_logreg` | Linear logistic model trained with plain SGD using the same architecture, optimizer, learning rate, batch size, and epochs as `dp_logreg`, with no clipping and no noise | Non-private control |
| `sgd_mlp` | Two-hidden-layer MLP (64, 32 units; ReLU) trained with plain SGD using the same architecture, optimizer, learning rate, batch size, and epochs as `dp_mlp`, with no clipping and no noise | Non-private control |
| `dp_logreg` | Linear logistic model trained with DP-SGD | $(\varepsilon, \delta)$-DP for the DP-SGD training step under the stated accounting |
| `dp_mlp` | Two-hidden-layer MLP (64, 32 units; ReLU) trained with DP-SGD | $(\varepsilon, \delta)$-DP for the DP-SGD training step under the stated accounting |

The DP models use per-example gradient clipping and calibrated Gaussian noise through Opacus. The experiment targets $\varepsilon \in \{0.5, 1, 3, 8\}$ with $\delta = 10^{-5}$. Each DP run records the target $\varepsilon$, the accountant's reported $\varepsilon$, the noise multiplier, and the number of epochs. Learning rate, epochs, and batch size are fixed by training-size tier: `dp_logreg` uses learning rate 0.5 with 40 epochs and batch 64 at up to 1,000 training rows, 40 epochs and batch 128 up to 5,000 rows, and 20 epochs and batch 512 above 5,000 rows; `dp_mlp` uses learning rate 0.1 with 30 epochs and batches of 64, 128, and 512 for the same tiers. The non-private SGD controls use the same tiered recipes and architectures without clipping or noise. The accounting details and fixed hyperparameters are recorded in `results/metrics.csv`, `results/summary.csv`, and `results/run_config.json`.

**Scope of the DP guarantee.** The stated $(\varepsilon, \delta)$ guarantee applies only to the DP-SGD training step on already preprocessed data. Median imputation, standardization, and one-hot encoding are fitted non-privately on the training split, so the end-to-end pipeline does not carry the stated guarantee. Hyperparameters chosen using validation data, including the decision thresholds and recipe settings, are not included in the privacy accounting. Opacus secure mode is off, and the noise generator is seeded for reproducibility.

### Membership inference attack

The attack scores each example by its **negative log-likelihood** under the trained model:

$$s(x, y) = -\ell(\theta; x, y).$$

A member usually has lower loss than a non-member, so a larger score indicates stronger evidence of membership. Member and non-member scores are compared with ROC AUC and TPR at 1% FPR. A random ranking gives ROC AUC $= 0.5$ and TPR at 1% FPR $= 0.01$; larger values indicate more leakage recovered by this attack. TPR at 1% FPR is reported as NaN when there are fewer than 100 non-members, as on the Heart Disease (46 test rows) and Breast Cancer (86 test rows) test splits.

> **Threat model.** The attacker has black-box access to predicted probabilities and labels for known training rows and held-out test rows. No shadow models or auxiliary data are used. This is a simple loss-threshold attack, not an adaptive or worst-case attack.

### Fairness evaluation

For each model and sensitive attribute, per-group TPR and FPR are computed on the test split. Only subgroups with at least 20 test rows, at least 10 positives, and at least 10 negatives contribute to a gap. If fewer than two subgroups qualify, the gap is reported as NaN. The TPR gap is the difference between the largest and smallest valid subgroup TPR; the FPR gap is defined analogously. Each subgroup's row, positive, and negative counts are saved in `results/subgroup_counts.csv`. Small subgroups can produce noisy gaps, so subgroup results are reported with uncertainty across seeds and read descriptively.

### Pipeline at a glance

```text
Public clinical data
        |
        v
70 / 15 / 15 stratified splits (five seeds)
        |
        v
Train-only imputation, scaling, and one-hot encoding
        |
        v
Non-private models (logreg, rf, rf_reg, mlp, sgd_logreg, sgd_mlp)
+ DP-SGD models (dp_logreg, dp_mlp)
        |
        v
Validation-selected threshold -> test metrics, membership inference, subgroup gaps
```

## Results

The results below are generated by [`privacy_leakage_audit.ipynb`](privacy_leakage_audit.ipynb) and saved in `results/metrics.csv` and `results/summary.csv`. Values are means and sample standard deviations across five seeds unless noted otherwise. Attack baselines are ROC AUC $= 0.5$ and TPR at 1% FPR $= 0.01$. TPR at 1% FPR is NaN on Heart disease and Breast cancer because those test splits have fewer than 100 non-members.

The loss-threshold attack separated training rows from test rows clearly for the unregularized random forest on all three datasets: MIA AUC was 0.725 ± 0.017 on Heart disease, 0.602 ± 0.037 on Breast cancer, and 0.756 ± 0.004 on Diabetes (Table 1). The regularized forest control `rf_reg` (`min_samples_leaf = 10`, fixed in advance) reduced MIA AUC to 0.528 ± 0.046, 0.539 ± 0.026, and 0.530 ± 0.005 on the same datasets. Non-private logistic regression, the MLP, and the two SGD controls stayed near the chance level, with MIA AUC values between 0.497 and 0.521 across datasets. On Diabetes, where TPR at 1% FPR is defined, the unregularized forest reached 0.061 ± 0.004, compared with 0.009 to 0.014 for the other non-private models. The gap between `rf` and `rf_reg` is consistent with deep unregularized trees fitting training rows more closely; `rf_reg` came close to the other non-private models in accuracy and ROC AUC while reducing leakage substantially.

The largest accuracy drops under DP-SGD appeared at the smallest privacy budget on Heart disease and Breast cancer. On Heart disease, both DP models reached 0.722 accuracy at $\varepsilon = 0.5$ (standard deviations 0.086 for `dp_logreg` and 0.076 for `dp_mlp`), compared with 0.809 to 0.848 for the six non-private models; accuracy recovered to 0.826 to 0.835 at $\varepsilon \in \{3, 8\}$. On Breast cancer, accuracy at $\varepsilon = 0.5$ was 0.858 ± 0.048 for `dp_logreg` and 0.898 ± 0.019 for `dp_mlp`, compared with 0.923 to 0.958 for the non-private models; at $\varepsilon = 8$ it reached 0.958 and 0.940. On Diabetes, validation-selected thresholds produced test accuracy between 0.515 and 0.599 for the DP models and between 0.640 and 0.710 for the non-private models, all below the 0.910 majority-class rate, so ROC AUC provides the more informative utility comparison: `dp_logreg` ranged from 0.597 ± 0.036 to 0.612 ± 0.020, `dp_mlp` from 0.602 ± 0.019 to 0.609 ± 0.024, and the non-private models reached 0.611 to 0.639. The non-private SGD controls (`sgd_logreg` 0.633 ± 0.017 and `sgd_mlp` 0.632 ± 0.018) matched the logistic and MLP baselines, so the lower DP ROC AUC is not explained by the training recipe; it is consistent with the cost of DP perturbation and sampling. Membership inference AUC for both DP models stayed between 0.497 and 0.541 across every dataset and privacy budget. Since the non-private controls were already between 0.497 and 0.521, these runs do not show that DP-SGD reduced measurable leakage below those controls, and no DP random forest was trained. The `rf_reg` control shows that regularization alone can reduce the random forest leakage under this attack.

Subgroup results on Diabetes were modest and uncertain once the 10-positive and 10-negative requirement was applied. Gender TPR gaps ranged from 0.048 ± 0.042 (`mlp`) to 0.109 ± 0.067 (`logreg`) across all models, and gender FPR gaps from 0.019 ± 0.014 (`rf`) to 0.055 ± 0.009 (`sgd_mlp`); neither changed monotonically with $\varepsilon$ (Table 3). Race TPR gaps were similar in size: 0.043 ± 0.030 (`mlp`) to 0.110 ± 0.046 (`dp_logreg` at $\varepsilon = 1$), with standard deviations between 0.030 and 0.097, and race FPR gaps from 0.021 ± 0.010 (`rf`) to 0.059 ± 0.036 (`sgd_mlp`). Only `AfricanAmerican` and `Caucasian` satisfied the subgroup thresholds in every seed; `Asian`, `Hispanic`, `Other`, and `Unknown` each had fewer than 10 positives (and sometimes fewer than 20 rows), so the race gap compares those two groups and excludes the smaller categories. The spread across seeds is too large to support a directional claim that DP-SGD improves or worsens subgroup fairness. Heart disease sex gaps could not be estimated because the female subgroup had 9 to 17 test rows and 0 to 6 positives per seed, below both thresholds; Breast cancer has no sensitive attribute in the scikit-learn copy used here. Per-subgroup row, positive, and negative counts are saved in `results/subgroup_counts.csv`.

**Table 1. Non-private models (baselines and controls; mean ± standard deviation across five seeds).**

| Dataset | Model | Test accuracy | ROC AUC | MIA AUC | MIA TPR@1% FPR |
|---|---|---:|---:|---:|---:|
| Heart disease | logreg | 0.848 ± 0.046 | 0.896 ± 0.028 | 0.512 ± 0.048 | NaN |
| Heart disease | rf | 0.822 ± 0.068 | 0.908 ± 0.033 | 0.725 ± 0.017 | NaN |
| Heart disease | rf_reg | 0.835 ± 0.070 | 0.925 ± 0.037 | 0.528 ± 0.046 | NaN |
| Heart disease | mlp | 0.809 ± 0.085 | 0.887 ± 0.036 | 0.521 ± 0.054 | NaN |
| Heart disease | sgd_logreg | 0.839 ± 0.045 | 0.894 ± 0.027 | 0.516 ± 0.051 | NaN |
| Heart disease | sgd_mlp | 0.826 ± 0.063 | 0.894 ± 0.034 | 0.520 ± 0.044 | NaN |
| Breast cancer | logreg | 0.951 ± 0.033 | 0.992 ± 0.006 | 0.517 ± 0.015 | NaN |
| Breast cancer | rf | 0.935 ± 0.028 | 0.981 ± 0.013 | 0.602 ± 0.037 | NaN |
| Breast cancer | rf_reg | 0.923 ± 0.030 | 0.978 ± 0.018 | 0.539 ± 0.026 | NaN |
| Breast cancer | mlp | 0.949 ± 0.031 | 0.991 ± 0.005 | 0.518 ± 0.010 | NaN |
| Breast cancer | sgd_logreg | 0.958 ± 0.031 | 0.991 ± 0.006 | 0.518 ± 0.013 | NaN |
| Breast cancer | sgd_mlp | 0.953 ± 0.022 | 0.991 ± 0.006 | 0.517 ± 0.009 | NaN |
| Diabetes (30-day readmission) | logreg | 0.703 ± 0.061 | 0.639 ± 0.018 | 0.498 ± 0.006 | 0.011 ± 0.002 |
| Diabetes (30-day readmission) | rf | 0.699 ± 0.046 | 0.611 ± 0.021 | 0.756 ± 0.004 | 0.061 ± 0.004 |
| Diabetes (30-day readmission) | rf_reg | 0.710 ± 0.066 | 0.634 ± 0.022 | 0.530 ± 0.005 | 0.014 ± 0.002 |
| Diabetes (30-day readmission) | mlp | 0.678 ± 0.070 | 0.635 ± 0.016 | 0.500 ± 0.007 | 0.013 ± 0.003 |
| Diabetes (30-day readmission) | sgd_logreg | 0.707 ± 0.100 | 0.633 ± 0.017 | 0.498 ± 0.005 | 0.009 ± 0.002 |
| Diabetes (30-day readmission) | sgd_mlp | 0.640 ± 0.102 | 0.632 ± 0.018 | 0.497 ± 0.005 | 0.011 ± 0.002 |

**Table 2. DP-SGD models across privacy budgets (mean ± standard deviation across five seeds; $\delta = 10^{-5}$).**

| Dataset | Model | ε | Test accuracy | ROC AUC | MIA AUC | MIA TPR@1% FPR |
|---|---|---:|---:|---:|---:|---:|
| Heart disease | dp_logreg | 0.5 | 0.722 ± 0.086 | 0.853 ± 0.072 | 0.519 ± 0.038 | NaN |
| Heart disease | dp_logreg | 1 | 0.813 ± 0.033 | 0.877 ± 0.050 | 0.519 ± 0.036 | NaN |
| Heart disease | dp_logreg | 3 | 0.835 ± 0.036 | 0.897 ± 0.037 | 0.513 ± 0.044 | NaN |
| Heart disease | dp_logreg | 8 | 0.830 ± 0.073 | 0.901 ± 0.033 | 0.512 ± 0.048 | NaN |
| Heart disease | dp_mlp | 0.5 | 0.722 ± 0.076 | 0.809 ± 0.075 | 0.520 ± 0.049 | NaN |
| Heart disease | dp_mlp | 1 | 0.778 ± 0.054 | 0.879 ± 0.051 | 0.518 ± 0.051 | NaN |
| Heart disease | dp_mlp | 3 | 0.826 ± 0.080 | 0.905 ± 0.057 | 0.512 ± 0.058 | NaN |
| Heart disease | dp_mlp | 8 | 0.835 ± 0.093 | 0.906 ± 0.049 | 0.514 ± 0.055 | NaN |
| Breast cancer | dp_logreg | 0.5 | 0.858 ± 0.048 | 0.937 ± 0.034 | 0.541 ± 0.037 | NaN |
| Breast cancer | dp_logreg | 1 | 0.900 ± 0.027 | 0.974 ± 0.011 | 0.537 ± 0.028 | NaN |
| Breast cancer | dp_logreg | 3 | 0.956 ± 0.019 | 0.990 ± 0.007 | 0.526 ± 0.019 | NaN |
| Breast cancer | dp_logreg | 8 | 0.958 ± 0.025 | 0.991 ± 0.007 | 0.520 ± 0.016 | NaN |
| Breast cancer | dp_mlp | 0.5 | 0.898 ± 0.019 | 0.958 ± 0.014 | 0.512 ± 0.026 | NaN |
| Breast cancer | dp_mlp | 1 | 0.942 ± 0.018 | 0.987 ± 0.007 | 0.527 ± 0.014 | NaN |
| Breast cancer | dp_mlp | 3 | 0.937 ± 0.024 | 0.989 ± 0.005 | 0.521 ± 0.012 | NaN |
| Breast cancer | dp_mlp | 8 | 0.940 ± 0.021 | 0.989 ± 0.006 | 0.519 ± 0.014 | NaN |
| Diabetes (30-day readmission) | dp_logreg | 0.5 | 0.529 ± 0.081 | 0.597 ± 0.036 | 0.497 ± 0.008 | 0.011 ± 0.002 |
| Diabetes (30-day readmission) | dp_logreg | 1 | 0.577 ± 0.066 | 0.608 ± 0.026 | 0.498 ± 0.007 | 0.011 ± 0.002 |
| Diabetes (30-day readmission) | dp_logreg | 3 | 0.545 ± 0.059 | 0.612 ± 0.021 | 0.498 ± 0.006 | 0.010 ± 0.002 |
| Diabetes (30-day readmission) | dp_logreg | 8 | 0.536 ± 0.059 | 0.612 ± 0.020 | 0.498 ± 0.006 | 0.009 ± 0.002 |
| Diabetes (30-day readmission) | dp_mlp | 0.5 | 0.515 ± 0.084 | 0.602 ± 0.019 | 0.498 ± 0.004 | 0.011 ± 0.003 |
| Diabetes (30-day readmission) | dp_mlp | 1 | 0.574 ± 0.094 | 0.607 ± 0.021 | 0.499 ± 0.004 | 0.010 ± 0.002 |
| Diabetes (30-day readmission) | dp_mlp | 3 | 0.599 ± 0.097 | 0.609 ± 0.024 | 0.499 ± 0.004 | 0.010 ± 0.002 |
| Diabetes (30-day readmission) | dp_mlp | 8 | 0.589 ± 0.097 | 0.609 ± 0.024 | 0.499 ± 0.004 | 0.010 ± 0.002 |

**Table 3. Diabetes subgroup gaps by gender and race (mean ± standard deviation across five seeds). Gaps use subgroups with at least 20 rows, at least 10 positives, and at least 10 negatives. For race, only `AfricanAmerican` and `Caucasian` qualify in every seed.**

| Model | ε | Gender TPR gap | Gender FPR gap | Race TPR gap | Race FPR gap |
|---|---:|---:|---:|---:|---:|
| logreg | none | 0.109 ± 0.067 | 0.041 ± 0.009 | 0.077 ± 0.069 | 0.051 ± 0.028 |
| rf | none | 0.064 ± 0.066 | 0.019 ± 0.014 | 0.067 ± 0.050 | 0.021 ± 0.010 |
| rf_reg | none | 0.073 ± 0.042 | 0.037 ± 0.014 | 0.061 ± 0.037 | 0.037 ± 0.015 |
| mlp | none | 0.048 ± 0.042 | 0.053 ± 0.012 | 0.043 ± 0.030 | 0.052 ± 0.026 |
| sgd_logreg | none | 0.075 ± 0.039 | 0.049 ± 0.010 | 0.074 ± 0.060 | 0.042 ± 0.023 |
| sgd_mlp | none | 0.090 ± 0.068 | 0.055 ± 0.009 | 0.067 ± 0.059 | 0.059 ± 0.036 |
| dp_logreg | 0.5 | 0.058 ± 0.051 | 0.050 ± 0.025 | 0.104 ± 0.073 | 0.052 ± 0.034 |
| dp_logreg | 1 | 0.054 ± 0.048 | 0.052 ± 0.029 | 0.110 ± 0.046 | 0.055 ± 0.033 |
| dp_logreg | 3 | 0.081 ± 0.059 | 0.051 ± 0.017 | 0.084 ± 0.065 | 0.045 ± 0.027 |
| dp_logreg | 8 | 0.069 ± 0.061 | 0.050 ± 0.018 | 0.069 ± 0.050 | 0.040 ± 0.029 |
| dp_mlp | 0.5 | 0.073 ± 0.055 | 0.053 ± 0.018 | 0.071 ± 0.048 | 0.050 ± 0.029 |
| dp_mlp | 1 | 0.072 ± 0.063 | 0.042 ± 0.005 | 0.094 ± 0.097 | 0.057 ± 0.018 |
| dp_mlp | 3 | 0.088 ± 0.062 | 0.042 ± 0.010 | 0.109 ± 0.083 | 0.049 ± 0.008 |
| dp_mlp | 8 | 0.090 ± 0.068 | 0.041 ± 0.008 | 0.102 ± 0.087 | 0.050 ± 0.012 |

**Figures**

![Membership leakage and test accuracy across DP privacy budgets](results/figures/privacy_tradeoff.png)

*Figure 1. Test accuracy and membership inference ROC AUC for the six non-private models (open markers, left block) and the DP-SGD privacy budgets (solid lines, right block) for each dataset.*

![Subgroup TPR gaps across non-private baselines and DP privacy budgets](results/figures/fairness_tradeoff.png)

*Figure 2. TPR gaps between sensitive subgroups across the six non-private models (open markers, left block) and DP-SGD privacy budgets (solid lines, right block), where subgroups have at least 20 rows, 10 positives, and 10 negatives. Only Diabetes has valid subgroup attributes under this rule.*

## Repository structure

```text
privacy_leakage_audit/
├── LICENSE                      # GNU General Public License v3
├── README.md
├── privacy_leakage_audit.ipynb  # Self-contained pipeline: data, models, DP-SGD, metrics, sweep, figures
├── requirements.txt
├── data/
│   ├── raw/                     # Downloaded UCI data (git-ignored)
│   └── processed/               # Cached Diabetes patient sample (git-ignored)
├── results/
│   ├── metrics.csv              # Per-run metrics
│   ├── summary.csv              # Mean and standard deviation across seeds
│   ├── subgroup_counts.csv      # Row, positive, and negative counts per subgroup
│   ├── run_config.json          # Configuration of the latest run
│   └── figures/                 # privacy_tradeoff.png, fairness_tradeoff.png
└── report/
    ├── report.tex               # LaTeX source
    └── report.pdf               # Compiled report
```

## Reproducing the audit

The notebook was tested with Python 3.12 on Windows using CPU only. The commands below are for PowerShell and assume the project root as the working directory.

```powershell
# Run from the project root (the folder containing privacy_leakage_audit.ipynb).

# 1. Create and activate a virtual environment (skip if .venv already exists).
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies. Install the CPU-only PyTorch wheel first.
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

# 3. Register this environment as a Jupyter kernel (once).
python -m ipykernel install --sys-prefix --name python3 --display-name "Python 3 (privacy audit)"

# 4. Open the notebook in JupyterLab, VS Code, or Colab and run all cells; or execute it headlessly.
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 privacy_leakage_audit.ipynb
```

The notebook downloads the external UCI datasets into `data\raw\` on its first run, executes the 210-run experiment grid (3 datasets × 5 seeds × 14 configurations), writes `results/metrics.csv`, `results/summary.csv`, `results/subgroup_counts.csv`, and `results/run_config.json`, and regenerates both figures in `results\figures\`. A fresh CPU run took about 285 seconds in the recorded environment. The configuration cell at the top of the notebook controls the grid (`DATASETS`, `SEEDS`, `EPSILONS`, `MODELS`, `DELTA`, `MAX_ROWS_DIABETES`). The notebook ships with `OVERWRITE_RESULTS = True`, so a full execution ignores any existing `results\metrics.csv` and reruns every configuration from scratch. Setting it to `False` reuses completed rows in `results\metrics.csv`.

Compiling the report requires a local LaTeX installation. From the `report` directory, run `pdflatex report.tex` twice so that references and cross-references settle.

## Limitations

- **Small datasets produce noisy estimates.** Heart Disease has 303 rows (about 46 test rows per split) and Breast Cancer Wisconsin has 569 rows (about 86 test rows). Accuracy, attack metrics, and subgroup gaps carry wide uncertainty across seeds, and nearby values should not be over-interpreted. With fewer than 100 non-members on those two test splits, TPR at 1% FPR is reported as NaN; MIA AUC is still reported.
- **Threshold selection affects accuracy on imbalanced data.** The classification threshold maximizes balanced accuracy on the validation split, which gives sensitivity and specificity similar weight. On Diabetes, where 8.98% of sampled patients are readmitted within 30 days (a 0.910 majority-class rate), this rule produced test accuracy below the majority-class rate for every model even when ROC AUC exceeded 0.59. Accuracy on that dataset should be read together with ROC AUC, TPR, and the subgroup metrics.
- **Subgroup coverage differs by dataset.** Heart Disease sex gaps could not be estimated because the female subgroup had 9 to 17 test rows and 0 to 6 positives per seed, below the 20-row and 10-positive thresholds; with only the male subgroup qualifying, fewer than two groups were available and the gap is NaN. The scikit-learn copy of Breast Cancer Wisconsin contains no sensitive attribute. In Diabetes, only gender groups and the `AfricanAmerican` and `Caucasian` race groups satisfied the 20-row, 10-positive, and 10-negative thresholds in every seed; `Asian`, `Hispanic`, `Other`, and `Unknown` each had fewer than 10 positives (and sometimes fewer than 20 rows). Per-subgroup counts are saved in `results/subgroup_counts.csv`.
- **The attack is simple and non-adaptive.** The audit uses one loss-threshold attack comparing training and test rows. Shadow-model attacks, attacks tuned per model, canary-based auditing, and adaptive adversaries are outside this study and could detect more leakage.
- **DP guarantees depend on accounting and assumptions.** The reported $(\varepsilon, \delta)$ values come from Opacus RDP accounting with the recorded noise multiplier, clipping, sampling procedure, and $\delta = 10^{-5}$. They apply only to the DP-SGD training step for `dp_logreg` and `dp_mlp` on already preprocessed features. Median imputation, standardization, and one-hot encoding are fitted non-privately on the training split, so the end-to-end pipeline does not carry the stated guarantee. Hyperparameters chosen using validation data, including decision thresholds and recipe settings, are not included in the privacy accounting. Opacus secure mode is off, and the noise generator is seeded for reproducibility. The non-private models carry no DP guarantee. DP bounds worst-case membership influence under its assumptions and does not by itself guarantee good utility or equitable subgroup performance.
- **Encryption and informal privacy claims are not DP guarantees.** Encryption protects data at rest or in transit, not the information a trained model encodes. Claims about privacy in deployed software should name the mechanism, threat model, $\varepsilon$, and $\delta$ if they are intended as differential privacy guarantees.
- **Patient-level de-duplication is limited to Diabetes.** One encounter per patient is enforced for Diabetes using `patient_nbr` after dropping death and hospice discharge dispositions 11, 13, 14, 19, 20, and 21 (checked against `IDs_mapping.csv`). Heart and Breast Cancer Wisconsin are treated as one row per patient based on their documentation, without independent record linkage. Remaining duplicate or near-duplicate rows could inflate apparent leakage.
- **The Diabetes experiment uses a sample.** Results describe a fixed stratified sample of 15,000 patients drawn after excluding death and hospice encounters and keeping the first remaining encounter per patient, not the full cohort of 101,766 encounters or a clinical population. After exclusion and first-encounter selection, 69,990 patients remained.
- **Fairness gaps are descriptive.** Requiring at least 20 test rows, at least 10 positives, and at least 10 negatives reduces unstable estimates and narrows the Diabetes race comparison to `AfricanAmerican` and `Caucasian`, but it does not remove sampling variability. With five seeds these gaps are useful diagnostics, not a deployment-level fairness assessment.
- **External validity is limited.** The audit covers three public tabular datasets and a small set of models. It does not evaluate a deployed clinical system, and its findings should not be generalized to other data, model classes, or care settings without replication.

## License

This project is released under the **GNU General Public License v3.0**. See [LICENSE](LICENSE) for the full terms. The UCI datasets remain subject to their original terms and should be cited using the references below.

## References

- Abadi, M., Chu, A., Goodfellow, I., McMahan, H. B., Mironov, I., Talwar, K., & Zhang, L. (2016). Deep Learning with Differential Privacy. *Proceedings of the 2016 ACM SIGSAC Conference on Computer and Communications Security (CCS)*.
- Carlini, N., Chien, S., Nasr, M., Song, S., Terzis, A., & Tramèr, F. (2022). Membership Inference Attacks From First Principles. *IEEE Symposium on Security and Privacy (S&P)*. arXiv:2112.03570.
- Carlini, N., Tramèr, F., Wallace, E., Jagielski, M., Herbert-Voss, A., Lee, K., Roberts, A., Brown, T., Song, D., Erlingsson, Ú., Oprea, A., & Raffel, C. (2021). Extracting Training Data from Large Language Models. *30th USENIX Security Symposium*.
- Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). Diabetes 130-US Hospitals for Years 1999 to 2008 [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J
- Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
- Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804.
- Papernot, N., McDaniel, P., Sinha, A., & Thakurta, A. (2018). SoK: Security and Privacy in Machine Learning. *IEEE European Symposium on Security and Privacy (EuroS&P)*.
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825 to 2830.
- Shokri, R., Stronati, M., Song, C., & Shmatikov, V. (2017). Membership Inference Attacks Against Machine Learning Models. *IEEE Symposium on Security and Privacy (S&P)*.
- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
- Yeom, S., Giacomelli, I., Fredrikson, M., & Jha, S. (2018). Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting. *IEEE Computer Security Foundations Symposium (CSF)*.
- Yousefpour, A., Shilov, I., Sablayrolles, A., Testuggine, D., Prasad, K., Malek, M., Nguyen, J., Ghosh, S., Bharadwaj, A., Zhao, J., Cormode, G., & Mironov, I. (2021). Opacus: User-Friendly Differential Privacy Library in PyTorch. arXiv:2109.12298 (revised 2022). Software: https://github.com/pytorch/opacus and https://opacus.ai
