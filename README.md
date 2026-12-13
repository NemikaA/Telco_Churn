# CM2604 — Telco Customer Churn Classification

End-to-end machine learning pipeline for predicting telecommunications customer churn on the IBM Telco Customer Churn dataset (`7,043` customers, `21` raw columns), covering:

1. **Task 1 — Exploratory Data Analysis (`eda.py`)**: Imputation of the 11 blank `TotalCharges` entries (`tenure == 0`) to `0.0` without dropping rows, summary statistics, class imbalance analysis, categorical churn breakdowns, and correlation analysis.
2. **Task 2 — Leak-Free Classification Pipeline (`model_pipeline.py`)**: Row-wise feature engineering (`TotalServices`, `HasAutoPay`), stratified 80/20 train-test split prior to preprocessing, `ColumnTransformer` + `Pipeline` workflows, and systematic comparison of **Baseline** vs. **Tuned & Imbalance-Aware** models across **KNN**, **Logistic Regression**, and **Random Forest** using 5-fold `StratifiedKFold` `GridSearchCV` and out-of-fold threshold optimization.
3. **Task 3 — AI Ethics & Subgroup Fairness Audit (`model_pipeline.py`)**: Disaggregated evaluation of the best tuned model (`Random Forest (Tuned)`) across `gender` and `SeniorCitizen` subgroups (`Count`, `Actual_Churn_Rate`, `Selection_Rate`, `Recall_TPR`, `FPR`, `F1_Score`).

---

## Project Structure

```text
Telco_Churn/
├── Telco_Customer_Churn/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── eda_plots/
│   ├── eda_1_churn_imbalance.png
│   ├── eda_2_numerical_density.png
│   ├── eda_3_categorical_impact.png
│   └── eda_4_correlation_heatmap.png
├── model_plots/
│   ├── fig_1_model_comparison.png
│   ├── fig_2_confusion_matrices.png
│   ├── fig_3_roc_pr_curves.png
│   ├── fig_4_feature_importance.png
│   └── fig_5_fairness_audit.png
├── eda.py
├── model_pipeline.py
├── main.py
├── requirements.txt
├── results_table.csv
├── fairness_audit.csv
├── run_summary.txt
└── README.md
```

---

## Setup & Usage

```bash
pip install -r requirements.txt
python main.py
```

Running `main.py` executes both `run_eda()` and `run_modeling_and_ethics()`, regenerates all 9 high-DPI (300 dpi) plots, exports `results_table.csv` and `fairness_audit.csv`, and writes the full stdout log to `run_summary.txt`.

---

## Key Results (Held-Out Test Set, `n = 1,409`)

### Model Performance Comparison

| Model | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| KNN (Baseline) | 0.50 | 0.7644 | 0.5597 | 0.5267 | 0.5427 | 0.7794 | 0.5185 | 880 | 155 | 177 | 197 |
| Logistic Regression (Baseline) | 0.50 | 0.8062 | 0.6593 | 0.5588 | 0.6049 | 0.8422 | 0.6348 | 927 | 108 | 165 | 209 |
| Random Forest (Baseline) | 0.50 | 0.7835 | 0.6146 | 0.4947 | 0.5481 | 0.8184 | 0.6023 | 919 | 116 | 189 | 185 |
| KNN (Tuned) | 0.36 | 0.7445 | 0.5130 | 0.7380 | 0.6053 | 0.8254 | 0.6106 | 773 | 262 | 98 | 276 |
| Logistic Regression (Tuned) | 0.50 | 0.7630 | 0.5403 | 0.7166 | 0.6161 | 0.8413 | 0.6285 | 807 | 228 | 106 | 268 |
| **Random Forest (Tuned)** | **0.50** | **0.7544** | **0.5247** | **0.7941** | **0.6319** | **0.8429** | **0.6534** | **766** | **269** | **77** | **297** |

### Subgroup Fairness Audit — `Random Forest (Tuned)`

| Attribute | Subgroup | Count | Actual Churn Rate | Selection Rate | Recall (TPR) | FPR | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gender` | Female | 687 | 0.2809 | 0.3959 | 0.7772 | 0.2470 | 0.6452 |
| `gender` | Male | 722 | 0.2507 | 0.4072 | 0.8122 | 0.2717 | 0.6189 |
| `SeniorCitizen` | No | 1187 | 0.2325 | 0.3547 | 0.7536 | 0.2338 | 0.5968 |
| `SeniorCitizen` | Yes | 222 | 0.4414 | 0.6532 | 0.9082 | 0.4516 | 0.7325 |

- **Gender**: Low disparities across all metrics (Selection Rate gap `0.0113`, Recall gap `0.0350`, FPR gap `0.0247`).
- **SeniorCitizen**: Higher selection rate (`0.6532` vs. `0.3547`) and FPR (`0.4516` vs. `0.2338`) reflect both a substantially higher base churn rate (`44.14%` vs. `23.25%`) and higher sensitivity (`0.9082` recall) for senior customers, warranting human-in-the-loop review and supportive (non-punitive) retention outreach.
