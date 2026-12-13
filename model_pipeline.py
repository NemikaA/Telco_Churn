"""Task 2: Classification Pipeline & Task 3: AI Ethics Fairness Audit."""

import json
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
DEFAULT_DATA_PATH = Path("Telco_Customer_Churn") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_PLOT_DIR = Path("model_plots")

ADDON_SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

NUMERIC_COLS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "TotalServices",
    "HasAutoPay",
]


def load_and_prepare_data(data_path: str | Path = DEFAULT_DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load dataset and apply deterministic, row-wise (zero-leakage) cleaning and feature engineering."""
    df = pd.read_csv(data_path)

    # Drop identifier for privacy and modeling hygiene
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Coerce TotalCharges to numeric and impute tenure == 0 blanks with 0.0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    # Map SeniorCitizen to categorical string labels
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # Row-wise feature engineering (zero data leakage)
    df["TotalServices"] = (df[ADDON_SERVICE_COLS] == "Yes").sum(axis=1)
    df["HasAutoPay"] = (
        df["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False).astype(int)
    )

    # Binary target mapping
    y = df["Churn"].map({"No": 0, "Yes": 1}).astype(int)
    X = df.drop(columns=["Churn"])
    return X, y


def build_preprocessors(categorical_cols: list[str]) -> tuple[ColumnTransformer, ColumnTransformer]:
    """Build leak-free ColumnTransformers for distance/linear models and tree ensembles."""
    scaled_preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ],
        verbose_feature_names_out=False,
    )

    tree_preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ],
        verbose_feature_names_out=False,
    )

    return scaled_preprocessor, tree_preprocessor


def evaluate_model(
    name: str,
    y_true: pd.Series,
    y_proba: np.ndarray,
    threshold: float = 0.50,
) -> dict:
    """Compute classification metrics and confusion matrix counts at the given threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "Model": name,
        "Threshold": round(float(threshold), 4),
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1-Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_true, y_proba)), 4),
        "PR-AUC": round(float(average_precision_score(y_true, y_proba)), 4),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def optimize_threshold_cv(
    estimator: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> tuple[float, float]:
    """Optimize F1 decision threshold strictly on out-of-fold training probabilities."""
    oof_proba = cross_val_predict(
        estimator, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    thresholds = np.linspace(0.20, 0.70, 51)
    best_thresh = 0.50
    best_f1 = -1.0
    for thresh in thresholds:
        preds = (oof_proba >= thresh).astype(int)
        score = f1_score(y_train, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return round(best_thresh, 4), round(float(best_f1), 4)


def run_fairness_audit(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    attributes: list[str],
) -> pd.DataFrame:
    """Compute subgroup fairness metrics on the held-out test set."""
    rows = []
    for attr in attributes:
        for group_val in sorted(X_test[attr].unique()):
            mask = (X_test[attr] == group_val).to_numpy()
            y_true_g = y_test.to_numpy()[mask]
            y_pred_g = y_pred[mask]
            tn, fp, fn, tp = confusion_matrix(y_true_g, y_pred_g, labels=[0, 1]).ravel()
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            rows.append(
                {
                    "Attribute": attr,
                    "Subgroup": str(group_val),
                    "Count": int(mask.sum()),
                    "Actual_Churn_Rate": round(float(y_true_g.mean()), 4),
                    "Selection_Rate": round(float(y_pred_g.mean()), 4),
                    "Recall_TPR": round(float(tpr), 4),
                    "FPR": round(float(fpr), 4),
                    "F1_Score": round(float(f1_score(y_true_g, y_pred_g, zero_division=0)), 4),
                }
            )
    return pd.DataFrame(rows)


def save_plots(
    results_df: pd.DataFrame,
    predictions: dict[str, dict],
    y_test: pd.Series,
    lr_coef_df: pd.DataFrame,
    rf_imp_df: pd.DataFrame,
    fairness_df: pd.DataFrame,
    best_model_name: str,
    plot_dir: Path,
) -> None:
    """Generate and save all 5 high-DPI (300 dpi) evaluation and ethics plots."""
    plot_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # ------------------------------------------------------------------
    # Fig 1: Grouped Bar Chart of Model Performance Metrics
    # ------------------------------------------------------------------
    metrics_to_plot = ["Recall", "Precision", "F1-Score", "ROC-AUC"]
    melted = results_df.melt(
        id_vars="Model",
        value_vars=metrics_to_plot,
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    sns.barplot(
        data=melted,
        x="Model",
        y="Score",
        hue="Metric",
        palette="viridis",
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2, rotation=90)
    ax.set_title(
        "Model Performance Comparison: Baseline vs. Tuned & Imbalance-Aware",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0.0, 1.08)
    ax.tick_params(axis="x", rotation=18)
    ax.legend(title="Metric", loc="upper right", ncol=4, frameon=True)
    fig.tight_layout()
    fig.savefig(plot_dir / "fig_1_model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2: 2x3 Confusion Matrix Grid (Baseline top, Tuned bottom)
    # ------------------------------------------------------------------
    cm_order = [
        "KNN (Baseline)",
        "Logistic Regression (Baseline)",
        "Random Forest (Baseline)",
        "KNN (Tuned)",
        "Logistic Regression (Tuned)",
        "Random Forest (Tuned)",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))
    for idx, model_name in enumerate(cm_order):
        ax = axes[idx // 3, idx % 3]
        y_pred = predictions[model_name]["y_pred"]
        thresh = predictions[model_name]["threshold"]
        cm = confusion_matrix(y_test, y_pred)
        cmap = "Blues" if idx < 3 else "Greens"
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            cbar=False,
            xticklabels=["Pred No", "Pred Yes"],
            yticklabels=["Actual No", "Actual Yes"],
            annot_kws={"size": 12, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(f"{model_name}\n(Threshold = {thresh:.2f})", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("True Label", fontsize=10)
    fig.suptitle(
        "Confusion Matrices on Held-Out Test Set (Top: Baseline | Bottom: Tuned)",
        fontsize=15,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(plot_dir / "fig_2_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 3: Side-by-Side ROC & Precision-Recall Curves (All 6 Models)
    # ------------------------------------------------------------------
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14.5, 6.0))
    colors = {
        "KNN (Baseline)": "#8da0cb",
        "Logistic Regression (Baseline)": "#fc8d62",
        "Random Forest (Baseline)": "#66c2a5",
        "KNN (Tuned)": "#1f78b4",
        "Logistic Regression (Tuned)": "#e31a1c",
        "Random Forest (Tuned)": "#33a02c",
    }
    linestyles = {
        "KNN (Baseline)": "--",
        "Logistic Regression (Baseline)": "--",
        "Random Forest (Baseline)": "--",
        "KNN (Tuned)": "-",
        "Logistic Regression (Tuned)": "-",
        "Random Forest (Tuned)": "-",
    }

    for model_name in cm_order:
        y_proba = predictions[model_name]["y_proba"]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = roc_auc_score(y_test, y_proba)
        ax_roc.plot(
            fpr,
            tpr,
            label=f"{model_name} (AUC = {roc_auc:.3f})",
            color=colors[model_name],
            linestyle=linestyles[model_name],
            linewidth=2.0,
        )

        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)
        ax_pr.plot(
            rec,
            prec,
            label=f"{model_name} (AP = {pr_auc:.3f})",
            color=colors[model_name],
            linestyle=linestyles[model_name],
            linewidth=2.0,
        )

    ax_roc.plot([0, 1], [0, 1], "k:", linewidth=1.2, label="Random Chance (AUC = 0.500)")
    ax_roc.set_title("ROC Curves (Test Set)", fontsize=13, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate", fontsize=11)
    ax_roc.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax_roc.legend(loc="lower right", fontsize=8.8, frameon=True)

    baseline_prevalence = float(y_test.mean())
    ax_pr.axhline(
        baseline_prevalence,
        color="k",
        linestyle=":",
        linewidth=1.2,
        label=f"Churn Prevalence ({baseline_prevalence:.3f})",
    )
    ax_pr.set_title("Precision-Recall Curves (Test Set)", fontsize=13, fontweight="bold")
    ax_pr.set_xlabel("Recall", fontsize=11)
    ax_pr.set_ylabel("Precision", fontsize=11)
    ax_pr.legend(loc="upper right", fontsize=8.8, frameon=True)

    fig.suptitle(
        "Discrimination Performance: ROC and Precision-Recall Curves",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(plot_dir / "fig_3_roc_pr_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 4: Side-by-Side Feature Importance (Top 12 Tuned LR & Top 12 Tuned RF)
    # ------------------------------------------------------------------
    fig, (ax_lr, ax_rf) = plt.subplots(1, 2, figsize=(16, 6.8))

    top12_lr = lr_coef_df.head(12).iloc[::-1]
    lr_colors = ["#d95f02" if c > 0 else "#1b9e77" for c in top12_lr["Coefficient"]]
    ax_lr.barh(top12_lr["Feature"], top12_lr["Coefficient"], color=lr_colors)
    ax_lr.axvline(0, color="black", linewidth=0.9)
    ax_lr.set_title("Top 12 Tuned Logistic Regression\nLog-Odds Coefficients", fontsize=12.5, fontweight="bold")
    ax_lr.set_xlabel("Coefficient (+ Increases Churn Risk, - Reduces Risk)", fontsize=10)

    top12_rf = rf_imp_df.head(12).iloc[::-1]
    ax_rf.barh(top12_rf["Feature"], top12_rf["Importance"], color="#4C72B0")
    ax_rf.set_title("Top 12 Tuned Random Forest\nGini Feature Importances", fontsize=12.5, fontweight="bold")
    ax_rf.set_xlabel("Mean Decrease in Impurity (Gini Importance)", fontsize=10)

    fig.suptitle(
        "Model Interpretability: Key Predictors of Telco Customer Churn",
        fontsize=15,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(plot_dir / "fig_4_feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 5: Subgroup Fairness Audit Bar Chart (gender & SeniorCitizen)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
    fair_metrics = ["Actual_Churn_Rate", "Selection_Rate", "Recall_TPR", "FPR", "F1_Score"]
    pretty_names = {
        "Actual_Churn_Rate": "Actual Churn",
        "Selection_Rate": "Selection Rate",
        "Recall_TPR": "Recall (TPR)",
        "FPR": "FPR",
        "F1_Score": "F1-Score",
    }

    for ax, attr in zip(axes, ["gender", "SeniorCitizen"]):
        sub = fairness_df[fairness_df["Attribute"] == attr].melt(
            id_vars="Subgroup",
            value_vars=fair_metrics,
            var_name="Metric",
            value_name="Value",
        )
        sub["Metric"] = sub["Metric"].map(pretty_names)
        sns.barplot(data=sub, x="Metric", y="Value", hue="Subgroup", palette="Set2", ax=ax)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=8.5, padding=2)
        title_attr = "Gender" if attr == "gender" else "Senior Citizen Status"
        ax.set_title(f"Fairness Metrics by {title_attr}", fontsize=12.5, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Rate / Score", fontsize=10.5)
        ax.set_ylim(0.0, 1.08)
        ax.tick_params(axis="x", rotation=15)
        ax.legend(title=title_attr, frameon=True)

    fig.suptitle(
        f"Task 3 AI Ethics Fairness Audit — {best_model_name} (Test Set)",
        fontsize=14.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(plot_dir / "fig_5_fairness_audit.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_modeling_and_ethics(
    data_path: str | Path = DEFAULT_DATA_PATH,
    plot_dir: str | Path = DEFAULT_PLOT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Task 2 classification experiments and Task 3 fairness audit."""
    plot_dir = Path(plot_dir)

    print("\n" + "=" * 72)
    print("TASK 2: CLASSIFICATION PIPELINE (BASELINE VS. TUNED & IMBALANCE-AWARE)")
    print("=" * 72)

    X, y = load_and_prepare_data(data_path)
    categorical_cols = [c for c in X.columns if c not in NUMERIC_COLS]

    # Stratified 80/20 split BEFORE any scaling, encoding, or threshold tuning
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train set: {X_train.shape[0]:,} rows | Churn rate: {y_train.mean() * 100:.2f}%")
    print(f"Test set : {X_test.shape[0]:,} rows | Churn rate: {y_test.mean() * 100:.2f}%")
    print(f"Engineered features: TotalServices, HasAutoPay (total raw+engineered cols: {X.shape[1]})")

    scaled_preprocessor, tree_preprocessor = build_preprocessors(categorical_cols)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results = []
    predictions = {}
    best_params_summary = {}

    # ------------------------------------------------------------------
    # Experimental Setting 1: Baseline Models (threshold = 0.50)
    # ------------------------------------------------------------------
    baselines = [
        (
            "KNN (Baseline)",
            Pipeline([("prep", scaled_preprocessor), ("clf", KNeighborsClassifier())]),
        ),
        (
            "Logistic Regression (Baseline)",
            Pipeline(
                [
                    ("prep", scaled_preprocessor),
                    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        (
            "Random Forest (Baseline)",
            Pipeline(
                [
                    ("prep", tree_preprocessor),
                    ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
                ]
            ),
        ),
    ]

    for name, pipe in baselines:
        pipe.fit(X_train, y_train)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.50).astype(int)
        results.append(evaluate_model(name, y_test, y_proba, threshold=0.50))
        predictions[name] = {"y_proba": y_proba, "y_pred": y_pred, "threshold": 0.50}

    # ------------------------------------------------------------------
    # Experimental Setting 2: Tuned & Imbalance-Aware Models (5-fold Stratified CV)
    # ------------------------------------------------------------------
    # 1) KNN (Tuned)
    knn_pipe = Pipeline([("prep", scaled_preprocessor), ("clf", KNeighborsClassifier())])
    knn_grid = GridSearchCV(
        estimator=knn_pipe,
        param_grid={
            "clf__n_neighbors": [7, 15, 25, 35, 45],
            "clf__weights": ["uniform", "distance"],
            "clf__metric": ["euclidean", "manhattan"],
        },
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )
    knn_grid.fit(X_train, y_train)
    knn_best = knn_grid.best_estimator_
    knn_thresh, knn_oof_f1 = optimize_threshold_cv(knn_best, X_train, y_train, cv)
    knn_proba = knn_best.predict_proba(X_test)[:, 1]
    knn_pred = (knn_proba >= knn_thresh).astype(int)
    results.append(evaluate_model("KNN (Tuned)", y_test, knn_proba, threshold=knn_thresh))
    predictions["KNN (Tuned)"] = {"y_proba": knn_proba, "y_pred": knn_pred, "threshold": knn_thresh}
    best_params_summary["KNN (Tuned)"] = {
        "cv_scoring": "roc_auc",
        "best_cv_score": round(float(knn_grid.best_score_), 4),
        "best_params": knn_grid.best_params_,
        "oof_optimal_threshold": knn_thresh,
        "oof_f1_at_threshold": knn_oof_f1,
    }

    # 2) Logistic Regression (Tuned)
    lr_pipe = Pipeline(
        [
            ("prep", scaled_preprocessor),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    lr_grid = GridSearchCV(
        estimator=lr_pipe,
        param_grid={
            "clf__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
            "clf__solver": ["lbfgs", "liblinear"],
            "clf__class_weight": ["balanced", {0: 1, 1: 2}, {0: 1, 1: 2.5}],
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)
    lr_best = lr_grid.best_estimator_
    lr_proba = lr_best.predict_proba(X_test)[:, 1]
    lr_pred = (lr_proba >= 0.50).astype(int)
    results.append(evaluate_model("Logistic Regression (Tuned)", y_test, lr_proba, threshold=0.50))
    predictions["Logistic Regression (Tuned)"] = {
        "y_proba": lr_proba,
        "y_pred": lr_pred,
        "threshold": 0.50,
    }
    best_params_summary["Logistic Regression (Tuned)"] = {
        "cv_scoring": "f1",
        "best_cv_score": round(float(lr_grid.best_score_), 4),
        "best_params": lr_grid.best_params_,
    }

    # 3) Random Forest (Tuned)
    rf_pipe = Pipeline(
        [
            ("prep", tree_preprocessor),
            ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
        ]
    )
    rf_grid = GridSearchCV(
        estimator=rf_pipe,
        param_grid={
            "clf__n_estimators": [200, 300],
            "clf__max_depth": [6, 8, 10, 14],
            "clf__min_samples_leaf": [2, 5, 10],
            "clf__class_weight": ["balanced", "balanced_subsample"],
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    rf_best = rf_grid.best_estimator_
    rf_proba = rf_best.predict_proba(X_test)[:, 1]
    rf_pred = (rf_proba >= 0.50).astype(int)
    results.append(evaluate_model("Random Forest (Tuned)", y_test, rf_proba, threshold=0.50))
    predictions["Random Forest (Tuned)"] = {
        "y_proba": rf_proba,
        "y_pred": rf_pred,
        "threshold": 0.50,
    }
    best_params_summary["Random Forest (Tuned)"] = {
        "cv_scoring": "f1",
        "best_cv_score": round(float(rf_grid.best_score_), 4),
        "best_params": rf_grid.best_params_,
    }

    # Assemble & save results table
    results_df = pd.DataFrame(results)
    results_df.to_csv("results_table.csv", index=False)

    print("\n--- Full Evaluation Results (Held-Out Test Set) ---")
    print(results_df.to_string(index=False))

    print("\n--- Best Tuned Hyperparameters (JSON) ---")
    print(json.dumps(best_params_summary, indent=2))

    print("\n--- Confusion Matrix Breakdown (TN, FP, FN, TP) ---")
    print(results_df[["Model", "Threshold", "TN", "FP", "FN", "TP"]].to_string(index=False))

    # Extract feature importances / coefficients
    lr_feature_names = lr_best.named_steps["prep"].get_feature_names_out()
    lr_coefs = lr_best.named_steps["clf"].coef_[0]
    lr_coef_df = (
        pd.DataFrame({"Feature": lr_feature_names, "Coefficient": lr_coefs})
        .assign(Abs_Coef=lambda d: d["Coefficient"].abs())
        .sort_values("Abs_Coef", ascending=False)
        .drop(columns=["Abs_Coef"])
        .reset_index(drop=True)
    )

    rf_feature_names = rf_best.named_steps["prep"].get_feature_names_out()
    rf_importances = rf_best.named_steps["clf"].feature_importances_
    rf_imp_df = (
        pd.DataFrame({"Feature": rf_feature_names, "Importance": rf_importances})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    print("\n--- Top 8 Tuned Logistic Regression Log-Odds Coefficients ---")
    print(lr_coef_df.head(8).round(4).to_string(index=False))

    print("\n--- Top 8 Tuned Random Forest Gini Feature Importances ---")
    print(rf_imp_df.head(8).round(4).to_string(index=False))

    # ------------------------------------------------------------------
    # Task 3: AI Ethics & Subgroup Fairness Audit
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("TASK 3: AI ETHICS & SUBGROUP FAIRNESS AUDIT")
    print("=" * 72)

    tuned_df = results_df[results_df["Model"].str.contains("Tuned")].sort_values(
        by=["F1-Score", "ROC-AUC"], ascending=[False, False]
    )
    best_model_name = str(tuned_df.iloc[0]["Model"])
    best_model_f1 = float(tuned_df.iloc[0]["F1-Score"])
    best_model_auc = float(tuned_df.iloc[0]["ROC-AUC"])
    print(
        f"Selected Best Tuned Model (by F1, tie-break ROC-AUC): {best_model_name} "
        f"(F1 = {best_model_f1:.4f}, ROC-AUC = {best_model_auc:.4f})"
    )

    best_y_pred = predictions[best_model_name]["y_pred"]
    fairness_df = run_fairness_audit(
        X_test=X_test,
        y_test=y_test,
        y_pred=best_y_pred,
        attributes=["gender", "SeniorCitizen"],
    )
    fairness_df.to_csv("fairness_audit.csv", index=False)

    print("\n--- Subgroup Fairness Audit Results (Held-Out Test Set) ---")
    print(fairness_df.to_string(index=False))

    print("\n--- Fairness Disparity Summary (Max - Min Across Subgroups) ---")
    for attr in ["gender", "SeniorCitizen"]:
        sub = fairness_df[fairness_df["Attribute"] == attr]
        dp_gap = sub["Selection_Rate"].max() - sub["Selection_Rate"].min()
        eo_gap = sub["Recall_TPR"].max() - sub["Recall_TPR"].min()
        fpr_gap = sub["FPR"].max() - sub["FPR"].min()
        print(
            f"{attr:14s} | Selection Rate Gap: {dp_gap:.4f} | "
            f"Recall (TPR) Gap: {eo_gap:.4f} | FPR Gap: {fpr_gap:.4f}"
        )

    # Save all 5 plots
    save_plots(
        results_df=results_df,
        predictions=predictions,
        y_test=y_test,
        lr_coef_df=lr_coef_df,
        rf_imp_df=rf_imp_df,
        fairness_df=fairness_df,
        best_model_name=best_model_name,
        plot_dir=plot_dir,
    )
    print(f"\nSaved 5 model & fairness plots (300 dpi) to '{plot_dir}/'.")
    print("Saved 'results_table.csv' and 'fairness_audit.csv'.")

    return results_df, fairness_df


if __name__ == "__main__":
    run_modeling_and_ethics()
