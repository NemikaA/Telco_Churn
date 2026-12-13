"""Task 1: Exploratory Data Analysis (EDA) for Telco Customer Churn."""

from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

DEFAULT_DATA_PATH = Path("Telco_Customer_Churn") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_OUTPUT_DIR = Path("eda_plots")


def run_eda(
    data_path: str | Path = DEFAULT_DATA_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> pd.DataFrame:
    """Run Task 1 Exploratory Data Analysis and save 4 high-DPI plots."""
    data_path = Path(data_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("TASK 1: EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 72)

    df = pd.read_csv(data_path)
    print(f"Raw dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # Convert TotalCharges to numeric and impute blank tenure == 0 rows to 0.0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_mask = df["TotalCharges"].isna()
    imputed_count = int(missing_mask.sum())
    tenure_zero_missing = int((missing_mask & (df["tenure"] == 0)).sum())
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    print(
        f"Imputed TotalCharges blanks to 0.0: {imputed_count} rows "
        f"(of which tenure == 0: {tenure_zero_missing} rows; 0 rows dropped)"
    )

    # Target class distribution
    print("\n--- Target Class Distribution (Churn) ---")
    churn_counts = df["Churn"].value_counts()
    churn_pcts = df["Churn"].value_counts(normalize=True) * 100.0
    dist_df = pd.DataFrame({"Count": churn_counts, "Percentage (%)": churn_pcts.round(2)})
    print(dist_df.to_string())

    # Numerical feature descriptive statistics
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    print("\n--- Numerical Feature Summary Statistics ---")
    print(df[num_cols].describe().round(2).to_string())

    # Churn rates by key categorical drivers
    df["Churn_Binary"] = df["Churn"].map({"No": 0, "Yes": 1})
    for col in ["Contract", "PaymentMethod", "InternetService"]:
        print(f"\n--- Churn Rate by {col} ---")
        summary = (
            df.groupby(col, observed=False)["Churn_Binary"]
            .agg(Total="count", Churned="sum", Churn_Rate=lambda s: round(s.mean() * 100.0, 2))
            .rename(columns={"Churn_Rate": "Churn_Rate (%)"})
            .sort_values("Churn_Rate (%)", ascending=False)
        )
        print(summary.to_string())

    # Numerical correlation matrix with Churn_Binary
    corr_cols = ["tenure", "MonthlyCharges", "TotalCharges", "Churn_Binary"]
    corr_matrix = df[corr_cols].corr()
    print("\n--- Numerical Correlation Matrix (with Churn_Binary) ---")
    print(corr_matrix.round(4).to_string())

    # Styling for plots
    sns.set_theme(style="whitegrid", context="notebook")
    palette = {"No": "#4C72B0", "Yes": "#DD8452"}

    # Plot 1: Target Class Imbalance (countplot with count + % annotations)
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    order = ["No", "Yes"]
    sns.countplot(data=df, x="Churn", hue="Churn", order=order, palette=palette, legend=False, ax=ax)
    total_rows = len(df)
    for patch in ax.patches:
        height = patch.get_height()
        pct = (height / total_rows) * 100.0
        ax.annotate(
            f"{int(height):,}\n({pct:.2f}%)",
            (patch.get_x() + patch.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            xytext=(0, 4),
            textcoords="offset points",
        )
    ax.set_title("Target Variable: Customer Churn Class Imbalance", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Churn", fontsize=11)
    ax.set_ylabel("Number of Customers", fontsize=11)
    ax.set_ylim(0, churn_counts.max() * 1.18)
    fig.tight_layout()
    fig.savefig(output_dir / "eda_1_churn_imbalance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Numerical Density (3 KDE subplots)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    titles = {
        "tenure": "Tenure (Months) by Churn",
        "MonthlyCharges": "Monthly Charges ($) by Churn",
        "TotalCharges": "Total Charges ($) by Churn",
    }
    xlabels = {
        "tenure": "Tenure (Months)",
        "MonthlyCharges": "Monthly Charges ($)",
        "TotalCharges": "Total Charges ($)",
    }
    for ax, col in zip(axes, num_cols):
        sns.kdeplot(
            data=df,
            x=col,
            hue="Churn",
            hue_order=order,
            palette=palette,
            fill=True,
            common_norm=False,
            alpha=0.45,
            linewidth=1.8,
            ax=ax,
        )
        ax.set_title(titles[col], fontsize=12, fontweight="bold")
        ax.set_xlabel(xlabels[col], fontsize=10.5)
        ax.set_ylabel("Density", fontsize=10.5)
    fig.suptitle("Numerical Feature Distributions by Churn Status", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "eda_2_numerical_density.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Categorical Impact (Contract & PaymentMethod)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    sns.countplot(data=df, x="Contract", hue="Churn", hue_order=order, palette=palette, ax=axes[0])
    axes[0].set_title("Churn Distribution by Contract Type", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Contract Type", fontsize=10.5)
    axes[0].set_ylabel("Number of Customers", fontsize=10.5)
    axes[0].legend(title="Churn")

    sns.countplot(data=df, x="PaymentMethod", hue="Churn", hue_order=order, palette=palette, ax=axes[1])
    axes[1].set_title("Churn Distribution by Payment Method", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Payment Method", fontsize=10.5)
    axes[1].set_ylabel("Number of Customers", fontsize=10.5)
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(title="Churn")

    fig.suptitle("Key Categorical Drivers of Customer Churn", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "eda_3_categorical_impact.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Plot 4: Correlation Heatmap (including Churn_Binary)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.85},
        ax=ax,
    )
    ax.set_title("Numerical Feature Correlation Heatmap (with Churn_Binary)", fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(output_dir / "eda_4_correlation_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved 4 EDA plots (300 dpi) to '{output_dir}/'.")
    return df


if __name__ == "__main__":
    run_eda()
