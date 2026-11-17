import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("Starting EDA Data Pipeline...")

output_dir = 'eda_plots'
os.makedirs(output_dir, exist_ok=True)

df = pd.read_csv('Telco_Customer_Churn/WA_Fn-UseC_-Telco-Customer-Churn.csv')

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)

print("\n--- Numerical Feature Statistics ---")
print(df[['tenure', 'MonthlyCharges', 'TotalCharges']].describe().round(2))

sns.set_theme(style="whitegrid")

# Plot 1: Target Imbalance
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='Churn', hue='Churn', palette='pastel', legend=False)
plt.title('Target Variable: Churn Distribution')
plt.savefig(os.path.join(output_dir, 'eda_1_churn_imbalance.png'), bbox_inches='tight', dpi=300)
plt.close()

# Plot 2: Numerical Density
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
sns.kdeplot(data=df, x='tenure', hue='Churn', fill=True, ax=axes[0])
sns.kdeplot(data=df, x='MonthlyCharges', hue='Churn', fill=True, ax=axes[1])
sns.kdeplot(data=df, x='TotalCharges', hue='Churn', fill=True, ax=axes[2])
plt.suptitle('Numerical Features by Churn Status', fontsize=16)
plt.savefig(os.path.join(output_dir, 'eda_2_numerical_density.png'), bbox_inches='tight', dpi=300)
plt.close()

# Plot 3: Categorical Impact
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.countplot(data=df, x='Contract', hue='Churn', palette='Set2', ax=axes[0])
axes[0].set_title('Churn by Contract Type')
sns.countplot(data=df, x='PaymentMethod', hue='Churn', palette='Set2', ax=axes[1])
axes[1].tick_params(axis='x', rotation=15)
axes[1].set_title('Churn by Payment Method')
plt.savefig(os.path.join(output_dir, 'eda_3_categorical_impact.png'), bbox_inches='tight', dpi=300)
plt.close()

# Plot 4: Correlation Heatmap
plt.figure(figsize=(7, 5))
numeric_df = df[['tenure', 'MonthlyCharges', 'TotalCharges']].copy()
numeric_df['Churn_Binary'] = df['Churn'].map({'Yes': 1, 'No': 0})
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1)
plt.title('Feature Correlation Heatmap')
plt.savefig(os.path.join(output_dir, 'eda_4_correlation_heatmap.png'), bbox_inches='tight', dpi=300)
plt.close()

print(f"\nSuccess! 4 charts saved to the '{output_dir}' folder.")