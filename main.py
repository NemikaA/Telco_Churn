# Cell 1: Import core libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set visual style for plots
sns.set_theme(style="whitegrid")
import warnings
warnings.filterwarnings('ignore')

# Cell 2: Load the dataset
df = pd.read_csv('Telco_Customer_Churn/WA_Fn-UseC_-Telco-Customer-Churn.csv')

# Cell 3: Initial Inspection
print("Dataset Shape:", df.shape)
print(df.head())

# Cell 4: Check data types and missing values
print("\n--- Data Types & Non-Null Counts ---")
df.info()

print("\n--- Missing Values ---")
print(df.isnull().sum())