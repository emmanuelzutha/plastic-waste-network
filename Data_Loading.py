# step1_load_data.py
"""
STEP 1: DATA LOADING AND INITIAL EXPLORATION
Plastic Bottle Waste Network Analysis
Thesis: Mapping Global Plastic Bottle Waste Flows
Author: Emmanuel M. Zutha (BSMAT3021)
Supervisor: Dr. Augustine Musukwa
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("PLASTIC BOTTLE WASTE NETWORK ANALYSIS")
print("=" * 70)
print("STEP 1: LOADING DATA AND INITIAL EXPLORATION")
print("=" * 70)

# Load the data
print("\n📂 Loading data...")
df = pd.read_excel('Plastic_bottle_waste_merged_data.xlsx')
print(f"✅ Data loaded successfully!")
print(f"   Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

# Display basic info
print("\n📋 Column names:")
for i, col in enumerate(df.columns, 1):
    print(f"   {i:2d}. {col}")

print("\n📊 Data types:")
print(df.dtypes)

# Display first few rows
print("\n👀 First 5 rows of data:")
print(df.head())

# Check for missing values
print("\n🔍 Missing values per column:")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing': missing,
    'Percentage': missing_pct
})
print(missing_df[missing_df['Missing'] > 0])

# Basic statistics
print("\n📊 Basic statistics for numeric columns:")
print(df.describe())

print("\n" + "=" * 70)
print("STEP 1 COMPLETE ✅")
print("=" * 70)