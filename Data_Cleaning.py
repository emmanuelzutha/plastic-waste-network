import pandas as pd
import numpy as np
import re
from datetime import datetime

print("=" * 70)
print("STEP 2: DATA CLEANING AND PREPARATION")
print("=" * 70)

# -----------------------------------------------------------------------
# CONFIG: see change-log item 2 above before flipping this.
# -----------------------------------------------------------------------
DROP_DUPLICATES = False   # False = reproduces existing 112,128-record thesis numbers

# Load data
df = pd.read_excel('Plastic_bottle_waste_merged_data.xlsx')
print(f"\nLoaded {len(df):,} records")

# =========================================================
# Step 2.1: Extract year and month from filename
# =========================================================
print("\nExtracting year information...")

def extract_year(filename):
    """Extract year from filename like wastebase_scan_summary_202103F.csv"""
    if pd.isna(filename):
        return None
    match = re.search(r'20\d{2}', str(filename))
    return int(match.group()) if match else None

def extract_month(filename):
    """Extract month from filename"""
    if pd.isna(filename):
        return None
    match = re.search(r'20(\d{2})(\d{2})', str(filename))
    return int(match.group(2)) if match else None

df['year'] = df['Source.Name'].apply(extract_year)
df['month'] = df['Source.Name'].apply(extract_month)

print("\nYears in raw dataset:")
year_counts = df['year'].value_counts().sort_index()
for year, count in year_counts.items():
    pct = (count / len(df)) * 100
    print(f"   {year}: {count:>8,} records ({pct:>5.1f}%)")

# =========================================================
# Step 2.2: Clean country codes
# =========================================================
print("\nCleaning country codes...")

print(f"   Unique manufacturer countries (raw): {df['manufacturer_country'].nunique()}")
print(f"   Unique scan countries (raw):          {df['scan_country'].nunique()}")

# Standardize UK/GB issue
df['manufacturer_country'] = df['manufacturer_country'].replace({'UK': 'GB'})
df['scan_country'] = df['scan_country'].replace({'UK': 'GB'})

# =========================================================
# Step 2.3: Retain UNKNOWN_ORG rows using manufacturer country only
# (explicit now — was implicit before; no behavior change)
# =========================================================
print("\nHandling UNKNOWN_ORG manufacturer names...")
n_unknown_org = (df['manufacturer_name'] == 'UNKNOWN_ORG').sum()
print(f"   Records with manufacturer_name == 'UNKNOWN_ORG': {n_unknown_org:,}")
print("   These are RETAINED as long as manufacturer_country is valid —")
print("   manufacturer_name is intentionally excluded from the dropna() filter below.")

# =========================================================
# Step 2.4: Optional duplicate removal (see change-log item 2)
# =========================================================
if DROP_DUPLICATES:
    n_before = len(df)
    df = df.drop_duplicates()
    print(f"\nDropped {n_before - len(df):,} exact duplicate rows "
          f"({n_before:,} -> {len(df):,})")
else:
    n_dupes = df.duplicated().sum()
    print(f"\nDROP_DUPLICATES=False: found but did NOT remove {n_dupes:,} "
          f"duplicate rows (matches original thesis pipeline)")

# =========================================================
# Step 2.5: Filter invalid records
# =========================================================
print("\nFiltering invalid records...")

initial_rows = len(df)

# Remove records with missing essential data
# (manufacturer_name is deliberately NOT required here — see Step 2.3)
df_clean = df.dropna(subset=['manufacturer_country', 'scan_country', 'bottle_count'])

# Remove zero or negative bottle counts
df_clean = df_clean[df_clean['bottle_count'] > 0]

# Domestic flows (manufacturer_country == scan_country) are KEPT intentionally

# Remove records with invalid country codes (keep only 2-letter codes)
df_clean = df_clean[df_clean['manufacturer_country'].str.len() == 2]
df_clean = df_clean[df_clean['scan_country'].str.len() == 2]

# Remove records with year outside 2021-2025
df_clean = df_clean[df_clean['year'].between(2021, 2025)]

print(f"   Removed {initial_rows - len(df_clean):,} invalid records")
print(f"   Clean data: {len(df_clean):,} records")

# =========================================================
# Step 2.6: Handle missing weights
# =========================================================
print("\nHandling missing bottle weights...")

missing_weight = df_clean['bottle_weight'].isna().sum()
print(f"   Missing weights: {missing_weight:,} ({missing_weight/len(df_clean)*100:.1f}%)")

median_weight = df_clean['bottle_weight'].median()
print(f"   Median weight: {median_weight:.2f}g")

df_clean['bottle_weight_filled'] = df_clean['bottle_weight'].fillna(median_weight)
df_clean['weight_tonnes'] = (df_clean['bottle_count'] * df_clean['bottle_weight_filled']) / 1_000_000

# =========================================================
# Step 2.7: Summary statistics (FIXED — see change-log item 1)
# =========================================================
print("\nCleaned Data Summary:")
print(f"   Total records: {len(df_clean):,}")
print(f"   Total bottles: {df_clean['bottle_count'].sum():,}")
print(f"   Total weight: {df_clean['weight_tonnes'].sum():.0f} tonnes")
print(f"   Average bottles per record: {df_clean['bottle_count'].mean():.2f}")
print(f"   Median bottles per record: {df_clean['bottle_count'].median():.0f}")
print(f"   Max bottles in one record: {df_clean['bottle_count'].max():,}")

n_manu_clean = df_clean['manufacturer_country'].nunique()
n_scan_clean = df_clean['scan_country'].nunique()
n_union_clean = len(set(df_clean['manufacturer_country']) | set(df_clean['scan_country']))

print(f"\n   Unique manufacturer countries : {n_manu_clean}   <- Table 4.1 correct value")
print(f"   Unique scan countries          : {n_scan_clean}   <- Table 4.1 correct value")
print(f"   Union (network node count)     : {n_union_clean}   <- Table 4.2 'Number of nodes' value")

# =========================================================
# Step 2.8: Save cleaned data + a small stats file for the write-up
# =========================================================
print("\nSaving cleaned data...")
df_clean.to_csv('cleaned_data.csv', index=False)
print("   Saved to 'cleaned_data.csv'")

summary_stats = pd.DataFrame([{
    'total_records': len(df_clean),
    'total_bottles': int(df_clean['bottle_count'].sum()),
    'total_weight_tonnes': round(df_clean['weight_tonnes'].sum()),
    'unique_manufacturer_countries': n_manu_clean,
    'unique_scan_countries': n_scan_clean,
    'union_countries': n_union_clean,
    'missing_weight_count': int(missing_weight),
    'missing_weight_pct': round(missing_weight / len(df_clean) * 100, 1),
    'median_bottle_weight_g': median_weight,
    'duplicates_dropped': DROP_DUPLICATES,
}])
summary_stats.to_csv('cleaning_summary_stats.csv', index=False)
print("   Saved 'cleaning_summary_stats.csv' -> use this to fill Table 4.1, not memory/copy-paste")

print("\n" + "=" * 70)
print("STEP 2 COMPLETE")
print("=" * 70)