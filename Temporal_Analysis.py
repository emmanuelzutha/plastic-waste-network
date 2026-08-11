import pandas as pd
import networkx as nx
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})

print("=" * 70)
print("STEP 8: TEMPORAL NETWORK ANALYSIS - Objective iii (Part A)")
print("=" * 70)

df = pd.read_csv('cleaned_data.csv')
years = sorted(df['year'].unique())
print(f"\nYears in data: {years}")

# =========================================================
# 8.1: Per-year network stats
# =========================================================
yearly_stats = []
yearly_networks = {}
for year in years:
    df_year = df[df['year'] == year]
    flows_year = df_year.groupby(['manufacturer_country', 'scan_country'])['bottle_count'].sum().reset_index()
    G = nx.DiGraph()
    for _, row in flows_year.iterrows():
        G.add_edge(row['manufacturer_country'], row['scan_country'], weight=row['bottle_count'])
    yearly_networks[year] = G
    yearly_stats.append({
        'year': int(year),
        'records': len(df_year),
        'bottles': int(df_year['bottle_count'].sum()),
        'countries': G.number_of_nodes(),
        'flows': G.number_of_edges(),
        'density': round(nx.density(G), 4) if G.number_of_nodes() > 1 else 0,
    })

stats_df = pd.DataFrame(yearly_stats)

print("\nYearly Statistics:")
print(stats_df.to_string(index=False))

print("\nGrowth (year-over-year, bottles):")
stats_df['growth_pct'] = None
for i in range(1, len(stats_df)):
    growth = (stats_df.loc[i, 'bottles'] - stats_df.loc[i - 1, 'bottles']) / stats_df.loc[i - 1, 'bottles'] * 100
    stats_df.loc[i, 'growth_pct'] = round(growth, 1)
    print(f"   {stats_df.loc[i-1,'year']} -> {stats_df.loc[i,'year']}: {growth:+.1f}%")

stats_df.to_csv('temporal_stats.csv', index=False)
print("\nSaved 'temporal_stats.csv' -> generate Table 4.8 directly from this file")

# =========================================================
# 8.2: Ranking stability (Spearman) -- FIXED, see change-log item 2
# =========================================================
print("\nExporter ranking stability (Spearman correlation)...")

out_deg_first = dict(yearly_networks[years[0]].out_degree(weight='weight'))
out_deg_last = dict(yearly_networks[years[-1]].out_degree(weight='weight'))
common = sorted(set(out_deg_first) & set(out_deg_last))
rank1 = [out_deg_first[c] for c in common]
rank2 = [out_deg_last[c] for c in common]
corr, pval = spearmanr(rank1, rank2)

print(f"   {years[0]} vs {years[-1]}, n={len(common)} countries present in both years")
print(f"   Spearman rho = {corr:.3f}, p = {pval:.4f}")
print(f"   -> Use THIS number in both Chapter 4 and Chapter 5 (they currently disagree: "
      f"0.607 vs 0.598 -- {corr:.3f} is the verified correct value)")

with open('spearman_correlation.txt', 'w') as f:
    f.write(f"Spearman rank correlation of exporter rankings, {years[0]} vs {years[-1]}\n")
    f.write(f"n = {len(common)} countries present in both years\n")
    f.write(f"rho = {corr:.4f}\n")
    f.write(f"p-value = {pval:.4f}\n")
print("   Saved 'spearman_correlation.txt'")

# =========================================================
# 8.3: Malawi's temporal trend
# =========================================================
print("\nMalawi's imports over time...")
malawi_data = []
for year in years:
    G_year = yearly_networks[year]
    imports = G_year.in_degree('MW', weight='weight') if 'MW' in G_year.nodes() else 0
    malawi_data.append({'year': int(year), 'imports': imports})

malawi_df = pd.DataFrame(malawi_data)
print(malawi_df.to_string(index=False))
malawi_df.to_csv('malawi_temporal.csv', index=False)
print("   Saved 'malawi_temporal.csv'")

# =========================================================
# 8.4: Plots -- one per file, no titles
# =========================================================
print("\nCreating temporal plots (individual files, no titles)...")

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(stats_df['year'], stats_df['bottles'] / 1_000_000, marker='o', linewidth=2, color='steelblue')
ax.set_xlabel('Year')
ax.set_ylabel('Bottles (Millions)')
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig('fig_temporal_bottles.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("   Saved fig_temporal_bottles.png")

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(stats_df['year'], stats_df['countries'], marker='s', linewidth=2, color='seagreen', label='Countries')
ax.plot(stats_df['year'], stats_df['flows'], marker='^', linewidth=2, color='coral', label='Flows')
ax.set_xlabel('Year')
ax.set_ylabel('Count')
ax.legend(frameon=False)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig('fig_temporal_network_growth.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("   Saved fig_temporal_network_growth.png")

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(malawi_df['year'], malawi_df['imports'] / 1000, marker='o', linewidth=2, color='firebrick')
ax.set_xlabel('Year')
ax.set_ylabel("Malawi's Imports (Thousands of bottles)")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig('fig_malawi_temporal.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("   Saved fig_malawi_temporal.png")

print("\n" + "=" * 70)
print("STEP 8 COMPLETE - Objective iii (Part A) Achieved")
print("=" * 70)