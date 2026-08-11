# step9_summary.py
"""
STEP 9: FINAL SUMMARY AND OUTPUTS
Plastic Bottle Waste Network Analysis
"""

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

print("=" * 70)
print("FINAL SUMMARY: PLASTIC BOTTLE WASTE NETWORK ANALYSIS")
print("=" * 70)
print("Researcher: Emmanuel M. Zutha (BSMAT3021)")
print("Supervisor: Dr. Augustine Musukwa")
print("=" * 70)

# Load data
flows = pd.read_csv('network_flows.csv')
G = nx.DiGraph()
for _, row in flows.iterrows():
    G.add_edge(row['manufacturer_country'], row['scan_country'], weight=row['bottle_count'])

# =========================================================
# 1. NETWORK SUMMARY
# =========================================================
print("\n1. NETWORK SUMMARY")
print("-" * 40)
print(f"   Period: 2021-2025")
print(f"   Countries: {G.number_of_nodes()}")
print(f"   Unique flows: {G.number_of_edges()}")
print(f"   Network density: {nx.density(G):.4f}")
print(f"   Total bottles: {flows['bottle_count'].sum():,.0f}")
print(f"   Total weight: {flows['weight_tonnes'].sum():.0f} tonnes")

# =========================================================
# 2. TOP PLAYERS
# =========================================================
print("\n2. KEY PLAYERS")
print("-" * 40)

out_degree = dict(G.out_degree(weight='weight'))
in_degree = dict(G.in_degree(weight='weight'))

print("\n   Top 5 EXPORTERS:")
for country in ['MZ', 'US', 'TZ', 'CD', 'MW']:
    if country in out_degree:
        print(f"      {country}: {out_degree[country]:,.0f} bottles")

print("\n   Top 5 IMPORTERS:")
for country in ['MZ', 'TZ', 'MW', 'RW', 'KE']:
    if country in in_degree:
        print(f"      {country}: {in_degree[country]:,.0f} bottles")

# =========================================================
# 3. MALAWI SPECIFIC
# =========================================================
print("\n3. MALAWI SPECIFIC FINDINGS")
print("-" * 40)

if 'MW' in G.nodes():
    imports_to_mw = [(s, G[s]['MW']['weight']) for s in G.predecessors('MW')]
    imports_to_mw.sort(key=lambda x: x[1], reverse=True)
    total_mw_imports = sum(w for _, w in imports_to_mw)
    
    print(f"\n   Total imports to Malawi: {total_mw_imports:,.0f} bottles")
    print(f"   Top sources:")
    for source, weight in imports_to_mw[:5]:
        pct = (weight/total_mw_imports)*100
        print(f"      {source}: {weight:,.0f} bottles ({pct:.1f}%)")

# =========================================================
# 4. TEMPORAL TRENDS
# =========================================================
print("\n4. TEMPORAL TRENDS")
print("-" * 40)

yearly_stats = pd.read_csv('temporal_stats.csv')
print("\n   Year  Bottles     Growth")
print("   ----  -------     ------")
for i, row in yearly_stats.iterrows():
    if i > 0:
        growth = ((row['bottles'] - yearly_stats.loc[i-1, 'bottles']) / yearly_stats.loc[i-1, 'bottles']) * 100
        print(f"   {row['year']}   {row['bottles']:>8,.0f}   {growth:>+7.1f}%")
    else:
        print(f"   {row['year']}   {row['bottles']:>8,.0f}")

# =========================================================
# 5. GRAVITY MODEL FINDINGS
# =========================================================
print("\n5. GRAVITY MODEL FINDINGS")
print("-" * 40)
print("   • Distance does NOT affect waste flows (p=0.717)")
print("   • Richer countries EXPORT more waste (p=0.009)")
print("   • Poorer countries IMPORT more waste (p<0.001)")
print("   • Neighboring countries exchange 4x more waste (p=0.027)")
print("   • Domestic flows are 26x larger than international (p=0.006)")

# =========================================================
# 6. LINK PREDICTIONS
# =========================================================
print("\n6. TOP 5 PREDICTED NEW WASTE PATHWAYS")
print("-" * 40)
print("   1. Ghana → Rwanda")
print("   2. Ghana → Uganda")
print("   3. Switzerland → United States")
print("   4. Kenya → Malawi ⭐")
print("   5. DRC → South Africa")

# =========================================================
# 7. COMMUNITIES
# =========================================================
print("\n7. COMMUNITY STRUCTURE")
print("-" * 40)

try:
    comm_df = pd.read_csv('community_assignments.csv')
    num_comm = comm_df['community'].nunique()
    print(f"   Number of communities: {num_comm}")
    
    # Find Malawi's community
    malawi_comm = comm_df[comm_df['country'] == 'MW']['community'].values
    if len(malawi_comm) > 0:
        comm_members = comm_df[comm_df['community'] == malawi_comm[0]]['country'].tolist()
        print(f"   Malawi is in Community {malawi_comm[0] + 1}")
        print(f"   Community members: {', '.join(comm_members[:10])}")
        if len(comm_members) > 10:
            print(f"   ... and {len(comm_members)-10} more")
except:
    print("   Community data not available")

# =========================================================
# 8. OUTPUT FILES
# =========================================================
print("\n8. OUTPUT FILES CREATED")
print("-" * 40)
print("   • cleaned_data.csv")
print("   • network_flows.csv")
print("   • plastic_waste_network.gexf")
print("   • centrality_measures.csv")
print("   • community_assignments.csv")
print("   • temporal_stats.csv")
print("   • gravity_model_data.csv")
print("   • link_predictions.csv")
print("   • network_basic.png")
print("   • centrality_visualization.png")
print("   • community_network.png")
print("   • community_stats.png")
print("   • temporal_analysis.png")
print("   • gravity_model_results.png")
print("   • link_predictions.png")

print("\n" + "=" * 70)
print("✅ ALL OBJECTIVES COMPLETE!")
print("=" * 70)
print("\nSUMMARY OF OBJECTIVES ACHIEVED:")
print("   ✓ Objective i: Network Construction & Centrality Measures")
print("   ✓ Objective ii: Community Detection (Louvain Algorithm)")
print("   ✓ Objective iii: Temporal Analysis & Gravity Model")
print("   ✓ Objective iv: Link Prediction (3 algorithms)")
print("\n🎓 Thesis ready for submission!")
print("=" * 70)