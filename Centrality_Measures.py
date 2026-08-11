import pandas as pd
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})

print("=" * 70)
print("STEP 4: CENTRALITY MEASURES - Objective i")
print("=" * 70)

flows = pd.read_csv('network_flows.csv')
G = nx.DiGraph()
for _, row in flows.iterrows():
    G.add_edge(row['manufacturer_country'], row['scan_country'],
               weight=row['bottle_count'], bottles=row['bottle_count'])

print(f"\nNetwork: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# =========================================================
# 4.1: Out-Degree (Top Exporters)
# =========================================================
print("\n4.1 OUT-DEGREE CENTRALITY (TOP EXPORTERS)")
out_degree = dict(G.out_degree(weight='weight'))
sorted_exporters = sorted(out_degree.items(), key=lambda x: x[1], reverse=True)
total_bottles = sum(out_degree.values())

print("\nRank | Country | Bottles Exported | % of Total")
for i, (country, bottles) in enumerate(sorted_exporters[:10], 1):
    pct = (bottles / total_bottles) * 100
    print(f"  {i:2d}.   {country:4s}   {bottles:>12,}   {pct:>6.1f}%")

# =========================================================
# 4.2: In-Degree (Top Importers)
# =========================================================
print("\n4.2 IN-DEGREE CENTRALITY (TOP IMPORTERS)")
in_degree = dict(G.in_degree(weight='weight'))
sorted_importers = sorted(in_degree.items(), key=lambda x: x[1], reverse=True)

print("\nRank | Country | Bottles Imported | % of Total")
for i, (country, bottles) in enumerate(sorted_importers[:10], 1):
    pct = (bottles / total_bottles) * 100
    print(f"  {i:2d}.   {country:4s}   {bottles:>12,}   {pct:>6.1f}%")

# =========================================================
# 4.3: Betweenness Centrality (Sink Diversity)
# =========================================================
print("\n4.3 BETWEENNESS CENTRALITY (SINK DIVERSITY)")
G_undirected = G.to_undirected()
print("Computing betweenness centrality...")
betweenness = nx.betweenness_centrality(G_undirected, weight='weight', normalized=True)
sorted_between = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)

print("\nRank | Country | Betweenness Score")
for i, (country, score) in enumerate(sorted_between[:10], 1):
    print(f"  {i:2d}.   {country:4s}   {score:.4f}")

# =========================================================
# 4.4: PageRank
# =========================================================
print("\n4.4 PAGERANK (NODE IMPORTANCE)")
print("Computing PageRank...")
pagerank = nx.pagerank(G, weight='weight', alpha=0.85)
sorted_pr = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)

print("\nRank | Country | PageRank Score")
for i, (country, score) in enumerate(sorted_pr[:10], 1):
    print(f"  {i:2d}.   {country:4s}   {score:.4f}")

# =========================================================
# 4.5: Clustering Coefficient
# =========================================================
print("\n4.5 CLUSTERING COEFFICIENT")
clustering = nx.clustering(G_undirected, weight='weight')
avg_clustering = sum(clustering.values()) / len(clustering) if clustering else 0
print(f"   Average clustering coefficient: {avg_clustering:.4f}")

# =========================================================
# 4.6: Save FULL centrality table (fix for Table 4.3 / Table A.2 drift)
# =========================================================
print("\nSaving centrality results...")

centrality_df = pd.DataFrame({
    'country': list(out_degree.keys()),
    'exports': list(out_degree.values()),
    'imports': [in_degree.get(c, 0) for c in out_degree.keys()],
    'betweenness': [betweenness.get(c, 0) for c in out_degree.keys()],
    'pagerank': [pagerank.get(c, 0) for c in out_degree.keys()],
    'clustering': [clustering.get(c, 0) for c in out_degree.keys()],
})
centrality_df = centrality_df.sort_values('exports', ascending=False).reset_index(drop=True)
centrality_df.insert(0, 'rank_by_exports', centrality_df.index + 1)
centrality_df.to_csv('centrality_measures.csv', index=False)
print("   Saved to 'centrality_measures.csv' (sorted, ranked) "
      "-> generate Table 4.3 AND Table A.2 from this file, not by hand")

# =========================================================
# 4.7: Visualizations -- ONE PLOT PER FILE, NO TITLES
# =========================================================
print("\nCreating centrality visualizations (individual files, no titles)...")

def barh_plot(pairs, xlabel, color, filename):
    countries = [c for c, _ in pairs]
    values = [v for _, v in pairs]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(countries, values, color=color)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(True, alpha=0.3, axis='x')
    fig.tight_layout()
    fig.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"   Saved {filename}")

barh_plot(sorted_exporters[:10], 'Bottles Exported', 'steelblue', 'fig_top10_exporters.png')
barh_plot(sorted_importers[:10], 'Bottles Imported', 'coral', 'fig_top10_importers.png')
barh_plot(sorted_between[:10], 'Betweenness Score (Sink Diversity)', 'seagreen', 'fig_top10_betweenness.png')
barh_plot(sorted_pr[:10], 'PageRank Score', 'purple', 'fig_top10_pagerank.png')

print("\n" + "=" * 70)
print("STEP 4 COMPLETE - Objective i Achieved")
print("=" * 70)