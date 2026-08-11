import pandas as pd
import networkx as nx
from itertools import combinations
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})

print("=" * 70)
print("STEP 7: LINK PREDICTION - Objective iv")
print("=" * 70)

flows = pd.read_csv('network_flows.csv')
G = nx.DiGraph()
for _, row in flows.iterrows():
    G.add_edge(row['manufacturer_country'], row['scan_country'], weight=row['bottle_count'])

print(f"\nNetwork: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# =========================================================
# 7.1: Score all non-existing, non-self-loop country pairs
# =========================================================
print("\nGenerating possible country pairs...")
nodes = list(G.nodes())
possible_edges = list(combinations(nodes, 2))
print(f"   Total possible pairs (u != v): {len(possible_edges):,}")
print("   NOTE: self-loops (domestic flows) are structurally excluded from "
      "this search space -- see change-log item 3.")

G_undirected = G.to_undirected()

print("\nCalculating link prediction scores...")
predictions = []
for u, v in possible_edges:
    if u != v and not G.has_edge(u, v) and not G.has_edge(v, u):
        cn = len(list(nx.common_neighbors(G_undirected, u, v)))
        try:
            jc = list(nx.jaccard_coefficient(G_undirected, [(u, v)]))[0][2]
        except Exception:
            jc = 0
        try:
            aa = list(nx.adamic_adar_index(G_undirected, [(u, v)]))[0][2]
        except Exception:
            aa = 0
        pa = G_undirected.degree(u) * G_undirected.degree(v)
        try:
            ra = list(nx.resource_allocation_index(G_undirected, [(u, v)]))[0][2]
        except Exception:
            ra = 0
        combined = cn + aa + (pa / 100) + ra
        predictions.append({
            'source': u, 'target': v, 'common_neighbors': cn, 'jaccard': jc,
            'adamic_adar': aa, 'preferential_attachment': pa,
            'resource_allocation': ra, 'combined_score': combined
        })

pred_df = pd.DataFrame(predictions).sort_values('combined_score', ascending=False).reset_index(drop=True)
print(f"Calculated scores for {len(pred_df):,} potential new flows")

print("\nTOP 20 PREDICTED NEW WASTE PATHWAYS")
for i, row in enumerate(pred_df.head(20).itertuples(), 1):
    print(f"  {i:2d}. {row.source} -> {row.target}: {row.combined_score:.2f}")

malawi_pred = pred_df[(pred_df['source'] == 'MW') | (pred_df['target'] == 'MW')].head(10)
print("\nPREDICTIONS INVOLVING MALAWI")
for i, row in enumerate(malawi_pred.itertuples(), 1):
    print(f"  {i}. {row.source} -> {row.target}  score={row.combined_score:.2f}")

# =========================================================
# 7.2: Save predictions
# =========================================================
print("\nSaving predictions...")
pred_df.to_csv('link_predictions.csv', index=False)
print("   Saved 'link_predictions.csv'")

# =========================================================
# 7.3: Algorithm comparison stats (FIXED -- see change-log item 2)
# Computed over the FULL candidate pool, not a hand-picked subset.
# =========================================================
print("\nComputing algorithm comparison statistics (full candidate pool, "
      f"n={len(pred_df):,})...")

algo_stats = []
for col, label in [('common_neighbors', 'Common Neighbors'),
                    ('adamic_adar', 'Adamic-Adar'),
                    ('preferential_attachment', 'Preferential Attachment'),
                    ('resource_allocation', 'Resource Allocation'),
                    ('combined_score', 'Combined Score')]:
    algo_stats.append({
        'algorithm': label,
        'mean': round(pred_df[col].mean(), 2),
        'max': round(pred_df[col].max(), 2),
        'std': round(pred_df[col].std(), 2),
    })
algo_comparison_df = pd.DataFrame(algo_stats)
algo_comparison_df.to_csv('algorithm_comparison.csv', index=False)
print(algo_comparison_df.to_string(index=False))
print("   Saved 'algorithm_comparison.csv' -> generate Table D.2 directly from this file")

# =========================================================
# 7.4: Validation with 2025 data
# =========================================================
print("\nVALIDATION WITH 2025 DATA")

df = pd.read_csv('cleaned_data.csv')
train_flows = set(zip(df[df['year'] <= 2024]['manufacturer_country'],
                       df[df['year'] <= 2024]['scan_country']))
test_flows = set(zip(df[df['year'] == 2025]['manufacturer_country'],
                      df[df['year'] == 2025]['scan_country']))
new_flows_2025 = test_flows - train_flows

print(f"New flows that appeared in 2025: {len(new_flows_2025)}")
for src, tgt in sorted(new_flows_2025):
    marker = " (self-loop -- not a predictable candidate, see change-log item 3)" if src == tgt else ""
    print(f"   {src} -> {tgt}{marker}")

predictable_new_flows = {(s, t) for s, t in new_flows_2025 if s != t}
print(f"\nOf these, {len(predictable_new_flows)} are actually within the model's "
      f"predictable search space (self-loops excluded)")

precision_recall_rows = []
for k in [10, 20, 50, 100]:
    predicted_pairs = set(zip(pred_df.head(k)['source'], pred_df.head(k)['target']))
    hits_incl_selfloop = predicted_pairs & new_flows_2025
    hits_predictable_only = predicted_pairs & predictable_new_flows
    precision = len(hits_incl_selfloop) / k
    recall_as_reported = len(hits_incl_selfloop) / len(new_flows_2025) if new_flows_2025 else 0
    recall_fair = len(hits_predictable_only) / len(predictable_new_flows) if predictable_new_flows else 0
    precision_recall_rows.append({
        'top_k': k, 'precision': round(precision, 2),
        'recall_as_in_thesis': round(recall_as_reported, 2),
        'recall_excluding_unpredictable_selfloop': round(recall_fair, 2),
    })

pr_df = pd.DataFrame(precision_recall_rows)
pr_df.to_csv('precision_recall.csv', index=False)
print("\nPrecision / Recall at different K:")
print(pr_df.to_string(index=False))
print("   Saved 'precision_recall.csv' (includes both the as-reported recall "
      "and the fairer version excluding the unpredictable self-loop)")

print("\nCreating link prediction visualization...")

G_viz = nx.Graph()
top_flows = flows.nlargest(30, 'bottle_count')
for _, row in top_flows.iterrows():
    G_viz.add_edge(row['manufacturer_country'], row['scan_country'], etype='existing')

top_pred = pred_df.head(15)
for _, row in top_pred.iterrows():
    G_viz.add_edge(row['source'], row['target'], etype='predicted')

pos = nx.spring_layout(G_viz, k=1.2, iterations=100, seed=42)
fig, ax = plt.subplots(figsize=(13, 10))

existing_edges = [(u, v) for u, v, d in G_viz.edges(data=True) if d['etype'] == 'existing']
predicted_edges = [(u, v) for u, v, d in G_viz.edges(data=True) if d['etype'] == 'predicted']

nx.draw_networkx_edges(G_viz, pos, edgelist=existing_edges, width=2, alpha=0.5,
                        edge_color='steelblue', ax=ax)
nx.draw_networkx_edges(G_viz, pos, edgelist=predicted_edges, width=2, alpha=0.85,
                        edge_color='firebrick', style='dashed', ax=ax)

node_deg = {v: (flows[flows.manufacturer_country == v].bottle_count.sum() +
                flows[flows.scan_country == v].bottle_count.sum()) for v in G_viz.nodes()}
max_nd = max(node_deg.values()) if node_deg else 1
sizes = [300 + 1500 * (node_deg.get(v, 0) / max_nd) ** 0.4 for v in G_viz.nodes()]

nx.draw_networkx_nodes(G_viz, pos, node_size=sizes, node_color='lightgreen',
                        edgecolors='black', linewidths=0.5, alpha=0.9, ax=ax)
nx.draw_networkx_labels(G_viz, pos, font_size=9, font_weight='bold', ax=ax)

ax.axis('off')
fig.tight_layout()
fig.savefig('fig_link_predictions.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("   Saved fig_link_predictions.png (blue solid = top 30 existing flows, "
      "red dashed = top 15 predicted new pathways)")
      
print("\n" + "=" * 70)
print("STEP 7 COMPLETE - Objective iv Achieved")
print("=" * 70)