import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

print("=" * 70)
print("STEP 3: NETWORK CONSTRUCTION")
print("=" * 70)

# Load cleaned data
df = pd.read_csv('cleaned_data.csv')
print(f"\nLoaded {len(df):,} records")

# =========================================================
# Step 3.1: Aggregate flows
# =========================================================
print("\nAggregating flows...")

flows = df.groupby(['manufacturer_country', 'scan_country']).agg({
    'bottle_count': 'sum',
    'weight_tonnes': 'sum'
}).reset_index()

print(f"   Unique flows: {len(flows):,}")
print(f"   Total bottles: {flows['bottle_count'].sum():,}")
print(f"   Total weight: {flows['weight_tonnes'].sum():.0f} tonnes")

# =========================================================
# Step 3.2: Create directed network
# =========================================================
print("\nCreating directed network...")

G = nx.DiGraph()
for _, row in flows.iterrows():
    G.add_edge(
        row['manufacturer_country'],
        row['scan_country'],
        bottles=row['bottle_count'],
        weight=row['bottle_count'],
        tonnes=row['weight_tonnes']
    )

print(f"   Countries (nodes): {G.number_of_nodes()}")
print(f"   Flows (edges): {G.number_of_edges()}")
print(f"   Network density: {nx.density(G):.4f}")

# =========================================================
# Step 3.3: Network statistics (FIXED — connectivity now actually reported)
# =========================================================
print("\nNetwork Statistics:")

is_connected = nx.is_weakly_connected(G)
n_components = nx.number_weakly_connected_components(G)
components = sorted(nx.weakly_connected_components(G), key=len, reverse=True)
isolated = components[1:]  # empty list if the network IS fully connected

if is_connected:
    print("   Network is weakly connected")
else:
    print(f"   Network is NOT weakly connected: {n_components} components")
    print(f"   Giant component: {len(components[0])} countries")
    for comp in isolated:
        print(f"   Isolated component: {sorted(comp)}")

degrees = [d for n, d in G.degree()]
print(f"   Average degree: {np.mean(degrees):.2f}")
print(f"   Max degree: {max(degrees)}")
print(f"   Min degree: {min(degrees)}")

try:
    reciprocity = nx.reciprocity(G)
    print(f"   Reciprocity: {reciprocity:.4f}")
except Exception:
    reciprocity = None
    print("   Reciprocity: Not available")

self_loops = list(nx.selfloop_edges(G))
print(f"   Self-loops (domestic flows): {len(self_loops)}")

# =========================================================
# Step 3.4: Save network + a small connectivity report
# =========================================================
print("\nSaving network...")

flows.to_csv('network_flows.csv', index=False)
print("   Saved flows to 'network_flows.csv'")

nx.write_gexf(G, 'plastic_waste_network.gexf')
print("   Saved network to 'plastic_waste_network.gexf'")

connectivity_report = pd.DataFrame([{
    'nodes': G.number_of_nodes(),
    'edges': G.number_of_edges(),
    'density': round(nx.density(G), 4),
    'avg_degree': round(np.mean(degrees), 2),
    'max_degree': max(degrees),
    'min_degree': min(degrees),
    'is_weakly_connected': is_connected,
    'n_weakly_connected_components': n_components,
    'giant_component_size': len(components[0]) if not is_connected else G.number_of_nodes(),
    'isolated_countries': ';'.join(sorted(set().union(*isolated))) if not is_connected else '',
    'reciprocity': round(reciprocity, 4) if reciprocity is not None else None,
    'self_loop_count': len(self_loops),
}])
connectivity_report.to_csv('network_summary_stats.csv', index=False)
print("   Saved 'network_summary_stats.csv' -> use this to fill/verify Table 4.2, "
      "and add a note in text about DZ and SL being disconnected")

# =========================================================
# Step 3.5: Basic network visualization
# =========================================================
print("\nCreating network visualization...")

plt.figure(figsize=(16, 12))
pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

node_sizes = []
for node in G.nodes():
    total = G.out_degree(node, weight='bottles') + G.in_degree(node, weight='bottles')
    node_sizes.append(100 + total / 10000)

node_colors = ['lightblue' for _ in G.nodes()]

nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors, alpha=0.7)

edges = G.edges()
weights = [G[u][v]['bottles'] for u, v in edges]
max_weight = max(weights) if weights else 1
edge_widths = [0.5 + (w / max_weight) * 3 for w in weights]

nx.draw_networkx_edges(G, pos, edgelist=edges, width=edge_widths, alpha=0.4, edge_color='gray')

labels = {}
for node in G.nodes():
    total = G.out_degree(node, weight='bottles') + G.in_degree(node, weight='bottles')
    if total > 100000:
        labels[node] = node

nx.draw_networkx_labels(G, pos, labels, font_size=10, font_weight='bold')

# No title on the figure itself -- caption goes in the thesis, not the image
plt.axis('off')
plt.tight_layout()
plt.savefig('network_basic.png', dpi=300, bbox_inches='tight')
plt.close()

print("   Saved network visualization to 'network_basic.png'")

print("\n" + "=" * 70)
print("STEP 3 COMPLETE")
print("=" * 70)