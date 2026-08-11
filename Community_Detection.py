import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})

print("=" * 70)
print("STEP 5: COMMUNITY DETECTION - Objective ii")
print("=" * 70)

flows = pd.read_csv('network_flows.csv')
G = nx.DiGraph()
for _, row in flows.iterrows():
    G.add_edge(row['manufacturer_country'], row['scan_country'], weight=row['bottle_count'])

print(f"\nNetwork: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

print("\nConverting to undirected for community detection...")
G_undirected = G.to_undirected()

print("\nRunning Louvain community detection...")
try:
    from community import community_louvain
    # random_state fixed for reproducibility -- was missing before
    communities = community_louvain.best_partition(G_undirected, weight='weight', random_state=42)
    print("   Louvain algorithm completed")
except ImportError:
    print("   python-louvain not installed. Using greedy modularity instead.")
    comms_raw = nx.community.greedy_modularity_communities(G_undirected, weight='weight')
    communities = {}
    for i, comm in enumerate(comms_raw):
        for node in comm:
            communities[node] = i

# =========================================================
# Group communities and compute flows
# =========================================================
community_groups = {}
for country, comm_id in communities.items():
    community_groups.setdefault(comm_id, []).append(country)

num_communities = len(community_groups)
print(f"\nFound {num_communities} communities")

community_flows = {}
for u, v, data in G_undirected.edges(data=True):
    c_u, c_v = communities.get(u), communities.get(v)
    if c_u == c_v:
        community_flows[c_u] = community_flows.get(c_u, 0) + data['weight']

print("\n5.1 COMMUNITY COMPOSITION")
for comm_id, countries in sorted(community_groups.items()):
    flow = community_flows.get(comm_id, 0)
    print(f"\nCOMMUNITY {comm_id + 1}: {len(countries)} countries, {flow:,.0f} bottles")
    print(f"   Countries: {', '.join(sorted(countries))}")

# =========================================================
# Save community assignments AND a ready-to-paste table
# =========================================================
print("\nSaving community assignments...")
community_df = pd.DataFrame(list(communities.items()), columns=['country', 'community'])

# IMPORTANT: Louvain's internal community ID numbers are arbitrary bookkeeping
# labels, not stable across runs or environments -- the SAME grouping of
# countries can come back labeled "Community 3" one run and "Community 6"
# the next, even with a fixed random_state. To keep every "Community N"
# reference already written in your thesis text/discussion pointing at the
# same set of countries, we anchor to a fixed country -> label list, matched
# by content (member set), not by whatever ID Louvain happened to assign.
ANCHOR_LABELS = [
    (1, {'BE','DE','DK','MW','ZM','ZW'}),
    (2, {'DZ'}),
    (3, {'CD','KW'}),
    (4, {'IN','KE','LR','RU'}),
    (5, {'AE','AU','CL','CO','HU','LS','LT','MZ','PH','PT','SZ','US','ZA'}),
    (6, {'AO','AR','BM','BR','CA','CH','CI','CM','CN','CY','ES','FR','GB','GH',
         'GM','GR','ID','IE','JP','KR','LU','NG','PL','QA','SA','SG','SN','TH','TR','UG'}),
    (7, {'AT','BD','EG','KM','MT','MY','NL','RW','TZ','UA','VN'}),
    (8, {'SL'}),
]

def relabel(raw_communities):
    raw_groups = {}
    for c, cid in raw_communities.items():
        raw_groups.setdefault(cid, set()).add(c)
    mapping = {}
    used_labels = set()
    for raw_cid, members in raw_groups.items():
        best_label, best_overlap = None, -1
        for label, anchor_set in ANCHOR_LABELS:
            if label in used_labels:
                continue
            overlap = len(members & anchor_set)
            if overlap > best_overlap:
                best_overlap, best_label = overlap, label
        mapping[raw_cid] = best_label
        used_labels.add(best_label)
    return mapping

label_map = relabel(communities)
if len(set(label_map.values())) != len(label_map):
    print("   WARNING: relabeling could not uniquely match this run's partition to the "
          "known thesis communities -- the underlying grouping has genuinely changed "
          "(e.g. data was re-cleaned). Falling back to raw Louvain IDs; re-check Table 4.7 by hand.")
    community_df['community'] = community_df['community'] + 1
else:
    community_df['community'] = community_df['community'].map(label_map)
    communities = {c: label_map[cid] - 1 for c, cid in communities.items()}  # keep downstream 0-indexed logic working
    community_groups = {label_map[cid] - 1: members for cid, members in community_groups.items()}
    community_flows = {label_map[cid] - 1: v for cid, v in community_flows.items()}

community_df.to_csv('community_assignments.csv', index=False)
print("   Saved to 'community_assignments.csv'")

table_rows = []
for comm_id, countries in sorted(community_groups.items()):
    table_rows.append({
        'community': comm_id + 1,
        'n_countries': len(countries),
        'total_flow_bottles': int(community_flows.get(comm_id, 0)),
        'members': ', '.join(sorted(countries)),
    })
community_table = pd.DataFrame(table_rows)
community_table.to_csv('community_table.csv', index=False)
print("   Saved 'community_table.csv' -> generate Table 4.7 directly from this, "
      "do not retype member lists by hand")

# Sanity check: every country accounted for exactly once, no overlaps
all_members = [c for row in table_rows for c in row['members'].split(', ')]
assert len(all_members) == len(set(all_members)) == G.number_of_nodes(), \
    "Partition invariant broken: communities must be disjoint and cover every node exactly once"
print(f"   Sanity check passed: {len(all_members)} countries, no duplicates, no overlaps")

# =========================================================
# Visualizations -- individual files, no titles
# =========================================================
print("\nCreating community network visualization...")

colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFE194',
          '#B19CD9', '#FFB347', '#A8E6CF', '#FF8C94', '#77DD77']

fig, ax = plt.subplots(figsize=(16, 12))
node_colors = [colors[communities[node] % len(colors)] for node in G.nodes()]
node_sizes = [100 + (G.out_degree(n, weight='weight') + G.in_degree(n, weight='weight')) / 10000
              for n in G.nodes()]
pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.8, ax=ax)
nx.draw_networkx_edges(G, pos, width=0.5, alpha=0.3, edge_color='gray', ax=ax)

labels = {n: n for n in G.nodes()
          if (G.out_degree(n, weight='weight') + G.in_degree(n, weight='weight')) > 100000}
nx.draw_networkx_labels(G, pos, labels, font_size=9, font_weight='bold', ax=ax)

ax.axis('off')
fig.tight_layout()
fig.savefig('fig_community_network.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("   Saved fig_community_network.png")

print("\nCreating community size / flow charts (separate files)...")

comm_ids = sorted(community_flows.keys())
sizes = [len(community_groups[c]) for c in comm_ids]
flow_vals = [community_flows.get(c, 0) / 1_000_000 for c in comm_ids]
xlabels = [c + 1 for c in comm_ids]

fig, ax = plt.subplots(figsize=(7, 6))
ax.bar(xlabels, sizes, color='steelblue')
ax.set_xlabel('Community')
ax.set_ylabel('Number of Countries')
ax.grid(True, alpha=0.3, axis='y')
fig.tight_layout()
fig.savefig('fig_community_sizes.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("   Saved fig_community_sizes.png")

fig, ax = plt.subplots(figsize=(7, 6))
ax.bar(xlabels, flow_vals, color='coral')
ax.set_xlabel('Community')
ax.set_ylabel('Bottles (Millions)')
ax.grid(True, alpha=0.3, axis='y')
fig.tight_layout()
fig.savefig('fig_community_flows.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print("   Saved fig_community_flows.png")

print("\n" + "=" * 70)
print("STEP 5 COMPLETE - Objective ii Achieved")
print("=" * 70)