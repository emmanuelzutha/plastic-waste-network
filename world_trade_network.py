import networkx as nx
import geopandas as gpd
import matplotlib.pyplot as plt
import pycountry
import numpy as np
import warnings
from matplotlib.patches import FancyArrowPatch

warnings.filterwarnings("ignore")

# -----------------------------
# LOAD NETWORK
# -----------------------------
G = nx.read_gexf("plastic_waste_network.gexf")
G = G.to_directed()

pagerank = nx.pagerank(G)

# -----------------------------
# WORLD MAP (background only)
# -----------------------------
world = gpd.read_file(
    "ne_110m_admin_0_countries/ne_110m_admin_0_countries.shp"
)

# -----------------------------
# ISO2 -> ISO3
# -----------------------------
def iso2_to_iso3(code):
    try:
        return pycountry.countries.get(alpha_2=code).alpha_3
    except:
        return None

# -----------------------------
# Get coordinates ONLY for countries in the network
# -----------------------------
node_pos = {}
network_iso3 = set()

for n in G.nodes():
    iso3 = iso2_to_iso3(n)
    if iso3 is None:
        continue
    row = world[world["ISO_A3"] == iso3]
    if len(row):
        centroid = row.geometry.iloc[0].centroid
        node_pos[n] = (centroid.x, centroid.y)
        network_iso3.add(iso3)

# Subset of world map: only countries actually in your network
network_countries = world[world["ISO_A3"].isin(network_iso3)]

# -----------------------------
# FIGURE
# -----------------------------
fig, ax = plt.subplots(figsize=(20, 12))

# Faded full world as context (optional - comment out if you want ONLY network countries visible)
world.plot(ax=ax, color="#f9f9f9", edgecolor="#dddddd", linewidth=0.3)

# Highlight only the countries that are actually in your network
network_countries.plot(ax=ax, color="#e8e8e8", edgecolor="#999999", linewidth=0.6)

# -----------------------------
# EDGE WEIGHT FILTER (remove weakest edges to reduce clutter)
# -----------------------------
weights = [d.get("weight", 1) for _, _, d in G.edges(data=True)]
threshold = np.percentile(weights, 60)
max_w = max(weights)

# -----------------------------
# DRAW CURVED, DIRECTED EDGES
# -----------------------------
# Track how many times a pair of nearby nodes has been drawn,
# so repeated overlapping edges get different curvature
edge_count = {}

for u, v, d in G.edges(data=True):

    if u not in node_pos or v not in node_pos:
        continue

    w = d.get("weight", 1)
    if w < threshold:
        continue

    x1, y1 = node_pos[u]
    x2, y2 = node_pos[v]

    lw = 0.4 + 4 * (w / max_w)

    # Vary curvature slightly per edge so parallel/close edges don't overlap
    key = tuple(sorted([u, v]))
    n_seen = edge_count.get(key, 0)
    edge_count[key] = n_seen + 1
    rad = 0.15 + 0.08 * n_seen
    if u > v:  # flip curve direction depending on order for visual separation
        rad = -rad

    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=lw,
        color="#0d1ceb",
        alpha=0.55,
        zorder=3
    )
    ax.add_patch(arrow)

# -----------------------------
# DRAW NODES (only network countries)
# -----------------------------
for n, (x, y) in node_pos.items():
    ax.scatter(
        x, y, s=140,
        color="#ea0c0c",
        edgecolor="black",
        linewidth=0.7,
        zorder=5
    )
    ax.text(
        x, y, n,
        fontsize=7, ha="center", va="center",
        color="white", weight="bold", zorder=6
    )

# -----------------------------
# ZOOM TO NETWORK EXTENT (major overlap fix — no more huge empty world)
# -----------------------------
xs = [p[0] for p in node_pos.values()]
ys = [p[1] for p in node_pos.values()]
pad_x = (max(xs) - min(xs)) * 0.1
pad_y = (max(ys) - min(ys)) * 0.1

ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
ax.set_ylim(min(ys) - pad_y, max(ys) + pad_y)

# -----------------------------
# TITLE + SAVE
# -----------------------------
plt.axis("off")

plt.savefig("world_trade_network_curved.png", dpi=600, bbox_inches="tight")
plt.show()