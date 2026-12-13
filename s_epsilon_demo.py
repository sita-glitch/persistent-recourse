"""
PHCR: constructing the persistent topological support S_epsilon
on a 100-point toy dataset (annulus + outliers).

Pipeline (matches the worked example):
  Step 1.  Sample data:  95 annulus + 5 outliers
  Step 2.  Compute empirical DTM at each point
  Step 3.  Build DTM-weighted Rips filtration (Anai et al. 2020)
  Step 4.  Persistent homology  ->  persistence diagram
  Step 5.  Threshold by epsilon
  Step 6.  Extract S_epsilon as the subcomplex realising persistent features
  Step 7.  Visualise: data + DTM, persistence diagram, S_epsilon

Dependencies:  numpy, scipy, matplotlib, gudhi
  pip install gudhi numpy scipy matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from collections import defaultdict
import gudhi
from gudhi.dtm_rips_complex import DTMRipsComplex

rng = np.random.default_rng(0)

# ============================================================ Step 1
# Sample 95 points from the annulus {1 <= ||x|| <= 2}, plus 5 outliers
n_bulk, n_out = 95, 5
theta = rng.uniform(0, 2 * np.pi, n_bulk)
radii = rng.uniform(1.0, 2.0, n_bulk)
bulk = np.column_stack([radii * np.cos(theta), radii * np.sin(theta)])
outliers = rng.uniform(-5, 5, size=(n_out, 2))
X = np.vstack([bulk, outliers])         # shape (100, 2)
n = X.shape[0]

# ============================================================ Step 2
# Empirical distance-to-measure d_{D,m}(x_i) for each training point
m = 0.10
k = max(1, int(np.ceil(m * n)))         # k = 10 nearest neighbours
D = squareform(pdist(X))                # 100 x 100 distance matrix
nn_sq = np.sort(D ** 2, axis=1)[:, 1:k + 1]   # exclude self (col 0)
dtm = np.sqrt(nn_sq.mean(axis=1))       # DTM at each x_i

print(f"DTM:  bulk mean = {dtm[:n_bulk].mean():.3f},  "
      f"outlier mean = {dtm[n_bulk:].mean():.3f}")

# ============================================================ Step 3
# Build the DTM-weighted Rips filtration.  Gudhi assigns each simplex a
# birth time tau_ij using Anai et al.'s closed form.
dtm_rips = DTMRipsComplex(points=X, k=k)
st = dtm_rips.create_simplex_tree(max_dimension=2)
print(f"Filtration: {st.num_simplices()} simplices, "
      f"max dim = {st.dimension()}")

# ============================================================ Step 4
# Persistent homology
st.compute_persistence()
diag = st.persistence()                  # list of (dim, (birth, death))

def pers(p):
    _, (b, d) = p
    return np.inf if d == float("inf") else d - b

print("\nTop 10 persistent features:")
for dim, (b, d) in sorted(diag, key=lambda p: -pers(p))[:10]:
    d_str = "inf" if d == float("inf") else f"{d:.3f}"
    p_str = "inf" if d == float("inf") else f"{d - b:.3f}"
    print(f"  H{dim}:  b={b:.3f}  d={d_str}  pers={p_str}")

# ============================================================ Step 5
# Apply the persistence threshold
# Choose epsilon to sit in the natural gap above the diagonal in the
# persistence diagram; here the gap is between ~0.7 and the loop at 1.245.
epsilon = 1.00
persistent = [(dim, b, d) for dim, (b, d) in diag
              if d == float("inf") or (d - b) > epsilon]
print(f"\n{len(persistent)} features survive threshold epsilon = {epsilon}")

# ============================================================ Step 6
# Realise S_epsilon as a subcomplex.
# Pick t* in the intersection of the surviving non-trivial intervals so
# every persistent feature is *alive* at t*: t_lo = max births of those
# intervals, t_hi = min finite deaths, t* = midpoint.
intervals = [(b, d) for _, b, d in persistent if d != float("inf")]
if intervals:
    t_lo = max(b for b, _ in intervals)
    t_hi = min(d for _, d in intervals)
    t_star = 0.5 * (t_lo + t_hi)
else:
    t_star = max(b for _, b, _ in persistent) + 0.5
print(f"Snapshot scale  t* = {t_star:.3f}")

# Gather K_{t*}: all simplices with birth time <= t*
S_eps_vertices, S_eps_edges = set(), []
for simplex, b in st.get_filtration():
    if b > t_star:
        break                            # filtration list is sorted by b
    if len(simplex) == 1:
        S_eps_vertices.add(simplex[0])
    elif len(simplex) == 2:
        S_eps_edges.append(tuple(simplex))

# Keep only the giant component (drops isolated outlier vertices that did
# not get absorbed by t*).  Equivalent to keeping the carrier of the
# persistent H_0 class.
adj = defaultdict(set)
for u, v in S_eps_edges:
    adj[u].add(v); adj[v].add(u)
# Pick a high-density seed (smallest DTM among current vertices)
seed = min(S_eps_vertices, key=lambda i: dtm[i])
seen = {seed}; stack = [seed]
while stack:
    u = stack.pop()
    for v in adj[u] - seen:
        seen.add(v); stack.append(v)
S_eps_vertices = seen
S_eps_edges = [(u, v) for (u, v) in S_eps_edges
               if u in S_eps_vertices and v in S_eps_vertices]
print(f"|S_eps| vertices = {len(S_eps_vertices)},  "
      f"edges = {len(S_eps_edges)}")

# ============================================================ Step 7
# Plot: (a) data + DTM, (b) persistence diagram, (c) S_epsilon
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

sc = axes[0].scatter(X[:, 0], X[:, 1], c=dtm, cmap="viridis", s=30)
axes[0].set_title("Data, coloured by DTM")
axes[0].set_aspect("equal")
plt.colorbar(sc, ax=axes[0])

max_d = max([d for _, (_, d) in diag if d != float("inf")] + [1.0])
axes[1].plot([0, max_d * 1.1], [0, max_d * 1.1], "k--", lw=0.5)
color = {0: "tab:blue", 1: "tab:red", 2: "tab:green"}
for dim, (b, d) in diag:
    d_plot = max_d * 1.05 if d == float("inf") else d
    axes[1].scatter(b, d_plot, c=color.get(dim, "k"), s=25, alpha=0.7)
axes[1].fill_between(
    [0, max_d * 1.1],
    [0, max_d * 1.1],
    [epsilon, max_d * 1.1 + epsilon],
    color="grey", alpha=0.15,
    label=f"noise zone (pers <= {epsilon})",
)
axes[1].set_title("Persistence diagram")
axes[1].set_xlabel("birth"); axes[1].set_ylabel("death")
axes[1].legend()

axes[2].scatter(X[:, 0], X[:, 1], c="lightgrey", s=12, label="all data")
v_idx = sorted(S_eps_vertices)
axes[2].scatter(X[v_idx, 0], X[v_idx, 1], c="tab:blue", s=25,
                label=r"$S_\varepsilon$ vertices")
for u, v in S_eps_edges:
    axes[2].plot([X[u, 0], X[v, 0]], [X[u, 1], X[v, 1]],
                 color="tab:red", lw=0.4)
axes[2].set_title(rf"$S_\varepsilon$  ($\varepsilon$={epsilon}, m={m})")
axes[2].set_aspect("equal"); axes[2].legend()

plt.tight_layout()
plt.savefig("s_epsilon_demo.png", dpi=120)
print("\nSaved s_epsilon_demo.png")
