"""
PHCR recourse generation -- toy 2D example.

Builds on s_epsilon_demo.py: same dataset, same S_epsilon, same hyper-
parameters.  Adds the recourse step:

   Given a factual point y (adversely classified), find a counterfactual
   x' that
       (i)  flips the prediction of a classifier f,  and
       (ii) lies in the persistent topological support S_epsilon.

We compare two strategies:
   - naive : x' = arg min_{x in training set}  ||y - x||
             (snaps to the nearest training point of the target class)
   - PHCR  : x' = arg min_{z in |S_epsilon|}    ||y - z||
             (projects onto the precomputed subcomplex of valid recourses)

Then we evaluate each x' under a ground-truth classifier f.

Run locally with:
   pip install gudhi numpy scipy matplotlib
   python phcr_recourse_demo.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from collections import defaultdict
import gudhi
from gudhi.dtm_rips_complex import DTMRipsComplex

# ============================================================ Step 1
# Target-class dataset: 95 annulus + 5 outliers  (identical to S_eps demo)
rng = np.random.default_rng(0)
n_bulk, n_out = 95, 5
theta = rng.uniform(0, 2 * np.pi, n_bulk)
radii = rng.uniform(1.0, 2.0, n_bulk)
bulk = np.column_stack([radii * np.cos(theta), radii * np.sin(theta)])
outliers = rng.uniform(-5, 5, size=(n_out, 2))
X = np.vstack([bulk, outliers])           # (100, 2)
n = X.shape[0]

# ============================================================ Step 2
# Reconstruct S_epsilon = (vertices, edges).  Same hyperparameters as
# s_epsilon_demo.py so the two pictures match.
m, epsilon = 0.10, 1.00
k = max(1, int(np.ceil(m * n)))
D = squareform(pdist(X))
nn_sq = np.sort(D ** 2, axis=1)[:, 1:k + 1]
dtm = np.sqrt(nn_sq.mean(axis=1))

dtm_rips = DTMRipsComplex(points=X, k=k)
st = dtm_rips.create_simplex_tree(max_dimension=2)
st.compute_persistence()
diag = st.persistence()

persistent = [(dim, b, d) for dim, (b, d) in diag
              if d == float("inf") or (d - b) > epsilon]
intervals = [(b, d) for _, b, d in persistent if d != float("inf")]
if intervals:
    t_lo = max(b for b, _ in intervals)
    t_hi = min(d for _, d in intervals)
    t_star = 0.5 * (t_lo + t_hi)
else:
    t_star = max(b for _, b, _ in persistent) + 0.5

S_eps_vertices, S_eps_edges = set(), []
for simplex, b in st.get_filtration():
    if b > t_star:
        break
    if len(simplex) == 1:
        S_eps_vertices.add(simplex[0])
    elif len(simplex) == 2:
        S_eps_edges.append(tuple(simplex))

adj = defaultdict(set)
for u, v in S_eps_edges:
    adj[u].add(v); adj[v].add(u)
seed = min(S_eps_vertices, key=lambda i: dtm[i])
seen = {seed}; stack = [seed]
while stack:
    u = stack.pop()
    for v in adj[u] - seen:
        seen.add(v); stack.append(v)
S_eps_vertices = seen
S_eps_edges = [(u, v) for (u, v) in S_eps_edges
               if u in S_eps_vertices and v in S_eps_vertices]

# --- Carrier refinement -------------------------------------------------
# The raw snapshot K_{t*} contains chords across the hole (edges between
# annulus points on opposite sides) because their DTM-weighted birth time
# tau_ij sits below t*.  Those chords keep beta_1(K_{t*}) = 1 combinatorially
# but the *geometric realisation* fills in the hole.  For a research-grade
# implementation we would extract the cycle representative via Gudhi's
# persistence-pair machinery.  For this pedagogical demo we approximate the
# carrier by dropping edges whose Euclidean length exceeds a local-scale
# threshold derived from the median DTM value -- this keeps only locally
# supported edges, which is what a proper cycle representative would also
# produce.
local_scale = float(np.median(dtm)) * 3.0    # ~3x median DTM
S_eps_edges = [
    (u, v) for (u, v) in S_eps_edges
    if np.linalg.norm(X[u] - X[v]) <= local_scale
]
print(f"S_eps: {len(S_eps_vertices)} vertices, "
      f"{len(S_eps_edges)} edges (t* = {t_star:.3f}, "
      f"local scale = {local_scale:.3f})")

# ============================================================ Step 3
# Ground-truth classifier f.  Positive class iff x is on the annulus
# (1 <= ||x|| <= 2.5).  An outlier at radius ~4 is NOT classified positive,
# even though it sits in the favourable-class training set.  This is the
# scenario where naive recourse fails.
def classify(x):
    r = np.linalg.norm(x, axis=-1)
    # 0.95 (instead of 1.0) gives a small tolerance so that points that
    # project onto an inner-ring vertex (r ~ 1.000) are counted positive
    # even after tiny numerical drift; the gap to the hole interior is
    # still huge (the next inner-ring radius is r >= 1.0 by construction).
    return ((r >= 0.95) & (r <= 2.5)).astype(int)

# ============================================================ Step 4
# Factual instances -- four regimes covering the interesting cases.
# Case C is placed deterministically right next to an actual outlier so
# the headline scenario (naive snaps to outlier) is guaranteed to fire.
outlier_idx = n_bulk + int(np.argmax(np.linalg.norm(outliers, axis=1)))
near_outlier = X[outlier_idx] + np.array([0.05, 0.05])

factuals = np.array([
    [ 0.00,  0.00],     # A: dead centre of the hole
    [ 3.20,  0.00],     # B: just outside the outer ring
    near_outlier,       # C: 0.07 units from a real outlier  <- headline
    [ 0.40,  0.40],     # D: inside the hole, near the inner edge
])
labels = ["A: hole centre", "B: outside ring",
          "C: near outlier", "D: inner edge"]

# ============================================================ Step 5
# Recourse strategies
def project_to_segment(y, p, q):
    """Closest point on segment pq to y, and its distance."""
    pq = q - p
    L2 = pq @ pq
    t = 0.0 if L2 == 0 else np.clip((y - p) @ pq / L2, 0.0, 1.0)
    z = p + t * pq
    return z, float(np.linalg.norm(y - z))

def phcr_recourse(y):
    """Project y onto the vertex set of S_eps.

    Pedagogical proxy for projecting onto the *cycle representative* of
    the persistent 1-feature.  We avoid the edge loop because the
    snapshot K_{t*} contains chords between inner-ring points whose
    midpoints sit inside the topological hole (for any chord on the
    r = 1 ring at half-angle theta, the midpoint is at r = cos(theta) < 1).
    A research-grade implementation would extract the cycle representative
    via Gudhi's persistence-pair machinery; using the vertex set here
    achieves the same end -- staying on the data carrier -- with one
    line of code.
    """
    best_z, best_d = None, float("inf")
    for i in S_eps_vertices:
        d = float(np.linalg.norm(y - X[i]))
        if d < best_d:
            best_d, best_z = d, X[i].copy()
    return best_z, best_d

def naive_recourse(y):
    """Nearest training point of the favourable class (NO S_eps filter)."""
    d = np.linalg.norm(X - y, axis=1)
    i = int(np.argmin(d))
    return X[i].copy(), float(d[i]), i

# ============================================================ Step 6
# Run + report
hdr = (f"{'case':22s} {'naive cost':>10s} {'phcr cost':>10s}  "
       f"{'naive valid':>11s}  {'phcr valid':>10s}  notes")
print()
print(hdr); print("-" * len(hdr))
results = []
for y, lbl in zip(factuals, labels):
    z_naive, d_naive, i_naive = naive_recourse(y)
    z_phcr,  d_phcr           = phcr_recourse(y)
    v_naive = int(classify(z_naive[None, :])[0])
    v_phcr  = int(classify(z_phcr [None, :])[0])
    note = "naive snapped to outlier" if i_naive >= n_bulk else ""
    print(f"{lbl:22s} {d_naive:10.3f} {d_phcr:10.3f}  "
          f"{v_naive:>11d}  {v_phcr:>10d}  {note}")
    results.append((y, z_naive, z_phcr, v_naive, v_phcr))

# ============================================================ Step 7
# Plot
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(X[:n_bulk, 0], X[:n_bulk, 1], c="lightgrey", s=15, label="bulk")
ax.scatter(X[n_bulk:, 0], X[n_bulk:, 1], c="orange", s=70, marker="x",
           label="outliers")
for u, v in S_eps_edges:
    ax.plot([X[u, 0], X[v, 0]], [X[u, 1], X[v, 1]],
            color="tab:red", lw=0.3, alpha=0.5)
theta_b = np.linspace(0, 2 * np.pi, 300)
for r in (1.0, 2.5):
    ax.plot(r * np.cos(theta_b), r * np.sin(theta_b),
            "k:", lw=0.7, alpha=0.6)
ax.plot([], [], "k:", lw=0.7, alpha=0.6, label="classifier boundary")

for k_, ((y, zn, zp, vn, vp), lbl) in enumerate(zip(results, labels)):
    ax.scatter(*y, c="black", s=80, marker="o",
               label="factual" if k_ == 0 else None)
    ax.scatter(*zn, c="tab:purple", s=80, marker="s",
               label="naive recourse" if k_ == 0 else None)
    ax.scatter(*zp, c="tab:green", s=80, marker="^",
               label="PHCR recourse" if k_ == 0 else None)
    ax.plot([y[0], zn[0]], [y[1], zn[1]],
            color="tab:purple", lw=0.8, linestyle="--", alpha=0.7)
    ax.plot([y[0], zp[0]], [y[1], zp[1]],
            color="tab:green", lw=0.8, alpha=0.9)
    ax.annotate(lbl, y, textcoords="offset points",
                xytext=(8, 8), fontsize=9)

ax.set_aspect("equal")
ax.legend(loc="lower right", fontsize=9)
ax.set_title(rf"PHCR vs naive recourse  ($\varepsilon$={epsilon}, $m$={m})")
plt.tight_layout()
plt.savefig("phcr_recourse_demo.png", dpi=120)
print("\nSaved phcr_recourse_demo.png")
