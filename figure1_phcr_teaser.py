"""
Figure 1 for the PHCR paper: a 2-D teaser showing the active subcomplex
S_epsilon, the DTM downweighting of outliers, persistence-pair edges,
and the PHCR recourse projection from a rejected factual.

Run:
    python figure1_phcr_teaser.py
Output:
    figure1_phcr_teaser.pdf  (vector graphics suitable for LaTeX inclusion)
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.spatial.distance import pdist, squareform
from gudhi.dtm_rips_complex import DTMRipsComplex

# ---- Synthetic 2-D favourable cloud: annulus + a few outliers --------------
rng = np.random.default_rng(0)
n_bulk, n_out = 95, 5
theta = rng.uniform(0, 2 * np.pi, n_bulk)
r = rng.uniform(1.0, 2.0, n_bulk)
bulk = np.column_stack([r * np.cos(theta), r * np.sin(theta)])
outliers = rng.uniform(-3.5, 3.5, size=(n_out, 2))
X = np.vstack([bulk, outliers])

# ---- DTM-Rips active subcomplex ------------------------------------------
n = len(X); m = 0.10; k = max(1, int(np.ceil(m * n)))
D = squareform(pdist(X))
dtm = np.sqrt((np.sort(D**2, axis=1)[:, 1:k+1]).mean(axis=1))
st = DTMRipsComplex(points=X.astype(np.float64), k=k
                   ).create_simplex_tree(max_dimension=2)
st.compute_persistence()
diag = st.persistence()
pairs = st.persistence_pairs()

# Filter persistence pairs: keep essential H_0 + persistent H_>=1
by_dim = defaultdict(list)
for dim, (b, d) in diag:
    by_dim[dim].append((b, d))
cutoffs = {}
for dim, items in by_dim.items():
    finite = [d - b for b, d in items if d != float("inf")]
    cutoffs[dim] = 0.30 * max(finite) if finite else 0.0   # mild threshold

S_eps_vertices = set()
S_eps_edges = []
for sb, sd in pairs:
    if len(sb) == 0: continue
    bv = st.filtration(sb)
    dv = st.filtration(sd) if len(sd) > 0 else float("inf")
    pers = (dv - bv) if dv != float("inf") else float("inf")
    dim = len(sb) - 1
    if dim == 0 and pers != float("inf"): continue
    if dim >= 1 and pers == float("inf"): continue
    if dim >= 1 and pers < cutoffs.get(dim, 0.0): continue
    for v in sb: S_eps_vertices.add(int(v))
    if len(sd) > 0:
        for v in sd: S_eps_vertices.add(int(v))
        # save edges of the death simplex for the H_1 loop visualisation
        if len(sd) == 3:
            for i in range(3):
                for j in range(i+1, 3):
                    S_eps_edges.append((int(sd[i]), int(sd[j])))
        elif len(sd) == 2:
            S_eps_edges.append((int(sd[0]), int(sd[1])))

S_eps_vertices = np.array(sorted(S_eps_vertices))

# ---- Classifier: linear decision boundary -----------------------------------
# A simple linear classifier oriented to separate "favourable annulus" from
# "rejected exterior": favourable = norm in [1, 2], rejected outside.
# For the figure we use an explicit hyperplane that produces a rejected point.
w = np.array([1.0, 0.6])
b_intercept = 1.5
# A rejected factual outside the favourable side of the boundary:
x0 = np.array([-2.5, -1.2])
# Recourse: nearest classifier-valid S_eps vertex
S_X = X[S_eps_vertices]
valid = (S_X @ w + b_intercept) >= 0
pool = S_X[valid] if valid.any() else S_X
i_best = int(np.argmin(np.linalg.norm(pool - x0, axis=1)))
z_cf = pool[i_best]

# ---- Plot ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.0, 6.4))

# Background favourable cloud
ax.scatter(bulk[:, 0], bulk[:, 1], c="lightgrey", s=22, alpha=0.55,
           label=r"favourable cloud $\mathcal{D}_{y^\star}$")
# Outliers
ax.scatter(outliers[:, 0], outliers[:, 1], marker="x", c="tab:orange",
           s=85, linewidth=2.2, label="outliers (excluded by DTM)")

# Persistence-pair edges of the H_1 loop
seen = set()
for (u, v) in S_eps_edges:
    if u not in S_eps_vertices.tolist() or v not in S_eps_vertices.tolist():
        continue
    key = tuple(sorted((u, v)))
    if key in seen: continue
    seen.add(key)
    ax.plot([X[u, 0], X[v, 0]], [X[u, 1], X[v, 1]],
            color="tab:red", linewidth=0.7, alpha=0.45)

# S_eps vertices, coloured by DTM depth
sc = ax.scatter(X[S_eps_vertices, 0], X[S_eps_vertices, 1],
                c=dtm[S_eps_vertices], cmap="viridis_r",
                s=70, edgecolor="black", linewidth=0.6,
                zorder=4,
                label=r"$S_\varepsilon$ vertices (active subcomplex)")

# Classifier boundary line: w^T x + b = 0
xx = np.linspace(-3.6, 3.6, 200)
yy = (-w[0] * xx - b_intercept) / w[1]
mask = (yy >= -3.5) & (yy <= 3.5)
ax.plot(xx[mask], yy[mask], "k--", linewidth=1.4, alpha=0.85,
        label=r"classifier boundary $f(x)=\tau$")

# Rejected factual + PHCR recourse arrow
ax.scatter(*x0, marker="*", c="red", s=260, edgecolor="black",
           linewidth=0.8, zorder=5)
ax.annotate(r"$x_0$ (rejected)", x0, xytext=(-22, -22),
            textcoords="offset points", fontsize=11, color="red",
            fontweight="bold")
ax.annotate("", xy=z_cf, xytext=x0,
            arrowprops=dict(arrowstyle="-|>", color="tab:blue",
                            linewidth=2.0, mutation_scale=20))
ax.scatter(*z_cf, marker="o", c="tab:blue", s=130,
           edgecolor="black", linewidth=0.8, zorder=5)
ax.annotate(r"$x^{\mathrm{cf}}\in S_\varepsilon$", z_cf,
            xytext=(10, 8), textcoords="offset points",
            fontsize=11, color="tab:blue", fontweight="bold")

# Optional: annotate the H_1 hole
ax.annotate("persistent $H_1$ loop", (0, 0), ha="center", va="center",
            fontsize=10, color="tab:red", style="italic", alpha=0.7)

# Colorbar for DTM
cb = fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.02)
cb.set_label("DTM weight  (deeper = lower)", fontsize=9)

ax.set_aspect("equal")
ax.set_xlim(-3.6, 3.6); ax.set_ylim(-3.6, 3.6)
ax.set_xlabel(r"$x_1$"); ax.set_ylabel(r"$x_2$")
ax.legend(loc="upper right", fontsize=9, framealpha=0.92)
ax.grid(linestyle=":", alpha=0.3)
plt.tight_layout()
plt.savefig("figure1_phcr_teaser.pdf", bbox_inches="tight")
plt.savefig("figure1_phcr_teaser.png", dpi=160, bbox_inches="tight")
print("Saved figure1_phcr_teaser.pdf and .png")
