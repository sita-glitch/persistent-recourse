"""
synthetic_ring.py -- controlled test: do hole-respecting topological supports
help CONTINUOUS recourse?

World ("goldilocks" ring, Remark 2). Favourable applicants lie on a ring of
radius R; its interior (the hole) contains no applicants in the PRESENT data.
The deployed classifier is linear, f(x) = x_1 - c >= 0, so its acceptance
region cuts through the data-free hole. In the FUTURE the hole is populated
and turns out to be unfavourable; a future classifier (RBF-SVM) is retrained
on that data. Ground truth: favourable iff | ||x|| - R | <= BAND.

Recourse methods (all must satisfy f(z) >= 0):
  AR, ROAR          unconstrained continuous (baselines.py)
  Naive             nearest accepted favourable TRAINING point (= PHCR vertex
                    projection at the paper's default eta)
  PairSupport       continuous projection onto the realisation of the paper's
                    S_eps (closure of persistence pairs, eta=0.05, finite H0
                    kept). Its H1 death triangles span holes.
  Snapshot@lam      continuous projection onto the DTM-Rips complex K_t* at
                    t* = b + lam (d - b) of the most persistent H1 feature,
                    i.e. a scale at which the loop exists but is not yet
                    filled (hole-respecting).
  DTMcore / DTMall  continuous projection onto the DTM sub-level set
                    {z : DTM(z) <= q}, q = median / max of the training
                    points' DTM values (density-only competitors).

Continuous projections are computed on a fine grid (spacing h): a region is
rasterised as every grid point within h of a simplex (or with DTM <= q), and
the recourse is the nearest rasterised grid point accepted by f.

Scenarios: "uniform" ring, and "sparse_arc" (the top arc, where recourse from
the left tends to land, has 15% of the density) -- the case where a single
density threshold must either drop the arc or inflate the region elsewhere.

Metrics: cost, hole rate (||z|| < R - BAND), ground-truth favourable rate,
future-SVM acceptance, distance to nearest favourable training point.

Persistence uses gudhi via phcr_core.build_tree (canonical Definition-3 order,
Definition-1 DTM). Without gudhi a small exact Python implementation is used
(only practical for n_fav <= ~60; for testing).

Run:
    python synthetic_ring.py                    # 10 seeds, both scenarios, c in {0, 0.75}
    python synthetic_ring.py --n-seeds 2        # quick check
Output:
    synthetic_ring_seeds.csv, synthetic_ring_summary.csv, synthetic_ring_paired.csv,
    synthetic_ring_{scenario}.png (seed-0 illustration, c=0)
"""
import argparse
import itertools
import time
import warnings
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from sklearn.svm import SVC

from baselines import recourse_ar, recourse_roar

try:
    from phcr_core import build_tree as _gudhi_build_tree
    HAVE_GUDHI = True
except Exception:          # gudhi not installed
    HAVE_GUDHI = False

warnings.filterwarnings("ignore")

R, SIG_R, BAND = 2.0, 0.15, 0.45
MASS, ETA, ALPHA = 0.10, 0.05, 0.50
SPARSE_ARC = (np.pi / 2 - 0.6, np.pi / 2 + 0.6)
SPARSE_KEEP = 0.15


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def sample_ring(n, rng, scenario):
    out = []
    while len(out) < n:
        th = rng.uniform(0, 2 * np.pi, 4 * n)
        if scenario == "sparse_arc":
            in_arc = (th > SPARSE_ARC[0]) & (th < SPARSE_ARC[1])
            th = th[~in_arc | (rng.random(len(th)) < SPARSE_KEEP)]
        out.extend(th.tolist())
    th = np.array(out[:n])
    r = R + rng.normal(0, SIG_R, n)
    return np.column_stack([r * np.cos(th), r * np.sin(th)])


def sample_annulus(n, rng, r0, r1):
    th = rng.uniform(0, 2 * np.pi, n)
    r = np.sqrt(rng.uniform(r0 ** 2, r1 ** 2, n))      # uniform in area
    return np.column_stack([r * np.cos(th), r * np.sin(th)])


# ----------------------------------------------------------------------------
# DTM-Rips persistence: gudhi (via phcr_core) or a small exact fallback
# ----------------------------------------------------------------------------
def _dtm(X, Q, k):
    d, _ = cKDTree(X).query(Q, k=k)
    d = d.reshape(len(Q), -1)
    return np.sqrt((d ** 2).mean(axis=1))


def _tiny_complex(X, mass):
    """Exact DTM-Rips flag complex up to triangles, in gudhi's convention
    (WeightedRipsComplex, p = 1): vertex 2w_i, edge max(2w_i, 2w_j, d_ij + w_i + w_j).
    Canonical order (t, dim, vertex tuple), Z/2 column reduction. Small n only."""
    n = len(X)
    k = max(1, int(np.ceil(mass * n)))
    w = _dtm(X, X, k)
    D = squareform(pdist(X))
    filt = {(i,): float(2 * w[i]) for i in range(n)}
    for i, j in combinations(range(n), 2):
        filt[(i, j)] = float(max(2 * w[i], 2 * w[j], D[i, j] + w[i] + w[j]))
    for tri in combinations(range(n), 3):
        filt[tri] = max(filt[(tri[0], tri[1])], filt[(tri[0], tri[2])], filt[(tri[1], tri[2])])
    order = sorted(filt, key=lambda s: (filt[s], len(s), s))
    idx = {s: i for i, s in enumerate(order)}
    owner, reduced, zero = {}, {}, set()
    pairs = []
    for j, s in enumerate(order):
        col = set() if len(s) == 1 else {idx[f] for f in combinations(s, len(s) - 1)}
        while col:
            low = max(col)
            if low in owner:
                col ^= reduced[owner[low]]
            else:
                break
        if col:
            low = max(col)
            owner[low], reduced[j] = j, col
            if filt[s] > filt[order[low]]:
                pairs.append((list(order[low]), list(s)))
        else:
            zero.add(j)
    for j in zero:
        if j not in owner:
            pairs.append((list(order[j]), []))
    filt_list = [(list(s), filt[s]) for s in order]
    return X, w, pairs, (lambda s: filt[tuple(sorted(s))]), (lambda: iter(filt_list))


def build_complex(X_fav, seed):
    if HAVE_GUDHI:
        X, dtm, st, pairs = _gudhi_build_tree(X_fav, seed=seed, mass=MASS,
                                              n_sub=len(X_fav), pca_dim=X_fav.shape[1])
        return X, dtm, pairs, st.filtration, (lambda: iter(st.get_filtration()))
    return _tiny_complex(X_fav, MASS)


def pair_support(pairs, filt, eta=ETA):
    """The paper's S_eps (Definition 3): closure of retained persistence pairs."""
    by = defaultdict(list)
    for sb, sd in pairs:
        if len(sb) and len(sd):
            by[len(sb) - 1].append(filt(sd) - filt(sb))
    cut = {d: eta * max(v) for d, v in by.items() if v}
    keep = set()
    for sb, sd in pairs:
        if not len(sb):
            continue
        dim = len(sb) - 1
        if not len(sd):
            if dim != 0:
                continue
        elif filt(sd) - filt(sb) < cut.get(dim, 0.0) - 1e-12:
            continue
        for s in (sb, sd):
            s = tuple(sorted(int(v) for v in s))
            for r in range(1, len(s) + 1):
                keep.update(combinations(s, r))
    return keep


def top_h1(pairs, filt):
    h1 = sorted(((filt(sd) - filt(sb), filt(sb), filt(sd)) for sb, sd in pairs
                 if len(sb) == 2 and len(sd)), reverse=True)
    if not h1:
        return None
    second = h1[1][0] if len(h1) > 1 else 0.0
    return h1[0][1], h1[0][2], h1[0][0] / max(second, 1e-12)


def snapshot(filt_iter, t_star):
    out = []
    for s, t in filt_iter:
        if t > t_star:
            break
        if len(s) <= 3:
            out.append(tuple(sorted(int(v) for v in s)))
    return out


# ----------------------------------------------------------------------------
# Grid rasterisation and constrained continuous projection
# ----------------------------------------------------------------------------
class Grid:
    def __init__(self, L, h):
        self.g = np.arange(-L, L + 1e-9, h)
        self.n, self.L, self.h = len(self.g), L, h
        gx, gy = np.meshgrid(self.g, self.g)              # [iy, ix]
        self.xy = np.column_stack([gx.ravel(), gy.ravel()])

    def _range(self, lo, hi):
        a = max(0, int(np.floor((lo + self.L) / self.h)))
        b = min(self.n - 1, int(np.ceil((hi + self.L) / self.h)))
        return a, b

    def rasterise(self, simplices, P):
        M = np.zeros((self.n, self.n), bool)
        h = self.h
        for s in simplices:
            pts = P[list(s)]
            lo, hi = pts.min(0) - h, pts.max(0) + h
            x0, x1 = self._range(lo[0], hi[0])
            y0, y1 = self._range(lo[1], hi[1])
            if x1 < x0 or y1 < y0:
                continue
            X, Y = np.meshgrid(self.g[x0:x1 + 1], self.g[y0:y1 + 1])
            if len(s) == 1:
                inside = (X - pts[0, 0]) ** 2 + (Y - pts[0, 1]) ** 2 <= h * h
            elif len(s) == 2:
                a, b = pts
                ab = b - a
                L2 = max(float(ab @ ab), 1e-24)
                t = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1]) / L2, 0, 1)
                inside = (X - a[0] - t * ab[0]) ** 2 + (Y - a[1] - t * ab[1]) ** 2 <= h * h
            else:
                a, b, c = pts
                v0, v1 = b - a, c - a
                den = v0[0] * v1[1] - v1[0] * v0[1]
                if abs(den) < 1e-12:
                    continue          # degenerate; its edges are rasterised separately
                px, py = X - a[0], Y - a[1]
                l1 = (px * v1[1] - v1[0] * py) / den
                l2 = (v0[0] * py - px * v0[1]) / den
                inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l1 + l2 <= 1 + 1e-9)
            M[y0:y1 + 1, x0:x1 + 1] |= inside
        return M.ravel()


def project(Rj, region_mask, accepted_mask, grid, fallback):
    feas = region_mask & accepted_mask
    if not feas.any():
        return fallback, 1
    pts = grid.xy[feas]
    _, i = cKDTree(pts).query(Rj)
    return pts[i], 0


# ----------------------------------------------------------------------------
# One (scenario, seed)
# ----------------------------------------------------------------------------
def run_seed(scenario, seed, cs, lams, n_fav, n_test, h, keep_regions=False):
    rng = np.random.default_rng(seed)
    X_fav = sample_ring(n_fav, rng, scenario)
    L = R + 3.5
    grid = Grid(L, h)

    # future data: hole now populated and unfavourable
    Ff = sample_ring(2 * n_fav, rng, scenario)
    Fh = sample_annulus(n_fav, rng, 0.0, R - BAND - 0.1)
    Fo = sample_annulus(n_fav, rng, R + BAND + 0.2, R + 3.0)
    svm = SVC(kernel="rbf", C=10.0, gamma="scale").fit(
        np.vstack([Ff, Fh, Fo]), np.r_[np.ones(len(Ff)), np.zeros(len(Fh) + len(Fo))])

    # test applicants: ring + outer annulus (none in the hole: it is data-free now)
    T = np.vstack([sample_ring(n_test, rng, scenario),
                   sample_annulus(n_test, rng, R + BAND + 0.2, R + 3.0)])

    t0 = time.time()
    X, w_fav, pairs, filt, filt_iter_fn = build_complex(X_fav, seed)
    tph = time.time() - t0
    H1 = top_h1(pairs, filt)
    k = max(1, int(np.ceil(MASS * len(X))))
    pair = sorted(pair_support(pairs, filt))
    regions = {"PairSupport": grid.rasterise(pair, X)}
    # DTM check: keep a pair simplex only if the DTM at its barycentre is
    # no larger than the largest DTM of any training point. A hole-spanning
    # triangle has its barycentre in the empty hole, where DTM is large.
    bary = np.array([X[list(s)].mean(axis=0) for s in pair])
    keep = _dtm(X, bary, k) <= w_fav.max()
    regions["PairDTMcheck"] = grid.rasterise([s for s, kp in zip(pair, keep) if kp], X)
    extras = {"t_persistence_s": tph}
    if H1 is not None:
        b, d, ratio = H1
        extras.update({"h1_birth": b, "h1_death": d, "h1_top_to_second": ratio})
        for lam in lams:
            t_star = b + lam * (d - b)
            snap = snapshot(filt_iter_fn(), t_star)     # sorted filtration; stops at t*
            regions[f"Snapshot@{lam}"] = grid.rasterise(snap, X)
            extras[f"n_simplices_snapshot@{lam}"] = len(snap)
            # Scale cap: the paper's pair support, minus every edge and
            # triangle entering after t* (removes H1 death triangles and long H0
            # bridges); data vertices are always kept.
            regions[f"PairCapped@{lam}"] = grid.rasterise(
                [s for s in pair if len(s) == 1 or filt(list(s)) <= t_star], X)   # keep data vertices
    dtm_grid = _dtm(X, grid.xy, k)
    regions["DTMcore"] = dtm_grid <= np.quantile(w_fav, ALPHA)
    regions["DTMall"] = dtm_grid <= w_fav.max()

    fav_tree = cKDTree(X)
    rows = []
    for c in cs:
        w, bb = np.array([1.0, 0.0]), -float(c)
        acc_grid = grid.xy @ w + bb >= 1e-9
        rej = T[T @ w + bb < 0.0]
        acc_fav = X[X @ w + bb >= 0.0]
        Z = {"AR": np.array([recourse_ar(x, w, bb) for x in rej]),
             "ROAR": np.array([recourse_roar(x, w, bb, delta_frac=0.2) for x in rej])}
        _, ii = cKDTree(acc_fav).query(rej)
        Z["Naive"] = acc_fav[ii]
        fb = {}
        for name, mask in regions.items():
            feas = mask & acc_grid
            if not feas.any():
                Z[name], fb[name] = Z["AR"], 1
                continue
            pts = grid.xy[feas]
            _, ii = cKDTree(pts).query(rej)
            Z[name], fb[name] = pts[ii], 0
        for name, z in Z.items():
            r = np.linalg.norm(z, axis=1)
            rows.append({
                "scenario": scenario, "c": c, "seed": seed, "method": name,
                "n_rejected": len(rej),
                "M1": float((z @ w + bb >= -1e-9).mean()),
                "cost": float(np.linalg.norm(z - rej, axis=1).mean()),
                "hole_rate": float((r < R - BAND).mean()),
                "true_fav": float((np.abs(r - R) <= BAND).mean()),
                "svm_accept": float(svm.predict(z).mean()),
                "dist_to_data": float(fav_tree.query(z)[0].mean()),
                "fallback": fb.get(name, 0),
                **extras})
        if keep_regions and c == cs[0]:
            keep_regions = {"grid": grid, "X": X, "regions": regions, "Z": Z,
                            "rej": rej, "c": c}
    return rows, keep_regions


def plot_illustration(info, scenario, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid, X, regions, Z, rej, c = (info[k] for k in ("grid", "X", "regions", "Z", "rej", "c"))
    show = ["PairSupport"] + [k for k in regions if k.startswith("Snapshot")][:1] + ["DTMall"]
    fig, axes = plt.subplots(1, len(show), figsize=(5 * len(show), 5))
    sel = np.random.default_rng(0).choice(len(rej), min(40, len(rej)), replace=False)
    for ax, name in zip(np.atleast_1d(axes), show):
        M = regions[name].reshape(grid.n, grid.n)
        ax.imshow(M, origin="lower", extent=[-grid.L, grid.L, -grid.L, grid.L],
                  cmap="Greys", alpha=0.35, vmin=0, vmax=1.6)
        ax.scatter(X[:, 0], X[:, 1], s=4, c="k")
        ax.axvline(c, color="gray", ls="--", lw=1)
        th = np.linspace(0, 2 * np.pi, 200)
        for rr in (R - BAND, R + BAND):
            ax.plot(rr * np.cos(th), rr * np.sin(th), color="tab:green", lw=0.6, alpha=0.6)
        for key, col in ((name, "tab:blue"), ("AR", "tab:red")):
            ax.scatter(Z[key][sel, 0], Z[key][sel, 1], s=14, c=col, label=key)
        ax.set_xlim(-grid.L, grid.L); ax.set_ylim(-grid.L, grid.L); ax.set_aspect("equal")
        ax.set_title(name); ax.legend(loc="lower right", fontsize=7)
    fig.suptitle(f"{scenario}: deployed boundary x1 = {c} (dashed); true favourable band (green)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def signflip_p(d):
    d = np.asarray(d, float)
    if np.allclose(d, 0):
        return 1.0
    s = np.array(list(itertools.product([1.0, -1.0], repeat=len(d)))) if len(d) <= 14 else \
        np.random.default_rng(0).choice([1.0, -1.0], size=(20000, len(d)))
    return float((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def main(n_seeds, scenarios, cs, lams, n_fav, n_test, h, tag=""):
    sfx = f"_{tag}" if tag else ""
    print(f"backend: {'gudhi (phcr_core)' if HAVE_GUDHI else 'tiny exact fallback'}  "
          f"n_fav={n_fav}  grid h={h}  mass m={MASS}")
    rows = []
    for sc in scenarios:
        for seed in range(n_seeds):
            t0 = time.time()
            r, info = run_seed(sc, seed, cs, lams, n_fav, n_test, h, keep_regions=(seed == 0))
            rows += r
            if seed == 0 and info:
                plot_illustration(info, sc, f"synthetic_ring_{sc}{sfx}.png")
            print(f"  {sc} seed={seed} done ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(f"synthetic_ring_seeds{sfx}.csv", index=False)
    metrics = ["cost", "hole_rate", "true_fav", "svm_accept", "dist_to_data", "M1", "fallback"]
    summ = df.groupby(["scenario", "c", "method"])[metrics].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(f"synthetic_ring_summary{sfx}.csv", index=False)
    for (sc, c), g in summ.groupby(["scenario", "c"]):
        print(f"\n=== {sc}, boundary x1 >= {c} ===")
        print(f"{'method':<16s} {'cost':>12s} {'hole':>12s} {'true_fav':>12s} {'svm':>12s} {'dist':>8s} fb")
        for _, r in g.iterrows():
            print(f"{r['method']:<16s} {r['cost_mean']:.3f}+/-{r['cost_std']:.3f} "
                  f"{r['hole_rate_mean']:.3f}+/-{r['hole_rate_std']:.3f} "
                  f"{r['true_fav_mean']:.3f}+/-{r['true_fav_std']:.3f} "
                  f"{r['svm_accept_mean']:.3f}+/-{r['svm_accept_std']:.3f} "
                  f"{r['dist_to_data_mean']:.3f}  {r['fallback_mean']:.1f}")
    snaps = sorted(m for m in df.method.unique() if m.startswith(("Snapshot", "PairCapped", "PairDTMcheck")))
    comps = [(s, o) for s in snaps for o in ("DTMall", "DTMcore", "PairSupport", "AR", "ROAR", "Naive")]
    prow = []
    print("\npaired differences A - B (seeds; sign-flip p):")
    for (sc, c), g in df.groupby(["scenario", "c"]):
        for a, b in comps:
            pa = g[g.method == a].set_index("seed")
            pb = g[g.method == b].set_index("seed")
            if pa.empty or pb.empty:
                continue
            line = {"scenario": sc, "c": c, "A": a, "B": b}
            txt = []
            for m in ("cost", "hole_rate", "true_fav", "svm_accept"):
                dd = (pa[m] - pb[m]).dropna().values
                line[f"{m}_diff"], line[f"{m}_p"] = float(dd.mean()), signflip_p(dd)
                txt.append(f"{m} {dd.mean():+.3f} (p={line[f'{m}_p']:.3f})")
            prow.append(line)
            print(f"  [{sc}, c={c}] {a} - {b}: " + "  ".join(txt))
    pd.DataFrame(prow).to_csv(f"synthetic_ring_paired{sfx}.csv", index=False)
    if "h1_top_to_second" in df:
        e = df.drop_duplicates(["scenario", "seed"]).groupby("scenario")["h1_top_to_second"].mean()
        print("\nring detection (top H1 persistence / second):", e.round(1).to_dict())
    print("Saved synthetic_ring_{seeds,summary,paired}.csv and synthetic_ring_*.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--scenarios", default="uniform,sparse_arc")
    ap.add_argument("--c", default="0.0,0.75", help="deployed boundary offsets x1 >= c")
    ap.add_argument("--lams", default="0.1,0.25", help="snapshot scales between H1 birth and death")
    ap.add_argument("--n-fav", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--h", type=float, default=0.02, help="grid spacing")
    ap.add_argument("--mass", type=float, default=MASS, help="DTM mass m (k = ceil(m n))")
    ap.add_argument("--tag", default="", help="suffix for output file names")
    a = ap.parse_args()
    MASS = a.mass
    main(a.n_seeds, a.scenarios.split(","), [float(x) for x in a.c.split(",")],
         [float(x) for x in a.lams.split(",")], a.n_fav, a.n_test, a.h, tag=a.tag)
