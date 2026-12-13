"""
semisynthetic_gmc.py -- semi-synthetic test of hole/gap-respecting supports:
REAL GMC covariates (age, MonthlyIncome; standardised, |z| <= 3) with induced
labels of known topology.

Scenarios (labels are a deterministic rule on the real covariates):
  two_routes  favourable iff within RHO of either of two profiles
              (older / lower income, or younger / higher income); the
              "average in both" region between them is unfavourable. The
              favourable cloud has two persistent components (an H0 gap).
  ring        favourable iff the distance from the median profile lies in
              [R1, R2]; the median region is unfavourable. Real income has a
              hard floor, so part of the ring is naturally sparse (an H1 hole).

Deployed classifier: a fixed linear rule whose boundary cuts through the gap /
hole (offsets c), as in synthetic_ring.py. Future classifier: RBF-SVM trained
on a fresh sample of real rows with the induced labels (2% label noise).
Ground truth for evaluation: the noiseless rule.

Methods: AR, ROAR, Naive (nearest accepted favourable sample point),
PairSupport (published S_eps, continuous), PairCapped / Snapshot at t*,
PairDTMcheck, DTMcore / DTMall (density sub-level sets). Projections onto
regions use the 2-D grid machinery of synthetic_ring.py.

Cap scale t*: the "significant" features are the most persistent finite H0
and H1 features whose persistence is >= SIG times the runner-up in the same
degree; t* = B + lam (D - B), with B the latest birth and D the earliest death
among them (a scale at which all of them are alive). If none is significant,
t* falls back to the largest birth among retained features.

Run:
    python semisynthetic_gmc.py --isolate-seeds                # both scenarios, 10 seeds
    python semisynthetic_gmc.py --n-seeds 1 --scenarios two_routes   # quick check
Output: semisynthetic_gmc_{seeds,summary,paired}_{scenarios}.csv, semisynthetic_gmc_{scenario}.png
"""
import argparse
import faulthandler
import itertools
import json
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.svm import SVC

import synthetic_ring as SR
from baselines import recourse_ar, recourse_roar

warnings.filterwarnings("ignore")
faulthandler.enable()          # a native crash prints where it happened

FEATS = ("age", "MonthlyIncome")
WINDOW = 3.0
SIG = 3.0
SCEN = {
    "two_routes": dict(c1=np.array([1.0, -0.6]), c2=np.array([-0.9, 0.9]), rho=0.55),
    "ring": dict(center=np.array([0.0, 0.0]), r1=0.8, r2=1.6),
}


def load_points():
    """Real (age, income) rows, dequantised: each discrete value is spread
    uniformly over its own rounding step (age is an integer, income is often
    rounded), with a fixed RNG. This removes exact duplicate points, which can
    crash gudhi's complex construction, without moving any row by more than
    half a step."""
    P = np.load("processed_gmc.npz", allow_pickle=True)
    fn = list(P["feature_names"])
    Z = P["X"][:, [fn.index(f) for f in FEATS]].astype(np.float64)
    rng = np.random.default_rng(12345)
    for j in range(Z.shape[1]):
        u = np.unique(Z[:, j])
        step = np.min(np.diff(u)) if len(u) > 1 else 0.0
        Z[:, j] += rng.uniform(-0.5, 0.5, len(Z)) * step
    return Z[np.all(np.abs(Z) <= WINDOW, axis=1)]


def truth(Z, sc):
    p = SCEN[sc]
    if sc == "two_routes":
        return (np.linalg.norm(Z - p["c1"], axis=1) <= p["rho"]) | \
               (np.linalg.norm(Z - p["c2"], axis=1) <= p["rho"])
    r = np.linalg.norm(Z - p["center"], axis=1)
    return (r >= p["r1"]) & (r <= p["r2"])


def bad_region(Z, sc):
    """The gap between the two profiles / the ring's hole."""
    p = SCEN[sc]
    if sc == "ring":
        return np.linalg.norm(Z - p["center"], axis=1) < p["r1"]
    a, b = p["c1"], p["c2"]
    ab = b - a
    t = (Z - a) @ ab / (ab @ ab)
    lateral = np.linalg.norm(Z - a - np.outer(np.clip(t, 0, 1), ab), axis=1)
    return (t > 0) & (t < 1) & (lateral <= 1.5 * p["rho"]) & ~truth(Z, sc)


def deployed(sc, c):
    p = SCEN[sc]
    if sc == "ring":
        u, m = np.array([1.0, 0.0]), p["center"]
    else:
        u = (p["c2"] - p["c1"]) / np.linalg.norm(p["c2"] - p["c1"])
        m = (p["c1"] + p["c2"]) / 2
    return u, -float(u @ m) - c                   # f(x) = u.x + b >= 0


def choose_t_star(pairs, filt, lam):
    feats = []
    for dim in (0, 1):
        L = sorted(((filt(sd) - filt(sb), filt(sb), filt(sd)) for sb, sd in pairs
                    if len(sb) == dim + 1 and len(sd)), reverse=True)
        if L and L[0][0] >= SIG * max(L[1][0] if len(L) > 1 else 0.0, 1e-12):
            feats.append((dim,) + L[0])
    if feats:
        B, D = max(f[2] for f in feats), min(f[3] for f in feats)
        if B < D:
            return B + lam * (D - B), "".join(f"H{f[0]}" for f in feats)
    births = [filt(sb) for sb, sd in pairs if len(sb) and len(sd)]
    return max(births), "fallback"


def _clip(V, u, b):
    """Sutherland-Hodgman: part of the simplex conv(V) with u.x + b >= 0
    (V is 1, 2 or 3 points in order; returns an ordered convex polygon)."""
    ins = V @ u + b >= -1e-12
    if len(V) == 1:
        return V if ins[0] else V[:0]
    out, m = [], len(V)
    edges = [(0, 1)] if m == 2 else [(0, 1), (1, 2), (2, 0)]
    if m == 2:
        p, q = V
        if ins.all():
            return V
        if not ins.any():
            return V[:0]
        t = (u @ p + b) / (u @ (p - q))
        cut = p + t * (q - p)
        return np.array([p, cut]) if ins[0] else np.array([cut, q])
    for i, j in edges:
        p, q = V[i], V[j]
        if ins[i]:
            out.append(p)
        if ins[i] != ins[j]:
            t = (u @ p + b) / (u @ (p - q))
            out.append(p + t * (q - p))
    return np.array(out) if out else V[:0]


def _proj_convex(x, P):
    """Exact nearest point of the convex polygon / segment / point P to x."""
    m = len(P)
    if m == 1:
        return P[0], float(np.linalg.norm(x - P[0]))
    if m >= 3:
        e = np.roll(P, -1, axis=0) - P
        cr = e[:, 0] * (x[1] - P[:, 1]) - e[:, 1] * (x[0] - P[:, 0])
        if (cr >= -1e-12).all() or (cr <= 1e-12).all():
            return x.copy(), 0.0
    best, bd = None, np.inf
    for k in range(m if m >= 3 else 1):
        a, c = P[k], P[(k + 1) % m]
        ab = c - a
        L2 = float(ab @ ab)
        t = 0.0 if L2 < 1e-24 else float(np.clip((x - a) @ ab / L2, 0.0, 1.0))
        q = a + t * ab
        d = float(np.linalg.norm(x - q))
        if d < bd:
            best, bd = q, d
    return best, bd


class SimplexRegion:
    """Exact projection onto (union of simplices) intersected with f's accepted half-plane."""
    def __init__(self, simplices, X):
        self.V = [X[list(s)] for s in simplices]
        self.lo = np.array([v.min(0) for v in self.V]) if self.V else np.zeros((0, 2))
        self.hi = np.array([v.max(0) for v in self.V]) if self.V else np.zeros((0, 2))

    def project(self, R, approx, u, b, slack):
        """approx: grid-based nearest points, used only to bound the search. The
        grid marks every point within h of a simplex, so a grid point can be up
        to h closer to x than the true region: search radius |x - approx| + slack
        (slack = 2h covers that and the half-plane boundary)."""
        out = approx.copy()
        for i, x in enumerate(R):
            radius = float(np.linalg.norm(x - approx[i])) + slack
            gap = np.maximum(0.0, np.maximum(self.lo - x, x - self.hi))
            dbox = np.sqrt((gap ** 2).sum(1))
            cand = np.where(dbox <= radius)[0]
            cand = cand[np.argsort(dbox[cand])]
            best, bd = None, np.inf
            for j in cand:
                if dbox[j] > bd:
                    break
                P = _clip(self.V[j], u, b)
                if len(P) == 0:
                    continue
                q, d = _proj_convex(x, P)
                if d < bd:
                    best, bd = q, d
            if best is not None:
                out[i] = best
        return out


def persistent_groups(X, snap, n_groups):
    """Group the vertices by the persistent H0 components alive at the cap
    scale t*: connected components of the snapshot complex K_{t*}, keeping the
    n_groups largest; every other vertex joins the group of its nearest
    grouped vertex."""
    n = len(X)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    present = np.zeros(n, bool)
    for s in snap:
        if len(s) == 1:
            present[s[0]] = True
        elif len(s) == 2:
            ra, rb = find(s[0]), find(s[1])
            if ra != rb:
                parent[ra] = rb
    roots = np.array([find(i) for i in range(n)])
    g = np.full(n, -1)
    if present.any():
        labels, counts = np.unique(roots[present], return_counts=True)
        for j, lab in enumerate(labels[np.argsort(-counts)[:n_groups]]):
            g[(roots == lab) & present] = j
    if (g < 0).all():
        return np.zeros(n, int)
    lab, rest = np.where(g >= 0)[0], np.where(g < 0)[0]
    if len(rest):
        g[rest] = g[lab[cKDTree(X[lab]).query(X[rest])[1]]]
    return g


def depth_vertex_recourse(R, X, w, cand, groups, u, b, alpha):
    """Nearest accepted vertex among the alpha-deepest candidates, with the
    depth quantile taken within each group (one group = plain RPHCR).
    Falls back to all accepted candidates if none is deep (Algorithm 1)."""
    cand = np.asarray(cand)
    acc = (X[cand] @ u + b) >= 0.0
    deep = np.zeros(len(cand), bool)
    for gid in np.unique(groups[cand]):
        m = groups[cand] == gid
        deep[m] = w[cand][m] <= np.quantile(w[cand][m], alpha)
    pool = cand[deep & acc]
    fb = 0
    if len(pool) == 0:
        pool, fb = cand[acc], 1
    if len(pool) == 0:
        pool = cand
    P = X[pool]
    return P[cKDTree(P).query(R)[1]], fb


def run_seed(sc, seed, Zall, cs, lams, n_fav, n_test, h):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Zall))
    half = len(idx) // 2
    pres, fut = Zall[idx[:half]], Zall[idx[half:]]
    fav_pool = pres[truth(pres, sc)]
    if len(fav_pool) < n_fav:
        raise RuntimeError(f"only {len(fav_pool)} favourable rows for {sc}")
    X_fav = fav_pool[rng.choice(len(fav_pool), n_fav, replace=False)]

    F = fut[rng.choice(len(fut), min(4000, len(fut)), replace=False)]
    yF = truth(F, sc).astype(int)
    flip = rng.random(len(yF)) < 0.02
    yF[flip] = 1 - yF[flip]
    svm = SVC(kernel="rbf", C=10.0, gamma="scale").fit(F, yF)

    grid = SR.Grid(WINDOW + 0.5, h)
    X, w_fav, pairs, filt, filt_iter_fn = SR.build_complex(X_fav, seed)
    k = max(1, int(np.ceil(SR.MASS * len(X))))
    pair = sorted(SR.pair_support(pairs, filt))
    regions = {"PairSupport": grid.rasterise(pair, X)}
    exact = {"PairSupport": SimplexRegion(pair, X)}
    bary = np.array([X[list(s)].mean(axis=0) for s in pair])
    keepb = SR._dtm(X, bary, k) <= w_fav.max()
    dtmchk = [s for s, kp in zip(pair, keepb) if kp]
    regions["PairDTMcheck"] = grid.rasterise(dtmchk, X)
    exact["PairDTMcheck"] = SimplexRegion(dtmchk, X)
    extras = {}
    for lam in lams:
        t_star, which = choose_t_star(pairs, filt, lam)
        capped = [s for s in pair if len(s) == 1 or filt(list(s)) <= t_star]   # cap edges/triangles, keep data vertices
        regions[f"PairCapped@{lam}"] = grid.rasterise(capped, X)
        exact[f"PairCapped@{lam}"] = SimplexRegion(capped, X)
        snap = SR.snapshot(filt_iter_fn(), t_star)
        regions[f"Snapshot@{lam}"] = grid.rasterise(snap, X)
        exact[f"Snapshot@{lam}"] = SimplexRegion(snap, X)
        groups = persistent_groups(X, snap, 2 if "H0" in which else 1)
        extras.update({f"t_star@{lam}": t_star, "cap_features": which,
                       "n_groups": int(len(np.unique(groups))),
                       f"n_pair": len(pair),
                       f"n_capped@{lam}": len(capped)})
    dtm_grid = SR._dtm(X, grid.xy, k)
    regions["DTMcore"] = dtm_grid <= np.quantile(w_fav, SR.ALPHA)
    regions["DTMall"] = dtm_grid <= w_fav.max()

    fav_tree = cKDTree(X)
    rows, illus = [], None
    for c in cs:
        u, b = deployed(sc, c)
        acc_grid = grid.xy @ u + b >= 1e-9
        T = pres[rng.choice(len(pres), min(4 * n_test, len(pres)), replace=False)]
        rej = T[T @ u + b < 0.0][:n_test]
        acc_fav = X[X @ u + b >= 0.0]
        Z = {"AR": np.array([recourse_ar(x, u, b) for x in rej]),
             "ROAR": np.array([recourse_roar(x, u, b, delta_frac=0.2) for x in rej]),
             "Naive": acc_fav[cKDTree(acc_fav).query(rej)[1]]}
        fb = {}
        # vertex-level depth methods (DTM-only baseline vs RPHCR
        # vs component-aware RPHCR, whose depth quantile is taken per persistent
        # H0 component, so a sparse but persistent group is not dropped)
        allv = np.arange(len(X))
        supp = np.array(sorted({v for s_ in pair for v in s_}))
        one = np.zeros(len(X), int)
        Z["DTMonly_vertex"], fb["DTMonly_vertex"] = depth_vertex_recourse(rej, X, w_fav, allv, one, u, b, SR.ALPHA)
        Z["RPHCR_vertex"], fb["RPHCR_vertex"] = depth_vertex_recourse(rej, X, w_fav, supp, one, u, b, SR.ALPHA)
        Z["RPHCR_component"], fb["RPHCR_component"] = depth_vertex_recourse(rej, X, w_fav, supp, groups, u, b, SR.ALPHA)
        for name, mask in regions.items():
            feas = mask & acc_grid
            if not feas.any():
                Z[name], fb[name] = Z["AR"], 1
                continue
            pts = grid.xy[feas]
            Z[name], fb[name] = pts[cKDTree(pts).query(rej)[1]], 0
            if name in exact:      # refine to the exact nearest point of the simplices
                Z[name] = exact[name].project(rej, Z[name], u, b, slack=2 * grid.h)
        for name, z in Z.items():
            rows.append({"scenario": sc, "c": c, "seed": seed, "method": name,
                         "n_rejected": len(rej),
                         "M1": float((z @ u + b >= -1e-9).mean()),
                         "cost": float(np.linalg.norm(z - rej, axis=1).mean()),
                         "bad_rate": float(bad_region(z, sc).mean()),
                         "true_fav": float(truth(z, sc).mean()),
                         "svm_accept": float(svm.predict(z).mean()),
                         "dist_to_data": float(fav_tree.query(z)[0].mean()),
                         "fallback": fb.get(name, 0), **extras})
        if illus is None:
            illus = dict(grid=grid, X=X, pres=pres, regions=regions, Z=Z, rej=rej, u=u, b=b)
    return rows, illus


def plot(info, sc, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = info["grid"]
    show = ["PairSupport", next(k for k in info["regions"] if k.startswith("PairCapped")), "DTMall"]
    sel = np.random.default_rng(0).choice(len(info["rej"]), min(40, len(info["rej"])), replace=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    gx = np.linspace(-g.L, g.L, 400)
    GX, GY = np.meshgrid(gx, gx)
    T = truth(np.column_stack([GX.ravel(), GY.ravel()]), sc).reshape(GX.shape)
    bg = info["pres"][np.random.default_rng(1).choice(len(info["pres"]), 3000, replace=False)]
    for ax, name in zip(axes, show):
        ax.imshow(info["regions"][name].reshape(g.n, g.n), origin="lower",
                  extent=[-g.L, g.L, -g.L, g.L], cmap="Greys", alpha=0.35, vmin=0, vmax=1.6)
        ax.scatter(bg[:, 0], bg[:, 1], s=1, c="lightsteelblue", alpha=0.5)
        ax.contour(GX, GY, T.astype(float), levels=[0.5], colors="tab:green", linewidths=0.8)
        ax.scatter(info["X"][:, 0], info["X"][:, 1], s=4, c="k")
        xs = np.linspace(-g.L, g.L, 50)
        u, b = info["u"], info["b"]
        if abs(u[1]) > 1e-9:
            ax.plot(xs, -(u[0] * xs + b) / u[1], "--", color="gray", lw=1)
        else:
            ax.axvline(-b / u[0], ls="--", color="gray", lw=1)
        for key, col in ((name, "tab:blue"), ("AR", "tab:red")):
            ax.scatter(info["Z"][key][sel, 0], info["Z"][key][sel, 1], s=14, c=col, label=key)
        ax.set_xlim(-g.L, g.L); ax.set_ylim(-g.L, g.L); ax.set_aspect("equal")
        ax.set_xlabel("age (z)"); ax.set_ylabel("MonthlyIncome (z)")
        ax.set_title(name); ax.legend(loc="upper right", fontsize=7)
    fig.suptitle(f"GMC semi-synthetic, {sc}: real rows (blue), favourable sample (black), "
                 f"true favourable region (green), deployed boundary (dashed)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def _worker(sc, seed, cs, lams, n_fav, n_test, h):
    r, illus = run_seed(sc, seed, load_points(), cs, lams, n_fav, n_test, h)
    if seed == 0:
        plot(illus, sc, f"semisynthetic_gmc_{sc}.png")
    print("SEED_RESULT:" + json.dumps(r))


def _run_isolated(sc, seed, cs, lams, n_fav, n_test, h, timeout=1800):
    cmd = [sys.executable, __file__, "--_worker", sc, str(seed),
           "--c", ",".join(map(str, cs)), "--lams", ",".join(map(str, lams)),
           "--n-fav", str(n_fav), "--n-test", str(n_test), "--h", str(h), "--mass", str(SR.MASS)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    if proc.returncode != 0:
        print(proc.stderr[-1500:])
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("SEED_RESULT:"):
            return json.loads(line[len("SEED_RESULT:"):])
    return None


def signflip_p(d):
    d = np.asarray(d, float)
    if np.allclose(d, 0):
        return 1.0
    s = np.array(list(itertools.product([1.0, -1.0], repeat=len(d)))) if len(d) <= 14 else \
        np.random.default_rng(0).choice([1.0, -1.0], size=(20000, len(d)))
    return float((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def main(n_seeds, scenarios, cs, lams, n_fav, n_test, h, isolate=False):
    Zall = load_points()
    print(f"GMC rows in |z|<={WINDOW} window: {len(Zall)};  mass m={SR.MASS}")
    for sc in scenarios:
        print(f"  {sc}: favourable fraction of real rows = {truth(Zall, sc).mean():.3f}")
    rows = []
    for sc in scenarios:
        for seed in range(n_seeds):
            t0 = time.time()
            if isolate:
                r = _run_isolated(sc, seed, cs, lams, n_fav, n_test, h)
                if r is None:
                    print(f"  {sc} seed={seed}: crashed, skipped")
                    continue
            else:
                r, illus = run_seed(sc, seed, Zall, cs, lams, n_fav, n_test, h)
                if seed == 0:
                    plot(illus, sc, f"semisynthetic_gmc_{sc}.png")
            rows += r
            e = r[0]
            print(f"  {sc} seed={seed} ({time.time()-t0:.0f}s)  cap uses {e['cap_features']}, "
                  f"pair simplices {e['n_pair']} -> capped {e[f'n_capped@{lams[0]}']}")
    df = pd.DataFrame(rows)
    tag = "-".join(scenarios)
    df.to_csv(f"semisynthetic_gmc_seeds_{tag}.csv", index=False)
    metrics = ["cost", "bad_rate", "true_fav", "svm_accept", "dist_to_data", "M1", "fallback"]
    summ = df.groupby(["scenario", "c", "method"])[metrics].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(f"semisynthetic_gmc_summary_{tag}.csv", index=False)
    for (sc, c), g in summ.groupby(["scenario", "c"]):
        print(f"\n=== {sc}, boundary offset c={c} ===")
        print(f"{'method':<16s} {'cost':>13s} {'gap/hole':>13s} {'true_fav':>13s} {'svm':>13s} {'dist':>7s}")
        for _, r in g.iterrows():
            print(f"{r['method']:<16s} {r['cost_mean']:.3f}+/-{r['cost_std']:.3f} "
                  f"{r['bad_rate_mean']:.3f}+/-{r['bad_rate_std']:.3f} "
                  f"{r['true_fav_mean']:.3f}+/-{r['true_fav_std']:.3f} "
                  f"{r['svm_accept_mean']:.3f}+/-{r['svm_accept_std']:.3f} "
                  f"{r['dist_to_data_mean']:.3f}")
    cands = sorted(m for m in df.method.unique() if m.startswith(("PairCapped", "Snapshot", "RPHCR_component")))
    prow = []
    print("\npaired differences A - B (sign-flip p):")
    for (sc, c), g in df.groupby(["scenario", "c"]):
        for a in cands:
            for b in ("PairSupport", "DTMall", "DTMcore", "Naive", "AR", "ROAR", "DTMonly_vertex", "RPHCR_vertex"):
                pa, pb = g[g.method == a].set_index("seed"), g[g.method == b].set_index("seed")
                line, txt = {"scenario": sc, "c": c, "A": a, "B": b}, []
                for m in ("cost", "bad_rate", "true_fav", "svm_accept"):
                    dd = (pa[m] - pb[m]).dropna().values
                    line[f"{m}_diff"], line[f"{m}_p"] = float(dd.mean()), signflip_p(dd)
                    txt.append(f"{m} {dd.mean():+.3f} (p={line[f'{m}_p']:.3f})")
                prow.append(line)
                print(f"  [{sc}, c={c}] {a} - {b}: " + "  ".join(txt))
    pd.DataFrame(prow).to_csv(f"semisynthetic_gmc_paired_{tag}.csv", index=False)
    print(f"Saved semisynthetic_gmc_{{seeds,summary,paired}}_{tag}.csv and semisynthetic_gmc_*.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--scenarios", default="two_routes,ring")
    ap.add_argument("--c", default="0.0,0.25", help="deployed boundary offsets")
    ap.add_argument("--lams", default="0.1", help="cap scale(s) between birth and death")
    ap.add_argument("--n-fav", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--h", type=float, default=0.02)
    ap.add_argument("--mass", type=float, default=SR.MASS)
    ap.add_argument("--isolate-seeds", action="store_true",
                    help="run each (scenario, seed) in its own process")
    ap.add_argument("--_worker", nargs=2, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    SR.MASS = a.mass
    cs = [float(x) for x in a.c.split(",")]
    lams = [float(x) for x in a.lams.split(",")]
    if a._worker:
        _worker(a._worker[0], int(a._worker[1]), cs, lams, a.n_fav, a.n_test, a.h)
        sys.exit(0)
    main(a.n_seeds, a.scenarios.split(","), cs, lams, a.n_fav, a.n_test, a.h,
         isolate=a.isolate_seeds)
