"""
simplex_interior.py -- vertex projection vs projection onto the interior of
the simplices of S_eps (continuous recourse) on the real present/future split.

Run:  python simplex_interior.py --dataset heloc
"""
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import pdist

import phcr_core as C
from phcr_core import build_tree, split_present_future, future_ensemble

MIN_PERS_FRAC = C.MIN_PERS_FRAC


def build_seps_with_simplices(X_fav, eta=MIN_PERS_FRAC):
    Xs, dtm, st, pairs = build_tree(X_fav)
    by_dim = defaultdict(list)
    for sb, sd in pairs:
        if len(sb) == 0 or len(sd) == 0:
            continue
        dim = len(sb) - 1
        b, d = st.filtration(sb), st.filtration(sd)
        by_dim[dim].append((b, d))
    cut = {}
    for dim, items in by_dim.items():
        fin = [d - b for b, d in items if d != float("inf")]
        cut[dim] = eta * max(fin) if fin else 0.0

    keep_simplices = []          
    vert = set()
    for sb, sd in pairs:
        if len(sb) == 0:
            continue
        dim = len(sb) - 1
        bv = st.filtration(sb)
        dv = st.filtration(sd) if len(sd) > 0 else float("inf")
        pers = float("inf") if dv == float("inf") else dv - bv
        if pers == float("inf"):
            if dim != 0:
                continue
        else:
            if pers < cut.get(dim, 0.0) - 1e-9:
                continue
        for s in (sb, sd):
            if len(s) == 0:
                continue
            keep_simplices.append(tuple(int(v) for v in s))
            for v in s:
                vert.add(int(v))
    closed = set()
    for s in keep_simplices:
        s = tuple(sorted(s))
        for r in range(1, len(s) + 1):
            from itertools import combinations
            for f in combinations(s, r):
                closed.add(f)
    return Xs, dtm, sorted(closed, key=len), sorted(vert)


def project_to_simplex(x, V):
    k = len(V)
    if k == 1:
        p = V[0]
        return p, float(np.linalg.norm(p - x))
    V = np.asarray(V)                        # (k, d)
    a0 = np.full(k, 1.0 / k)
    obj = lambda a: float(np.sum((a @ V - x) ** 2))
    cons = [{"type": "eq", "fun": lambda a: a.sum() - 1.0}]
    bnds = [(0.0, 1.0)] * k
    res = minimize(obj, a0, method="SLSQP", bounds=bnds, constraints=cons,
                   options={"maxiter": 100, "ftol": 1e-9})
    p = res.x @ V
    return p, float(np.linalg.norm(p - x))


def main(dataset, max_rejected=None):
    P = np.load(f"processed_{dataset}.npz", allow_pickle=True)
    X, y = P["X"], P["y"]
    fn = list(P["feature_names"])
    X_tr, y_tr, X_te, X_fut, y_fut, feat = split_present_future(X, y, fn, dataset)

    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X_tr, y_tr)
    w = clf.coef_.ravel().astype(np.float64)
    b = float(clf.intercept_[0])

    rejected = X_te[(X_te @ w + b) < 0.0].astype(np.float64)
    if max_rejected:
        rejected = rejected[:max_rejected]

    X_fav = X_tr[y_tr == 1].astype(np.float64)
    Xs, dtm, simplices, verts = build_seps_with_simplices(X_fav)
    print(f"{dataset}: |S_eps|={len(verts)} vertices, {len(simplices)} simplices, "
          f"rejected={len(rejected)}")

    acc = {v for v in verts if float(Xs[v] @ w + b) >= 0.0}
    feas_simplices = [s for s in simplices if all(v in acc for v in s)]
    feas_verts = [v for v in verts if v in acc]
    if not feas_simplices:
        feas_simplices = [(v,) for v in feas_verts]
    print(f"  feasible: {len(feas_verts)} vertices, {len(feas_simplices)} simplices")

    ens = future_ensemble(X_fut, y_fut)
    W = np.array([ww for ww, _ in ens]); B = np.array([bb for _, bb in ens])
    X_fav_fut = X_fut[y_fut == 1].astype(np.float64)
    Sfut_X, _, _, _ = build_seps_with_simplices(X_fav_fut)
    thr = float(np.median(pdist(Sfut_X))) if len(Sfut_X) > 1 else np.inf
    knn_fut = NearestNeighbors(n_neighbors=1).fit(X_fav_fut)
    knn_topo = NearestNeighbors(n_neighbors=1).fit(Sfut_X)

    def evaluate(Z):
        m2 = float((Z @ W.T + B >= 0).mean(axis=1).mean())
        topo = float((knn_topo.kneighbors(Z)[0].ravel() <= thr).mean())
        knn = float(knn_fut.kneighbors(Z)[0].ravel().mean())
        cost = float(np.linalg.norm(Z - rejected, axis=1).mean())
        return m2, topo, knn, cost

    
    Vpts = Xs[feas_verts]
    nn_v = NearestNeighbors(n_neighbors=1).fit(Vpts)
    Zv = Vpts[nn_v.kneighbors(rejected)[1].ravel()]

    
    Zi = np.empty_like(rejected)
    for r, x in enumerate(rejected):
        best_p, best_d = None, np.inf
        for s in feas_simplices:
            p, d = project_to_simplex(x, [Xs[v] for v in s])
            if d < best_d:
                best_d, best_p = d, p
        Zi[r] = best_p

    rows = []
    for name, Z in [("vertex", Zv), ("simplex-interior", Zi)]:
        m2, topo, knn, cost = evaluate(Z)
        rows.append({"variant": name, "M_2": round(m2, 3),
                     "TopoPlaus": round(topo, 3), "kNN": round(knn, 3),
                     "cost": round(cost, 3)})
        print(f"  {name:16s} M2={m2:.3f} Topo={topo:.3f} kNN={knn:.3f} cost={cost:.3f}")

    pd.DataFrame(rows).to_csv(f"simplex_interior_{dataset}.csv", index=False)
    print(f"Saved simplex_interior_{dataset}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["adult", "heloc", "gmc"])
    ap.add_argument("--max-rejected", type=int, default=None,
                    help="Cap rejected set (the per-simplex QP is the bottleneck).")
    a = ap.parse_args()
    main(a.dataset, max_rejected=a.max_rejected)
