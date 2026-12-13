"""
phcr_core.py -- shared implementation used by every experiment.

  * build_tree      subsample -> PCA -> DTM -> DTM-Rips filtration (GUDHI,
                    weighted Rips, p = 1; max dimension 2) -> persistence pairs
                    under the canonical simplex order of Definition 3
  * seps_from_tree  persistent support S_eps: keep pairs with persistence
                    >= eta * (max persistence in that degree), take the
                    simplicial closure, return its vertices
  * split_present_future  the feature-based PRESENT/FUTURE covariate shift
  * future_ensemble       the bootstrap logistic-regression ensemble behind M2
  * naive, face, phcr, rphcr  recourse methods (rphcr = Algorithm 1)

Defaults: n_sub = 300, PCA dim = 10, DTM mass m = 0.10, eta = 0.05.
"""
import numpy as np
from collections import defaultdict
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from scipy.spatial.distance import pdist, squareform
from gudhi.dtm_rips_complex import DTMRipsComplex

SEED, MASS, N_SUB, PCA_DIM = 0, 0.10, 300, 10
MIN_PERS_FRAC = 0.05
N_BOOTSTRAP, BOOT_FRAC = 100, 0.20
SPLIT_FEATURE = {"adult": "age", "heloc": "x10", "gmc": "age"}
PRESENT_FRAC_BY_DATASET = {"adult": 0.80, "heloc": 0.50, "gmc": 0.80}


def _canonical_persistence_pairs(st, verbose=False):
    simplices, t_list, dim_list = [], [], []
    for simplex, t in st.get_filtration():
        simplices.append(tuple(simplex))
        t_list.append(t)
        dim_list.append(len(simplex) - 1)
    n = len(t_list)
    t_arr = np.asarray(t_list, dtype=np.float64)
    dim_arr = np.asarray(dim_list, dtype=np.int64)

    order = np.lexsort((dim_arr, t_arr))
    t_sorted = t_arr[order]
    d_sorted = dim_arr[order]
    same_as_prev = (t_sorted[1:] == t_sorted[:-1]) & (d_sorted[1:] == d_sorted[:-1])
    breaks = np.flatnonzero(~same_as_prev) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [n]))

    new_vals = t_arr.copy()
    n_tied_groups = n_tied_simplices = 0
    for gs, ge in zip(starts, ends):
        if ge - gs <= 1:
            continue
        idx = order[gs:ge]
        n_tied_groups += 1
        n_tied_simplices += len(idx)
        lo_gap = t_sorted[gs] - t_sorted[gs - 1] if gs > 0 else np.inf
        hi_gap = t_sorted[ge] - t_sorted[ge - 1] if ge < n else np.inf
        local_eps = min(lo_gap, hi_gap) / (2 * len(idx) + 2)
        if not np.isfinite(local_eps) or local_eps <= 0:
            local_eps = 1e-12
    
        sub_order = sorted(idx, key=lambda i: simplices[i])
        for r, i in enumerate(sub_order):
            new_vals[i] = t_arr[i] + r * local_eps

    changed = np.flatnonzero(new_vals != t_arr)
    for i in changed:
        st.assign_filtration(list(simplices[i]), float(new_vals[i]))
    if changed.size and hasattr(st, "initialize_filtration"):
        st.initialize_filtration()
    st.compute_persistence()
    pairs = st.persistence_pairs()

    for i in changed:
        st.assign_filtration(list(simplices[i]), float(t_arr[i]))
    if changed.size and hasattr(st, "initialize_filtration"):
        st.initialize_filtration()

    if verbose:
        print(f"  canonical order: {n_tied_groups} genuinely tied "
              f"(same value, same dimension) groups affecting "
              f"{n_tied_simplices}/{n} simplices")
    return pairs, n_tied_groups, n_tied_simplices


def build_tree(X_fav, seed=0, mass=None, n_sub=None, pca_dim=None, canonical_order=True):
    mass    = MASS    if mass    is None else mass
    n_sub   = N_SUB   if n_sub   is None else n_sub
    pca_dim = PCA_DIM if pca_dim is None else pca_dim
    rng = np.random.default_rng(seed)
    n_sub = min(n_sub, len(X_fav))
    sub = rng.choice(len(X_fav), n_sub, replace=False)
    X = X_fav[sub]
    pca = PCA(n_components=min(pca_dim, X.shape[1], n_sub - 1), random_state=0).fit(X)
    X_lat = pca.transform(X).astype(np.float64)
    k = max(1, int(np.ceil(mass * n_sub)))
    D = squareform(pdist(X_lat))
    dtm = np.sqrt((np.sort(D ** 2, axis=1)[:, 0:k]).mean(axis=1))
    st = DTMRipsComplex(points=X_lat, k=k).create_simplex_tree(max_dimension=2)
    if canonical_order:
        pairs, _, _ = _canonical_persistence_pairs(st)
    else:
        st.compute_persistence()
        pairs = st.persistence_pairs()
    return X, dtm, st, pairs


def seps_from_tree(pairs, st, eta=MIN_PERS_FRAC, drop_finite_h0=False, keep_dims=(0, 1, 2),
                   absolute_eps=None):
    by = defaultdict(list)
    for sb, sd in pairs:
        if len(sb) == 0:
            continue
        dim = len(sb) - 1
        bv = st.filtration(sb)
        dv = st.filtration(sd) if len(sd) > 0 else float("inf")
        by[dim].append((bv, dv))
    cut = {}
    for dim, items in by.items():
        finite = [d - b for b, d in items if d != float("inf")]
        cut[dim] = (absolute_eps if absolute_eps is not None
                    else eta * max(finite)) if finite else 0.0

    V = set()
    for sb, sd in pairs:
        if len(sb) == 0:
            continue
        dim = len(sb) - 1
        if dim not in keep_dims:
            continue
        bv = st.filtration(sb)
        dv = st.filtration(sd) if len(sd) > 0 else float("inf")
        pers = float("inf") if dv == float("inf") else dv - bv

        if dim == 0 and drop_finite_h0:
            if pers != float("inf"):
                continue                       
        else:
            if pers == float("inf"):
                if dim != 0:
                    continue                   
            elif pers < cut.get(dim, 0.0) - 1e-9:
                continue
        for v in sb:
            V.add(int(v))
        for v in sd:
            V.add(int(v))                      
    return sorted(V)


def build_s_eps(X_fav, eta=MIN_PERS_FRAC, drop_finite_h0=False, keep_dims=(0, 1, 2),
                absolute_eps=None, seed=0, mass=None, n_sub=None, pca_dim=None,
                canonical_order=True):
    X, dtm, st, pairs = build_tree(X_fav, seed=seed, mass=mass, n_sub=n_sub,
                                    pca_dim=pca_dim, canonical_order=canonical_order)
    V = seps_from_tree(pairs, st, eta, drop_finite_h0, keep_dims, absolute_eps)
    if not V:
        return X[:0], dtm[:0]
    return X[V], dtm[V]


def split_present_future(X, y, feature_names, dataset, seed=None):
    feat = SPLIT_FEATURE[dataset]
    if feat not in feature_names:
        feat = feature_names[0]
    values = X[:, feature_names.index(feat)]
    pf = PRESENT_FRAC_BY_DATASET[dataset]
    cutoff = float(np.quantile(values, 1.0 - pf))
    pm = values >= cutoff
    Xp, yp, Xf, yf = X[pm], y[pm], X[~pm], y[~pm]
    s = SEED if seed is None else seed
    rng2 = np.random.default_rng(s + 1)
    perm = rng2.permutation(len(Xp))
    ntr = int(0.80 * len(Xp))
    return (Xp[perm[:ntr]], yp[perm[:ntr]], Xp[perm[ntr:]], Xf, yf, feat)


def future_ensemble(X_fut, y_fut, B=N_BOOTSTRAP, frac=BOOT_FRAC, seed=None):
    s = SEED if seed is None else seed
    rng_b = np.random.default_rng(s + 2)
    out = []
    for _ in range(B):
        idx = rng_b.choice(len(X_fut), size=int(frac * len(X_fut)), replace=False)
        if len(np.unique(y_fut[idx])) < 2:
            continue
        c = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
        c.fit(X_fut[idx], y_fut[idx])
        out.append((c.coef_.ravel().astype(np.float64), float(c.intercept_[0])))
    return out

def naive(x, X_fav, w, b):
    valid = (X_fav @ w + b) >= 0
    pool = X_fav[valid] if valid.any() else X_fav
    return pool[int(np.argmin(np.linalg.norm(pool - x, axis=1)))]


def face_setup(X_fav, w, b, k=10):
    from sklearn.neighbors import kneighbors_graph
    from scipy.sparse.csgraph import dijkstra
    A = kneighbors_graph(X_fav, k, mode="distance", include_self=False)
    A = A.maximum(A.T)
    valid = (X_fav @ w + b) >= 0
    if valid.any():
        _, _, sources = dijkstra(A, directed=False, indices=np.where(valid)[0],
                                 return_predecessors=True, min_only=True)
    else:
        sources = np.full(len(X_fav), -1, dtype=np.int64)
    return valid, sources


def face(x, X_fav, valid, sources):
    d = np.linalg.norm(X_fav - x, axis=1)
    start = int(np.argmin(d))
    end = int(sources[start]) if sources[start] != -9999 else -1
    if end < 0 or not valid[end]:
        if valid.any():
            c = X_fav[valid]
            return c[int(np.argmin(np.linalg.norm(c - x, axis=1)))]
        return X_fav[start]
    return X_fav[end]


def phcr(x, S_X, w, b):
    valid = (S_X @ w + b) >= 0
    pool = S_X[valid] if valid.any() else S_X
    return pool[int(np.argmin(np.linalg.norm(pool - x, axis=1)))]


def rphcr(x, S_X, S_dtm, thr, w, b):
    """Algorithm 1 (RPHCR): nearest accepted support vertex with DTM <= thr.
    If no deep vertex is accepted, fall back to all accepted vertices (PHCR)."""
    acc = (S_X @ w + b) >= 0
    pool = S_X[(S_dtm <= thr) & acc]
    if len(pool) == 0:
        pool = S_X[acc] if acc.any() else S_X
    return pool[int(np.argmin(np.linalg.norm(pool - x, axis=1)))]

