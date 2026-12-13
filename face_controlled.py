"""
face_controlled.py -- FACE (and Naive, as a consistency check) on the controlled
setups of synthetic_ring.py and semisynthetic_gmc.py.

The data, labels, deployed boundaries, rejected applicants and future SVMs are
regenerated with exactly the same random streams as those scripts, so the rows
are paired seed-by-seed with their results (Naive reproduces their Naive rows).
No persistence computation is needed.

Run (after `python preprocess.py --dataset gmc`):
    python face_controlled.py
Output: face_controlled_seeds.csv
"""
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from sklearn.neighbors import kneighbors_graph
from sklearn.svm import SVC

import semisynthetic_gmc as SS
import synthetic_ring as SR


def face_setup(X, w, b, k=10):
    A = kneighbors_graph(X, k, mode="distance", include_self=False)
    A = A.maximum(A.T)
    valid = (X @ w + b) >= 0
    _, _, src = dijkstra(A, directed=False, indices=np.where(valid)[0],
                         return_predecessors=True, min_only=True)
    return valid, src


def face(R, X, valid, src):
    out = []
    for x in R:
        s = int(np.argmin(np.linalg.norm(X - x, axis=1)))
        e = int(src[s])
        if e < 0 or not valid[e]:
            c = X[valid]
            out.append(c[np.argmin(np.linalg.norm(c - x, axis=1))])
        else:
            out.append(X[e])
    return np.array(out)


def semisynthetic_rows(n_seeds=10, n_fav=300, n_test=300):
    rows, Zall = [], SS.load_points()
    for sc in ["two_routes", "ring"]:
        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(Zall))
            half = len(idx) // 2
            pres, fut = Zall[idx[:half]], Zall[idx[half:]]
            fp = pres[SS.truth(pres, sc)]
            X = fp[rng.choice(len(fp), n_fav, replace=False)]
            F = fut[rng.choice(len(fut), min(4000, len(fut)), replace=False)]
            yF = SS.truth(F, sc).astype(int)
            fl = rng.random(len(yF)) < .02
            yF[fl] = 1 - yF[fl]
            svm = SVC(kernel="rbf", C=10.0, gamma="scale").fit(F, yF)
            for c in [0.0, 0.25]:
                u, b = SS.deployed(sc, c)
                T = pres[rng.choice(len(pres), min(4 * n_test, len(pres)), replace=False)]
                rej = T[T @ u + b < 0][:n_test]
                acc = X[X @ u + b >= 0]
                v, s = face_setup(X, u, b)
                Z = {"Naive": acc[cKDTree(acc).query(rej)[1]], "FACE": face(rej, X, v, s)}
                for m, z in Z.items():
                    rows.append(dict(setup="semi_" + sc, c=c, seed=seed, method=m,
                                     cost=np.linalg.norm(z - rej, axis=1).mean(),
                                     bad=SS.bad_region(z, sc).mean(),
                                     true_fav=SS.truth(z, sc).mean(),
                                     svm=svm.predict(z).mean()))
    return rows


def ring_rows(n_seeds=10, n=300):
    rows = []
    for sc in ["uniform", "sparse_arc"]:
        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            X = SR.sample_ring(n, rng, sc)
            Ff = SR.sample_ring(2 * n, rng, sc)
            Fh = SR.sample_annulus(n, rng, 0.0, SR.R - SR.BAND - 0.1)
            Fo = SR.sample_annulus(n, rng, SR.R + SR.BAND + 0.2, SR.R + 3.0)
            svm = SVC(kernel="rbf", C=10.0, gamma="scale").fit(
                np.vstack([Ff, Fh, Fo]), np.r_[np.ones(len(Ff)), np.zeros(len(Fh) + len(Fo))])
            T = np.vstack([SR.sample_ring(n, rng, sc),
                           SR.sample_annulus(n, rng, SR.R + SR.BAND + 0.2, SR.R + 3.0)])
            for c in [0.0, 0.75]:
                w, b = np.array([1.0, 0.0]), -c
                rej = T[T @ w + b < 0]
                acc = X[X @ w + b >= 0]
                v, s = face_setup(X, w, b)
                Z = {"Naive": acc[cKDTree(acc).query(rej)[1]], "FACE": face(rej, X, v, s)}
                for m, z in Z.items():
                    r = np.linalg.norm(z, axis=1)
                    rows.append(dict(setup="ring_" + sc, c=c, seed=seed, method=m,
                                     cost=np.linalg.norm(z - rej, axis=1).mean(),
                                     bad=(r < SR.R - SR.BAND).mean(),
                                     true_fav=(np.abs(r - SR.R) <= SR.BAND).mean(),
                                     svm=svm.predict(z).mean()))
    return rows


if __name__ == "__main__":
    df = pd.DataFrame(semisynthetic_rows() + ring_rows())
    df.to_csv("face_controlled_seeds.csv", index=False)
    print(df.groupby(["setup", "c", "method"])[["cost", "bad", "true_fav", "svm"]].mean().round(3).to_string())
