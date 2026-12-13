"""
genre_baseline.py -- GenRe (Garg, Nagalapatti & Sarawagi, ICLR 2025) as a baseline
under our present/future protocol, compared with RPHCR on the same seeds.

Port of the authors' code (github.com/prateekgargX/genre: models/binnedpm.py
PairedTransformerBinned, models/utils.py, data/pair_data.py StochasticPairsImmut,
scripts/train_bpm.py):
  * features min-max scaled to [0, 1] (fitted on present-train), 50 bins per feature
  * training pairs (x, x+): x in D_src = {h(x) <= gamma}, x+ in D_tgt = {h(x) > gamma, y = 1},
    x+ ~ Q(x+|x) proportional to exp(-lambda * ||x - x+||_1), truncated to the top-K, resampled
    every epoch (gamma = 0.7, lambda = 5, K = 1000 as in the authors' code)
  * encoder-decoder Transformer, embedding 32, 8 heads, feed-forward 32, dropout .1,
    per-feature real embeddings, learned position embeddings, 16 + 16 layers by default
  * loss: soft-binned cross-entropy (paper Eq. 8); Adam; best epoch by validation loss
  * inference (paper Alg. 2): temperature tau = 10, sigma = 0, 10 samples per x, keep the one
    with the highest h(x+); one-hot blocks projected to a valid category
Deviations from the paper, forced by our protocol:
  * h is the deployed logistic regression of Table 2 (the paper trains an ANN on RF labels)
  * no immutability constraint (none of the Table 2 methods enforce one; --immutable adds it)
  * training length: the authors train 2,000 epochs (lr 1e-4) on a GPU and keep the best
    validation epoch. Defaults here are the same; --epochs/--lr/--layers/--batch can be reduced
    on a CPU (report the setting). Training is checkpointed, so --max-minutes splits it over calls.

Evaluation: identical to Table 2 (M1, M2, TopoPlaus, k-NN, IsoF, LOF, cost in the standardised
space), using shift_robustness.run_once for Naive / FACE / PHCR / RPHCR on the same seed.

Run (after preprocess.py):
    python genre_baseline.py --dataset heloc --n-seeds 10
    python genre_baseline.py --dataset adult --n-seeds 10
    python genre_baseline.py --dataset gmc   --n-seeds 10
Output: genre_baseline_{seeds,summary,paired}_{dataset}.csv; per-seed results genre_baseline_{dataset}_seed*.json
(resumable: finished seeds and partially trained models are kept)
"""
import argparse
import itertools
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.spatial.distance import pdist
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

import phcr_core as pc
import shift_robustness as sr

warnings.filterwarnings("ignore")
METRICS = ("M1", "M2", "topo", "knn", "iso", "lof", "cost")
IMMUTABLE_PREFIX = {"adult": ("sex", "race")}


# ----------------------------------------------------------------------------- model (port)
class RealEmbeddingNet(nn.Module):
    def __init__(self, n, emb):
        super().__init__()
        self.models = nn.ModuleList([nn.Sequential(nn.Linear(1, emb), nn.ReLU(), nn.Linear(emb, emb))
                                     for _ in range(n)])
        self.emb = emb

    def forward(self, x):
        return torch.cat([m(x[:, i].view(-1, 1)).view(-1, 1, self.emb)
                          for i, m in enumerate(self.models[:x.shape[1]])], dim=1)


class LearnedPositionEncoding(nn.Module):
    def __init__(self, emb, dropout, max_len):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.pe = nn.Parameter(torch.zeros(max_len, emb))
        nn.init.normal_(self.pe, 0, 0.02)

    def forward(self, x):
        return self.dropout(x + self.pe[:x.size(1)].view(1, x.size(1), -1))


def causal_mask(sz):
    m = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
    return m.float().masked_fill(m == 0, float("-inf")).masked_fill(m == 1, 0.0)


class PairedTransformerBinned(nn.Module):
    def __init__(self, n_bins, d, layers=16, emb=32, nhead=8, ff=32, dropout=0.1):
        super().__init__()
        self.transformer = nn.Transformer(d_model=emb, nhead=nhead, num_encoder_layers=layers,
                                          num_decoder_layers=layers, dim_feedforward=ff,
                                          dropout=dropout, batch_first=True)
        self.real_embed = RealEmbeddingNet(d + 1, emb)
        self.pos = LearnedPositionEncoding(emb, dropout, d + 1)
        self.register_buffer("cmask", causal_mask(d + 1))
        self.fc = nn.Linear(emb, n_bins)
        self.register_buffer("bins", torch.linspace(0, 1, n_bins + 1)[:-1])
        self.n_bins, self.d = n_bins, d

    def forward(self, xf, yf, xcf, ycf):
        src = torch.cat((2 * yf - 1, xf), 1)
        tgt = torch.cat((2 * ycf - 1, xcf), 1)
        out = self.transformer(self.pos(self.real_embed(src)), self.pos(self.real_embed(tgt)),
                               tgt_mask=self.cmask, tgt_is_causal=True)
        logp = self.fc(out)[:, :-1].log_softmax(-1)
        w = (-(self.n_bins ** 2) * (xcf[:, :, None] - self.bins.view(1, -1)) ** 2 / 2).softmax(-1)
        return -(logp * w).sum(-1).sum(-1)

    @torch.no_grad()
    def sample(self, xf, temp=10.0, sigma=0.0):
        self.eval()
        n = xf.shape[0]
        yf, y = torch.zeros(n, 1), torch.ones(n, 1)
        mem = self.transformer.encoder(self.pos(self.real_embed(torch.cat((2 * yf - 1, xf), 1))))
        hist = torch.zeros(n, 0)
        for i in range(self.d):
            tgt = self.pos(self.real_embed(torch.cat((2 * y - 1, hist), 1)))
            logits = temp * self.fc(self.transformer.decoder(tgt, mem, causal_mask(i + 1)))[:, -1]
            k = torch.multinomial(logits.softmax(-1), 1)
            val = self.bins[k] + sigma * torch.randn(n, 1)
            hist = torch.cat((hist, val), 1)
        return hist


# ----------------------------------------------------------------------------- data helpers
def onehot_blocks(fn):
    blocks = {}
    for i, f in enumerate(fn):
        if "_" in f and not f.startswith("x"):
            blocks.setdefault(f.split("_")[0], []).append(i)
    return list(blocks.values())


def project_categoricals(Z01, blocks):
    """Snap each one-hot block (drop-first encoding) to its most likely category."""
    Z = Z01.copy()
    for idx in blocks:
        v = np.column_stack([1.0 - Z[:, idx].sum(1), Z[:, idx]])
        win = v.argmax(1)
        Z[:, idx] = 0.0
        for j, col in enumerate(idx):
            Z[win == j + 1, col] = 1.0
    return Z


def make_pairs_sampler(Xs, Xt, lam, K, immut=None):
    """Top-K truncated Q(x+|x) proportional to exp(-lam * L1); returns (idx, prob) arrays."""
    D = torch.cdist(torch.tensor(Xs), torch.tensor(Xt), p=1)
    W = torch.exp(-lam * D)
    if immut is not None and len(immut):
        same = torch.cdist(torch.tensor(Xs[:, immut]), torch.tensor(Xt[:, immut]), p=1) == 0
        W = W * same
    k = min(K, Xt.shape[0])
    top = torch.topk(W, k=k, largest=True)
    p = top.values / top.values.sum(-1, keepdim=True).clamp_min(1e-300)
    return top.indices.numpy(), p.numpy()


def sample_pairs(idx, prob, rng):
    c = prob.cumsum(1)
    u = rng.random((len(idx), 1))
    j = np.minimum((c < u).sum(1), idx.shape[1] - 1)
    return idx[np.arange(len(idx)), j]


def train_genre(Xs, Xt, d, args, seed, log=print, ckpt=None):
    """Algorithm 1 of the paper. Resumable: if `ckpt` is given, state is saved at every
    evaluation and when the per-call time budget (--max-minutes) runs out; the function then
    returns (None, info) and the next call continues from the checkpoint."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ps, pt = rng.permutation(len(Xs)), rng.permutation(len(Xt))
    ns, nt = int(.9 * len(Xs)), int(.9 * len(Xt))
    tr = make_pairs_sampler(Xs[ps[:ns]], Xt[pt[:nt]], args.lam, args.topk, args.immut_idx)
    va = make_pairs_sampler(Xs[ps[ns:]], Xt[pt[nt:]], args.lam, args.topk, args.immut_idx)
    Xs_tr, Xt_tr, Xs_va, Xt_va = (torch.tensor(a, dtype=torch.float32, device=args.device) for a in
                                  (Xs[ps[:ns]], Xt[pt[:nt]], Xs[ps[ns:]], Xt[pt[nt:]]))
    model = PairedTransformerBinned(50, d, layers=args.layers).to(args.device)
    for p_ in model.parameters():
        if p_.dim() > 1:
            nn.init.xavier_uniform_(p_)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best, best_state, best_ep, start, used = np.inf, None, -1, 0, 0.0
    if ckpt and os.path.exists(ckpt):
        c = torch.load(ckpt, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
        best, best_state, best_ep, start, used = c["best"], c["best_state"], c["best_ep"], c["epoch"], c["used"]
        rng.bit_generator.state = c["rng"]
        log(f"    resumed at epoch {start} (best val {best:.3f} at {best_ep})")
    t0 = time.time()
    z1 = lambda n: torch.zeros(n, 1, device=args.device)
    o1 = lambda n: torch.ones(n, 1, device=args.device)

    def save(ep):
        if ckpt:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "best": best,
                        "best_state": best_state, "best_ep": best_ep, "epoch": ep,
                        "used": used + (time.time() - t0) / 60, "rng": rng.bit_generator.state}, ckpt)

    ep = start
    for ep in range(start, args.epochs):
        model.train()
        j = torch.as_tensor(sample_pairs(*tr, rng), device=args.device)
        order = torch.as_tensor(rng.permutation(len(j)), device=args.device)
        for s in range(0, len(order), args.batch):
            b = order[s:s + args.batch]
            loss = model(Xs_tr[b], z1(len(b)), Xt_tr[j[b]], o1(len(b))).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep % args.eval_every == 0 or ep == args.epochs - 1:
            model.eval()
            with torch.no_grad():
                jv = torch.as_tensor(sample_pairs(*va, np.random.default_rng(seed + 99)), device=args.device)
                vl = float(torch.cat([model(Xs_va[s:s + args.batch], z1(len(jv[s:s + args.batch])),
                                            Xt_va[jv[s:s + args.batch]], o1(len(jv[s:s + args.batch])))
                                      for s in range(0, len(jv), args.batch)]).mean())
            if vl < best:
                best, best_ep = vl, ep
                best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
            log(f"    epoch {ep:4d}  train {float(loss):.3f}  val {vl:.3f}  best {best:.3f}@{best_ep}")
            save(ep + 1)
        if (time.time() - t0) / 60 > args.max_minutes and ep < args.epochs - 1:
            save(ep + 1)
            log(f"    time budget used at epoch {ep}; checkpoint saved, rerun to continue")
            return None, {}
    model.load_state_dict(best_state)
    return model.cpu(), {"best_epoch": best_ep, "epochs_run": ep + 1, "best_val": best,
                         "train_minutes": used + (time.time() - t0) / 60}


# ----------------------------------------------------------------------------- one seed
def run_seed(dataset, seed, args, log=print):
    P = np.load(f"processed_{dataset}.npz", allow_pickle=True)
    X, y = P["X"].astype(np.float64), P["y"]
    fn = [str(f) for f in P["feature_names"]]
    X_tr, y_tr, X_te, X_fut, y_fut = sr.split(X, y, fn, dataset, "orig", seed)
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X_tr, y_tr)
    w, b = clf.coef_.ravel(), float(clf.intercept_[0])
    R = X_te[(X_te @ w + b) < 0.0]
    if args.max_rejected:
        R = R[:args.max_rejected]

    lo, hi = X_tr.min(0), X_tr.max(0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    to01 = lambda A: np.clip((A - lo) / span, 0, 1)
    back = lambda A: A * span + lo
    h = lambda A: clf.predict_proba(A)[:, 1]
    hp = h(X_tr)
    Xs = to01(X_tr[hp <= args.gamma]).astype(np.float32)
    Xt = to01(X_tr[(hp > args.gamma) & (y_tr == 1)]).astype(np.float32)
    args.immut_idx = [i for i, f in enumerate(fn) if args.immutable and
                      f.split("_")[0] in IMMUTABLE_PREFIX.get(dataset, ())]
    log(f"  seed {seed}: |D_src| = {len(Xs)}, |D_tgt| = {len(Xt)}, rejected = {len(R)}, d = {X.shape[1]}")
    ckpt = f"genre_ckpt_{dataset}{args.tag and '_' + args.tag}_seed{seed}.pt"
    model, info = train_genre(Xs, Xt, X.shape[1], args, seed, log, ckpt=ckpt)
    if model is None:
        return None

    t0 = time.time()
    torch.manual_seed(seed + 1)
    R01 = torch.tensor(to01(R), dtype=torch.float32)
    blocks = onehot_blocks(fn)
    best_z, best_p = None, None
    for _ in range(args.n_samples):
        Z01 = torch.cat([model.sample(R01[s:s + 1024], temp=args.temp)
                         for s in range(0, len(R01), 1024)]).numpy().astype(np.float64)
        Z = back(project_categoricals(Z01, blocks))
        pz = h(Z)
        if best_z is None:
            best_z, best_p = Z, pz
        else:
            upd = pz > best_p
            best_z[upd], best_p[upd] = Z[upd], pz[upd]
    info["sample_seconds"] = time.time() - t0

    # ---- Table 2 evaluation (same objects as shift_robustness.run_once) ----
    X_fav_fut = X_fut[y_fut == 1]
    if args.persistence:
        Xf, _, st_f, pairs_f = pc.build_tree(X_fav_fut, seed=seed)
        Sfut = Xf[pc.seps_from_tree(pairs_f, st_f, pc.MIN_PERS_FRAC, False, (0, 1, 2))]
    else:
        Sfut = sr.sample_latent(X_fav_fut, seed)[0]
    topo_thr = float(np.median(pdist(Sfut)))
    nn_topo = NearestNeighbors(n_neighbors=1).fit(Sfut)
    nn5 = NearestNeighbors(n_neighbors=5).fit(X_fav_fut)
    iso = IsolationForest(n_estimators=100, random_state=seed).fit(X_fav_fut)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X_fav_fut)
    ens = pc.future_ensemble(X_fut, y_fut, seed=seed)
    W, B = np.array([e[0] for e in ens]), np.array([e[1] for e in ens])
    Zm = best_z
    out = {"GenRe": {
        "M1": float(((Zm @ w + b) >= 0).mean()),
        "M2": float((Zm @ W.T + B >= 0).mean()),
        "topo": float((nn_topo.kneighbors(Zm)[0].ravel() <= topo_thr).mean()),
        "knn": float(nn5.kneighbors(Zm)[0].mean(axis=1).mean()),
        "iso": float((-iso.score_samples(Zm)).mean()),
        "lof": float((-lof.score_samples(Zm)).mean()),
        "cost": float(np.linalg.norm(Zm - R, axis=1).mean()), **info}}
    base = sr.run_once(dataset, "orig", seed, persistence=args.persistence,
                       max_rejected=args.max_rejected)
    for m in ("Naive", "FACE", "PHCR", "RPHCR"):
        out[m] = {k: base[m][k] for k in ("M2", "topo", "knn", "iso", "lof", "cost")}
        out[m]["M1"] = 1.0
    return out


def signflip_p(d):
    d = np.asarray(d, float)
    if np.allclose(d, 0):
        return 1.0
    s = np.array(list(itertools.product([1.0, -1.0], repeat=len(d))))
    return float((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def main(args):
    tag = args.dataset + (args.tag and "_" + args.tag)
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else list(range(args.n_seeds))
    for seed in seeds:
        cache = f"genre_baseline_{tag}_seed{seed}.json"
        if os.path.exists(cache):
            continue
        r = run_seed(args.dataset, seed, args)
        if r is None:
            print("  training not finished within --max-minutes; rerun the same command to resume")
            return
        json.dump(r, open(cache, "w"))
        g = r["GenRe"]
        print(f"  seed {seed} done: GenRe M1 {g['M1']:.3f} M2 {g['M2']:.3f} cost {g['cost']:.3f} | "
              f"RPHCR M2 {r['RPHCR']['M2']:.3f} cost {r['RPHCR']['cost']:.3f}", flush=True)
    done = {s: json.load(open(f"genre_baseline_{tag}_seed{s}.json")) for s in range(args.n_seeds)
            if os.path.exists(f"genre_baseline_{tag}_seed{s}.json")}
    if args.seeds and len(done) < args.n_seeds:
        print(f"  {len(done)}/{args.n_seeds} seeds finished; summary written once all are done")
        return
    rows = [{"seed": int(s), "method": m, **{k: v for k, v in r.items() if k in METRICS}}
            for s, rr in done.items() for m, r in rr.items()]
    df = pd.DataFrame(rows)
    df.to_csv(f"genre_baseline_seeds_{tag}.csv", index=False)
    summ = df.groupby("method")[list(METRICS)].agg(["mean", "std"])
    summ.columns = [f"{a}_{c}" for a, c in summ.columns]
    summ.to_csv(f"genre_baseline_summary_{tag}.csv")
    print(f"\n{tag}: mean over {df.seed.nunique()} seeds")
    print(df.groupby("method")[list(METRICS)].mean().loc[["GenRe", "Naive", "FACE", "PHCR", "RPHCR"]].round(3))
    prow = []
    for a, bm in [("RPHCR", "GenRe"), ("PHCR", "GenRe"), ("GenRe", "Naive")]:
        pa, pb = df[df.method == a].set_index("seed"), df[df.method == bm].set_index("seed")
        line = {"A": a, "B": bm}
        for k in METRICS[1:]:
            dd = (pa[k] - pb[k]).dropna().values
            line[f"{k}_diff"], line[f"{k}_p"] = float(dd.mean()), signflip_p(dd)
        prow.append(line)
        print(f"  {a} - {bm}: " + "  ".join(f"{k} {line[k+'_diff']:+.3f} (p={line[k+'_p']:.3f})"
                                            for k in METRICS[1:]))
    pd.DataFrame(prow).to_csv(f"genre_baseline_paired_{tag}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["adult", "heloc", "gmc"])
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--max-minutes", type=float, default=1e9,
                    help="time budget per call; training checkpoints and resumes on the next call")
    ap.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--lam", type=float, default=5.0)
    ap.add_argument("--gamma", type=float, default=0.7)
    ap.add_argument("--topk", type=int, default=1000)
    ap.add_argument("--temp", type=float, default=10.0)
    ap.add_argument("--n-samples", type=int, default=10)
    ap.add_argument("--immutable", action="store_true", help="paper's immutability constraint (Adult)")
    ap.add_argument("--no-persistence", action="store_true")
    ap.add_argument("--max-rejected", type=int, default=None)
    ap.add_argument("--seeds", default="", help="comma list of seeds to run (default: 0..n-seeds-1)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    a.persistence = not a.no_persistence
    torch.set_num_threads(a.threads or max(1, os.cpu_count() or 1))
    main(a)
