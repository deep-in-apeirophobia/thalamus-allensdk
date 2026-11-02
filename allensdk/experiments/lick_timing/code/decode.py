"""Time-resolved, cross-validated decoding with unit-count matching.

Contrasts (engaged go trials of the active block):
  hitmiss : hit vs miss, counts aligned to the change flash
  change  : change flash vs the preceding (repeated) flash of the same trial

Decoder: L2-regularised least-squares classifier (ridge regression on +-1 labels, which
for two classes is a shrinkage LDA) on sqrt spike counts in causal 50 ms windows
[t - 50 ms, t), stepped every 10 ms; features z-scored on the training fold; 5-fold CV.
Each repetition draws N units at random and, for hit/miss, balances classes by
subsampling the larger class. Null: labels permuted at the trial level (for the paired
change contrast, labels swapped within each trial), then the full repetition-averaged
pipeline rerun.

Usage:  OMP_NUM_THREADS=2 python decode.py <worker index> <n workers>
"""
import sys

import numpy as np

from common import GROUPS, PER, TASK_SESSIONS, load

WIDTH, STEP = 0.050, 0.010
ENDS = np.round(np.arange(-0.15, 0.7501, STEP), 3)
N_UNITS = (10, 20)
N_REPS, N_PERM, N_FOLD, LAM = 10, 25, 5, 1.0
MIN_CLASS = 10


def window_feats(C, w0, bin_size):
    """C (units, trials, bins) -> sqrt counts (T, trials, units) in causal windows ending at ENDS."""
    cs = np.concatenate([np.zeros(C.shape[:2] + (1,), np.int32), np.cumsum(C, axis=2, dtype=np.int32)], axis=2)
    i1 = np.round((ENDS - w0) / bin_size).astype(int)
    i0 = i1 - int(round(WIDTH / bin_size))
    X = cs[:, :, i1] - cs[:, :, i0]
    return np.ascontiguousarray(np.sqrt(X.transpose(2, 1, 0).astype(np.float32)))


def cv_acc(Xt, y, fold, lam=None):
    """Xt (T, n, d); y in {0,1}; fold ids. Returns accuracy per time point."""
    lam = LAM if lam is None else lam
    T, n, d = Xt.shape
    correct = np.zeros(T)
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        Xtr = Xt[:, tr]
        mu = Xtr.mean(1, keepdims=True)
        sd = Xtr.std(1, keepdims=True)
        sd[sd == 0] = 1
        Ztr, Zte = (Xtr - mu) / sd, (Xt[:, te] - mu) / sd
        ys = np.where(y[tr] == 1, 1.0, -1.0).astype(np.float32)
        b0 = ys.mean()
        ntr = tr.sum()
        ZtT = Ztr.transpose(0, 2, 1)
        A = ZtT @ Ztr / ntr + lam * np.eye(d, dtype=np.float32)
        b = ZtT @ (ys - b0) / ntr
        w = np.linalg.solve(A, b[..., None])  # (T, d, 1)
        s = (Zte @ w)[..., 0] + b0
        correct += ((s > 0) == (y[te] == 1)[None, :]).sum(1)
    return correct / n


def strat_folds(y, rng):
    fold = np.empty(len(y), int)
    for c in (0, 1):
        idx = np.where(y == c)[0]
        fold[idx] = rng.permutation(len(idx)) % N_FOLD
    return fold


def run_hitmiss(X, hit, nu, rng, perm=False):
    """X (T, n_trials, units_all), restricted to engaged hit/miss trials."""
    y_all = hit.astype(int)
    if perm:
        y_all = rng.permutation(y_all)
    accs = []
    for _ in range(N_REPS):
        u = rng.choice(X.shape[2], nu, replace=False)
        i1, i0 = np.where(y_all == 1)[0], np.where(y_all == 0)[0]
        m = min(len(i1), len(i0))
        sel = np.r_[rng.choice(i1, m, replace=False), rng.choice(i0, m, replace=False)]
        y = y_all[sel]
        accs.append(cv_acc(X[:, sel][:, :, u], y, strat_folds(y, rng)))
    return np.mean(accs, axis=0)


def run_change(Xc, Xp, nu, rng, perm=False):
    n = Xc.shape[1]
    swap = rng.random(n) < 0.5 if perm else np.zeros(n, bool)
    A = np.where(swap[None, :, None], Xp, Xc)  # labelled "change"
    B = np.where(swap[None, :, None], Xc, Xp)  # labelled "repeat"
    X = np.concatenate([A, B], axis=1)
    y = np.r_[np.ones(n, int), np.zeros(n, int)]
    accs = []
    for _ in range(N_REPS):
        u = rng.choice(X.shape[2], nu, replace=False)
        fold = np.tile(rng.permutation(n) % N_FOLD, 2)
        accs.append(cv_acc(np.ascontiguousarray(X[:, :, u]), y, fold))
    return np.mean(accs, axis=0)


if __name__ == "__main__":
    wi, nw = int(sys.argv[1]), int(sys.argv[2])
    for sid in TASK_SESSIONS[wi::nw]:
        d = load(sid)
        T = d["trials"]
        w0, b = float(d["flash_win"][0]), float(d["bin"])
        go = np.isin(T["outcome"], ["hit", "miss"]) & T["engaged"].astype(bool)
        hit = T["outcome"][go] == "hit"
        out = dict(ends=ENDS, n_hit=int(hit.sum()), n_miss=int((~hit).sum()))
        for g in GROUPS:
            if f"chg_{g}" not in d.files:
                continue
            Xc = window_feats(d[f"chg_{g}"][:, go], w0, b)
            Xp = window_feats(d[f"pre_{g}"][:, go], w0, b)
            nunits = Xc.shape[2]
            for NU in N_UNITS:
                if nunits < NU:
                    continue
                rng = np.random.default_rng(sid % 100000 + NU)
                key = f"{g}_N{NU}"
                out[f"change_{key}"] = run_change(Xc, Xp, NU, rng)
                out[f"change_{key}_null"] = np.stack([run_change(Xc, Xp, NU, rng, perm=True) for _ in range(N_PERM)])
                if min(hit.sum(), (~hit).sum()) >= MIN_CLASS:
                    out[f"hitmiss_{key}"] = run_hitmiss(Xc, hit, NU, rng)
                    out[f"hitmiss_{key}_null"] = np.stack([run_hitmiss(Xc, hit, NU, rng, perm=True) for _ in range(N_PERM)])
            print(sid, g, nunits, "done", flush=True)
        np.savez_compressed(PER / f"decode_{sid}.npz", **out)
        print(sid, "saved", out["n_hit"], out["n_miss"], flush=True)
