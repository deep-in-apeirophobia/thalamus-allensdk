"""Burst categorisation: fit sample, five clustering methods, kNN uses, stability, consensus.

    python cluster.py sample       stratified fit sample (session x region) -> work/fit_sample.parquet
    python cluster.py fit          k-means, GMM, Leiden on a kNN graph, HDBSCAN, autoencoder
    python cluster.py stability    bootstrap over mice, cross-mouse kNN transfer, cross-method ARI/NMI
    python cluster.py consensus    co-association taxonomy, kNN propagation model
    python cluster.py all          the four in order

Fit on sessions without the thalamus histology flag. Clustering uses intrinsic spike-train
features only (features.py); behaviour is used later (behaviour.py).
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402
from timing import log_timing  # noqa: E402

ROOT = HERE.parent
WORK, RESULTS = ROOT / "work", ROOT / "results"
N_PROC = int(os.environ.get("N_PROC", "3"))
PER_CELL = int(os.environ.get("PER_CELL", "600"))
SEED = 0
SEL = pd.read_csv(RESULTS / "sessions_selected.csv").set_index("ecephys_session_id")
FLAGGED = set(int(s) for s in SEL.index[SEL.thalamus_histology_flag.astype(bool)])
BEH_COLS = ["running", "run_speed", "pupil_z", "trigger", "block_id", "rewards_last_2min"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ sample
def _sample_session(sid: int):
    cols = F.KEY_COLS + F.RAW_COLS + F.ISI_COLS + F.AMP_COLS + BEH_COLS
    ev = pd.read_parquet(WORK / "events" / f"{sid}.parquet", columns=list(dict.fromkeys(cols)))
    ev = ev[F.valid_mask(ev)]
    base = float(ev.sync_thal.mean())
    rng = np.random.default_rng(sid)
    parts, counts = [], []
    for g, sub in ev.groupby("group", observed=True):
        counts.append(dict(session=sid, group=g, n_valid=len(sub), n_units=sub.unit_id.nunique(),
                           n_doublet=int((sub.n_spikes == 2).sum()), n_lts=int(sub.lts_classic.sum())))
        k = min(PER_CELL, len(sub))
        parts.append(sub.iloc[np.sort(rng.choice(len(sub), k, replace=False))])
    s = pd.concat(parts)
    s["sync_base"] = base
    s["group"] = s.group.astype(str)
    return s, pd.DataFrame(counts), dict(session=sid, sync_base=base, n_valid=len(ev))


def stage_sample():
    sids = sorted(int(p.stem) for p in (WORK / "events").glob("*.parquet"))
    with Pool(N_PROC) as pool:
        res = pool.map(_sample_session, sids)
    s = pd.concat([r[0] for r in res], ignore_index=True)
    s["flagged"] = s.session.isin(FLAGGED)
    s.to_parquet(WORK / "fit_sample.parquet")
    pd.concat([r[1] for r in res]).to_csv(RESULTS / "valid_events_per_session_region.csv", index=False)
    base = pd.DataFrame([r[2] for r in res])
    base.to_csv(RESULTS / "sync_base.csv", index=False)
    log("sample", len(s), "events", s.session.nunique(), "sessions", (~s.flagged).sum(), "unflagged")


# ------------------------------------------------------------------ helpers
CLU = F.CLUSTER_FEATURES
CDIR = WORK / "cluster"
METHODS = ["kmeans", "gmm", "leiden", "hdbscan", "ae"]


def load_fit():
    """Fit sample (unflagged sessions), raw features X and scaled clustering matrix Z."""
    s = pd.read_parquet(WORK / "fit_sample.parquet")
    s = s[~s.flagged].reset_index(drop=True)
    if os.environ.get("FIT_N"):  # smoke tests only
        s = s.sample(int(os.environ["FIT_N"]), random_state=SEED).reset_index(drop=True)
    X = F.compute(s, s.sync_base)
    X["log_n"] = F.dequantise_n(s.n_spikes.to_numpy(), SEED)
    mu, sd = X.mean(), X.std()
    return s, X, scale(X, mu, sd), mu, sd


def scale(X, mu, sd):
    return ((X[CLU] - mu[CLU]) / sd[CLU]).to_numpy(np.float32)


def mouse_subsets(s, n, frac=0.8, seed=SEED):
    """Row indices of n random subsets holding `frac` of the mice (without replacement)."""
    rng = np.random.default_rng(seed)
    groups = s.groupby("mouse").indices
    mice = np.array(sorted(groups))
    return [np.sort(np.concatenate([groups[m] for m in rng.choice(mice, int(round(frac * len(mice))),
                                                                   replace=False)])) for _ in range(n)]


def mouse_halves(s, n, seed=SEED + 7):
    rng = np.random.default_rng(seed)
    groups = s.groupby("mouse").indices
    mice = np.array(sorted(groups))
    out = []
    for _ in range(n):
        p = rng.permutation(mice)
        a, b = p[: len(p) // 2], p[len(p) // 2:]
        out.append((np.sort(np.concatenate([groups[m] for m in a])), np.sort(np.concatenate([groups[m] for m in b]))))
    return out


def knn_transfer(Ztr, ytr, Zte, k=15):
    from sklearn.neighbors import KNeighborsClassifier
    clf = KNeighborsClassifier(n_neighbors=k, n_jobs=N_PROC).fit(Ztr, ytr)
    return clf.predict(Zte)


def relabel_by_size(y):
    """Labels 0..K-1 ordered by decreasing size; negative labels (noise) kept."""
    y = np.asarray(y)
    u, c = np.unique(y[y >= 0], return_counts=True)
    order = u[np.argsort(-c)]
    m = {old: new for new, old in enumerate(order)}
    return np.array([m.get(v, -1) for v in y])


# ------------------------------------------------------------------ methods
def run_kmeans(Z, k, seed=SEED, n_init=4):
    from sklearn.cluster import KMeans
    km = KMeans(k, n_init=n_init, random_state=seed).fit(Z)
    return km.labels_, km


def run_gmm(Z, k, seed=SEED, n_init=2):
    from sklearn.mixture import GaussianMixture
    g = GaussianMixture(k, covariance_type="full", n_init=n_init, random_state=seed, reg_covar=1e-4,
                        max_iter=300).fit(Z)
    return g.predict(Z), g


def knn_graph(Z, k=15):
    import igraph as ig
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=N_PROC).fit(Z)
    _, idx = nn.kneighbors(Z)
    src = np.repeat(np.arange(len(Z)), k)
    dst = idx[:, 1:].ravel()
    g = ig.Graph(n=len(Z), edges=np.c_[src, dst].tolist(), directed=False)
    g.simplify(multiple=True, loops=True)
    return g


def run_leiden(g, resolution, seed=SEED):
    import leidenalg as la
    p = la.find_partition(g, la.RBConfigurationVertexPartition, resolution_parameter=resolution,
                          seed=seed, n_iterations=4)
    return np.array(p.membership), p.modularity


def run_hdbscan(Z, min_cluster_size, min_samples, n_fit=30000, seed=SEED):
    """HDBSCAN on a random subsample; the rest get the label of their 15 nearest subsample events."""
    from sklearn.cluster import HDBSCAN
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(Z), min(n_fit, len(Z)), replace=False)
    h = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, n_jobs=N_PROC, copy=True).fit(Z[pick])
    y = np.full(len(Z), -1)
    y[pick] = h.labels_
    rest = np.setdiff1d(np.arange(len(Z)), pick)
    if len(rest):
        y[rest] = knn_transfer(Z[pick], h.labels_, Z[rest])
    return y, pick, h.labels_


class AE:
    """Masked autoencoder on the ISI/amplitude sequence plus silences and length."""

    def __init__(self, d_in, latent=3, seed=SEED):
        import torch
        from torch import nn
        torch.manual_seed(seed)
        self.enc = nn.Sequential(nn.Linear(2 * d_in, 64), nn.ELU(), nn.Linear(64, 32), nn.ELU(),
                                 nn.Linear(32, latent))
        self.dec = nn.Sequential(nn.Linear(latent, 32), nn.ELU(), nn.Linear(32, 64), nn.ELU(),
                                 nn.Linear(64, d_in))
        self.latent = latent

    def fit(self, x, m, epochs=25, batch=1024, lr=2e-3, seed=SEED):
        import torch
        torch.manual_seed(seed)
        xt, mt = torch.tensor(x), torch.tensor(m)
        params = list(self.enc.parameters()) + list(self.dec.parameters())
        opt = torch.optim.Adam(params, lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        self.loss_curve = []
        for ep in range(epochs):
            perm = torch.randperm(len(xt))
            tot = 0.0
            for i in range(0, len(xt), batch):
                b = perm[i:i + batch]
                xb, mb = xt[b], mt[b]
                rec = self.dec(self.enc(torch.cat([xb, mb], 1)))
                loss = (((rec - xb) ** 2) * mb).sum() / mb.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            sched.step()
            self.loss_curve.append(tot / len(xt))
        return self

    def encode(self, x, m):
        import torch
        with torch.no_grad():
            return self.enc(torch.cat([torch.tensor(x), torch.tensor(m)], 1)).numpy()

    def recon_error(self, x, m):
        import torch
        with torch.no_grad():
            xt, mt = torch.tensor(x), torch.tensor(m)
            rec = self.dec(self.enc(torch.cat([xt, mt], 1)))
            return float(((((rec - xt) ** 2) * mt).sum() / mt.sum()).item())


def bic_elbow(ks, bic, frac=0.02):
    """Smallest k after which each further step improves BIC by < frac of the total improvement."""
    ks, bic = np.asarray(ks), np.asarray(bic)
    total = bic[0] - bic.min()
    gain = -np.diff(bic)  # improvement from ks[i] to ks[i+1]
    for i in range(len(gain)):
        if np.all(gain[i:] < frac * total):
            return int(ks[i])
    return int(ks[-1])


# ------------------------------------------------------------------ stage: fit
NSUB = int(os.environ.get("NSUB", "8"))  # mouse subsets for stability during model selection
HDB_FIT = int(os.environ.get("HDB_FIT", "30000"))


def _ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(a, b))


def ae_input(s):
    return F.sequence_input(s)


def fit_ae_cluster(x, m, k=None, seed=SEED, ks=range(1, 13)):
    """Train the autoencoder, then a GMM in its latent space (k by BIC elbow unless given)."""
    from sklearn.mixture import GaussianMixture
    ae = AE(x.shape[1], latent=3, seed=seed).fit(x, m, seed=seed)
    L = ae.encode(x, m)
    Ls = (L - L.mean(0)) / L.std(0)
    bic = None
    if k is None:
        bic = [GaussianMixture(kk, covariance_type="full", random_state=seed, reg_covar=1e-3).fit(Ls).bic(Ls)
               for kk in ks]
        k = bic_elbow(list(ks), bic)
    g = GaussianMixture(k, covariance_type="full", random_state=seed, reg_covar=1e-3, n_init=2).fit(Ls)
    return dict(ae=ae, gmm=g, mu=L.mean(0), sd=L.std(0), k=k, bic=bic, labels=g.predict(Ls), latent=L)


def ae_predict(fitted, x, m):
    L = fitted["ae"].encode(x, m)
    return fitted["gmm"].predict((L - fitted["mu"]) / fitted["sd"])


def stage_fit():
    from sklearn.metrics import silhouette_score
    CDIR.mkdir(parents=True, exist_ok=True)
    s, X, Z, mu, sd = load_fit()
    log("fit sample", Z.shape)
    rng = np.random.default_rng(SEED)
    subsets = mouse_subsets(s, NSUB)
    sil_idx = [rng.choice(len(Z), min(20000, len(Z)), replace=False) for _ in range(3)]
    sel, labels, boots = [], {}, {}

    # k-means: inertia, silhouette, stability over mouse subsets
    with log_timing("cluster_kmeans"):
        km_boot = {}
        for k in range(2, 11):
            y, km = run_kmeans(Z, k)
            sil = float(np.mean([silhouette_score(Z[i], y[i]) for i in sil_idx]))
            bl = [run_kmeans(Z[sub], k, seed=b + 1, n_init=2)[1].predict(Z) for b, sub in enumerate(subsets)]
            st = [_ari(y, b_) for b_ in bl]
            km_boot[k] = (y, bl)
            sel.append(dict(method="kmeans", param="k", value=k, inertia=km.inertia_, silhouette=sil,
                            stability=np.mean(st), stability_min=np.min(st), n_clusters=k))
            log("kmeans", k, round(sil, 3), round(np.mean(st), 3))
        t = pd.DataFrame([r for r in sel if r["method"] == "kmeans"])
        best = t.stability.max()
        k_km = int(t[t.stability >= best - 0.01].value.min())
        labels["kmeans"], boots["kmeans"] = km_boot[k_km][0], km_boot[k_km][1]
        _, km_final = run_kmeans(Z, k_km)
        log("kmeans chosen", k_km)

    # GMM: BIC elbow; stability at the chosen k and its neighbours
    with log_timing("cluster_gmm"):
        bic = {}
        for k in range(1, 13):
            _, g = run_gmm(Z, k, n_init=1)
            bic[k] = g.bic(Z)
            log("gmm", k, round(bic[k]))
        k_gmm = bic_elbow(list(bic), list(bic.values()))
        for k in sorted({max(2, k_gmm - 1), k_gmm, k_gmm + 1}):
            y, g = run_gmm(Z, k)
            bl = [run_gmm(Z[sub], k, seed=b + 1, n_init=1)[1].predict(Z) for b, sub in enumerate(subsets)]
            st = [_ari(y, b_) for b_ in bl]
            if k == k_gmm:
                labels["gmm"], boots["gmm"], gmm_final = y, bl, g
            sel.append(dict(method="gmm", param="k", value=k, bic=bic[k], stability=np.mean(st),
                            stability_min=np.min(st), n_clusters=k))
        for k in bic:
            if k not in {r["value"] for r in sel if r["method"] == "gmm"}:
                sel.append(dict(method="gmm", param="k", value=k, bic=bic[k], n_clusters=k))
        log("gmm chosen", k_gmm)

    # Leiden on a kNN graph: resolution by stability over mouse subsets
    with log_timing("cluster_leiden"):
        g_full = knn_graph(Z, 15)
        res_list = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
        full = {r: run_leiden(g_full, r) for r in res_list}
        sub_graphs = [(sub, knn_graph(Z[sub], 15)) for sub in subsets[:5]]
        lei_boot = {}
        for r in res_list:
            y, mod = full[r]
            bl = []
            for b, (sub, gs) in enumerate(sub_graphs):
                yb, _ = run_leiden(gs, r, seed=b + 1)
                bl.append(knn_transfer(Z[sub], yb, Z))
            st = [_ari(y, b_) for b_ in bl]
            sizes = np.bincount(y) / len(y)
            lei_boot[r] = bl
            sel.append(dict(method="leiden", param="resolution", value=r, modularity=mod,
                            stability=np.mean(st), stability_min=np.min(st), n_clusters=int(len(sizes)),
                            n_clusters_1pct=int((sizes >= 0.01).sum())))
            log("leiden", r, len(sizes), round(np.mean(st), 3))
        t = pd.DataFrame([x for x in sel if x["method"] == "leiden"])
        t = t[t.n_clusters_1pct >= 2]  # a single community carries no partition
        best = t.stability.max()
        r_lei = float(t[t.stability >= best - 0.01].value.min())
        labels["leiden"], boots["leiden"] = full[r_lei][0], lei_boot[r_lei]
        del g_full, sub_graphs
        log("leiden chosen", r_lei)

    # HDBSCAN on a 30k subsample; the rest by kNN. Grid over min_cluster_size x min_samples; keep the
    # setting with the lowest noise fraction among those with >= 2 clusters
    with log_timing("cluster_hdbscan"):
        hdb = {}
        for mcs in (100, 300, 1000):
            for ms in (5, 15):
                y, pick, _ = run_hdbscan(Z, mcs, ms, n_fit=HDB_FIT)
                hdb[(mcs, ms)] = y
                sizes = np.bincount(y[y >= 0]) / len(y) if (y >= 0).any() else np.array([])
                sel.append(dict(method="hdbscan", param="min_cluster_size|min_samples", value=f"{mcs}|{ms}",
                                n_clusters=int(y.max() + 1), n_clusters_1pct=int((sizes >= 0.01).sum()),
                                noise_frac=float((y < 0).mean())))
                log("hdbscan", mcs, ms, y.max() + 1, round((y < 0).mean(), 3))
        cand = [(float((y < 0).mean()), key) for key, y in hdb.items() if y.max() + 1 >= 2]
        h_key = min(cand)[1] if cand else (100, 5)
        bl = []
        for b, sub in enumerate(subsets[:5]):
            yb, _, _ = run_hdbscan(Z[sub], h_key[0], h_key[1], n_fit=HDB_FIT, seed=b + 1)
            bl.append(knn_transfer(Z[sub], yb, Z))
        st = [_ari(hdb[h_key], b_) for b_ in bl]
        for r in sel:
            if r["method"] == "hdbscan" and r["value"] == f"{h_key[0]}|{h_key[1]}":
                r.update(stability=np.mean(st), stability_min=np.min(st))
        labels["hdbscan"], boots["hdbscan"] = hdb[h_key], bl
        log("hdbscan chosen", h_key)

    # Autoencoder on the masked ISI/amplitude sequence + silences; GMM in the latent space
    with log_timing("cluster_autoencoder"):
        x, m = ae_input(s)
        ae_fit = fit_ae_cluster(x, m)
        k_ae = ae_fit["k"]
        bl = []
        for b, sub in enumerate(subsets[:5]):
            fb = fit_ae_cluster(x[sub], m[sub], k=k_ae, seed=b + 1)
            bl.append(ae_predict(fb, x, m))
        st = [_ari(ae_fit["labels"], b_) for b_ in bl]
        for kk, bb in zip(range(1, 13), ae_fit["bic"]):
            sel.append(dict(method="ae", param="k", value=kk, bic=bb, n_clusters=kk,
                            **(dict(stability=np.mean(st), stability_min=np.min(st)) if kk == k_ae else {})))
        labels["ae"], boots["ae"] = ae_fit["labels"], bl
        np.save(CDIR / "ae_latent.npy", ae_fit["latent"])
        pd.DataFrame({"epoch": np.arange(1, len(ae_fit["ae"].loss_curve) + 1),
                      "loss": ae_fit["ae"].loss_curve}).to_csv(RESULTS / "ae_loss.csv", index=False)
        log("ae chosen", k_ae, "loss", ae_fit["ae"].loss_curve[-1])

    pd.DataFrame(sel).to_csv(RESULTS / "model_selection.csv", index=False)
    lab = pd.DataFrame({k: relabel_by_size(v) for k, v in labels.items()})
    lab.to_parquet(CDIR / "labels_fit.parquet")
    with open(CDIR / "boots.pkl", "wb") as f:
        pickle.dump(dict(boots=boots, subsets=subsets), f)
    with open(CDIR / "models.pkl", "wb") as f:
        pickle.dump(dict(kmeans=km_final, gmm=gmm_final, ae=ae_fit["ae"], ae_gmm=ae_fit["gmm"],
                         ae_mu=ae_fit["mu"], ae_sd=ae_fit["sd"], mu=mu, sd=sd,
                         chosen=dict(kmeans=k_km, gmm=k_gmm, leiden=r_lei, hdbscan=h_key, ae=k_ae)), f)
    (RESULTS / "chosen_params.json").write_text(json.dumps(
        dict(kmeans_k=k_km, gmm_k=k_gmm, leiden_resolution=r_lei, hdbscan_min_cluster_size=h_key[0],
             hdbscan_min_samples=h_key[1], ae_k=k_ae, features=CLU, n_fit=len(Z),
             n_sessions=int(s.session.nunique())), indent=1))
    log("fit done", {k: int(v.max() + 1) for k, v in labels.items()})

# ------------------------------------------------------------------ stage: stability
N_HALVES = int(os.environ.get("N_HALVES", "5"))


def _fit_method(method, Z, x=None, m=None, chosen=None, seed=SEED):
    """Labels of one method with its chosen parameters on (Z | x, m)."""
    if method == "kmeans":
        return run_kmeans(Z, chosen["kmeans"], seed=seed, n_init=2)[0]
    if method == "gmm":
        return run_gmm(Z, chosen["gmm"], seed=seed, n_init=1)[0]
    if method == "leiden":
        return run_leiden(knn_graph(Z, 15), chosen["leiden"], seed=seed)[0]
    if method == "hdbscan":
        return run_hdbscan(Z, chosen["hdbscan"][0], chosen["hdbscan"][1], n_fit=HDB_FIT, seed=seed)[0]
    if method == "ae":
        return fit_ae_cluster(x, m, k=chosen["ae"], seed=seed)["labels"]
    raise ValueError(method)


def jaccard_stability(ref, boots):
    """Hennig (2007): for each reference cluster, mean over replicates of its best Jaccard match."""
    out = {}
    for c in np.unique(ref[ref >= 0]):
        a = ref == c
        js = []
        for b in boots:
            best = 0.0
            for d in np.unique(b[b >= 0]):
                bb = b == d
                inter = np.sum(a & bb)
                if inter:
                    best = max(best, inter / np.sum(a | bb))
            js.append(best)
        out[int(c)] = (float(np.mean(js)), float(np.min(js)))
    return out


def stage_stability():
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    s, X, Z, mu, sd = load_fit()
    lab = pd.read_parquet(CDIR / "labels_fit.parquet")
    with open(CDIR / "models.pkl", "rb") as f:
        chosen = pickle.load(f)["chosen"]
    with open(CDIR / "boots.pkl", "rb") as f:
        boots = pickle.load(f)["boots"]
    x, m = ae_input(s)

    # 1. per-cluster Jaccard stability over mouse subsets (80% of mice)
    rows = []
    for meth in METHODS:
        ref = lab[meth].to_numpy()
        js = jaccard_stability(ref, [np.asarray(b) for b in boots[meth]])
        for c, (jm, jmin) in js.items():
            rows.append(dict(method=meth, cluster=c, size_frac=float(np.mean(ref == c)), jaccard_mean=jm,
                             jaccard_min=jmin, n_replicates=len(boots[meth])))
    pd.DataFrame(rows).to_csv(RESULTS / "cluster_jaccard_stability.csv", index=False)
    log("jaccard done")

    # 2. cross-mouse reproducibility: fit halves A and B separately, kNN A -> B, ARI with B's own
    rows = []
    for h, (a, b) in enumerate(mouse_halves(s, N_HALVES)):
        for meth in METHODS:
            with log_timing("cluster_crossmouse", method=meth, split=h):
                ya = _fit_method(meth, Z[a], x[a], m[a], chosen, seed=100 + h)
                yb = _fit_method(meth, Z[b], x[b], m[b], chosen, seed=200 + h)
                if meth == "ae":  # kNN in the autoencoder's input space
                    pred = knn_transfer(np.c_[x[a], m[a]], ya, np.c_[x[b], m[b]])
                else:
                    pred = knn_transfer(Z[a], ya, Z[b])
            rows.append(dict(split=h, method=meth, ari=adjusted_rand_score(yb, pred),
                             nmi=normalized_mutual_info_score(yb, pred), n_a=len(a), n_b=len(b),
                             k_a=int(len(np.unique(ya[ya >= 0]))), k_b=int(len(np.unique(yb[yb >= 0])))))
            log("halves", h, meth, round(rows[-1]["ari"], 3))
    pd.DataFrame(rows).to_csv(RESULTS / "cross_mouse_knn.csv", index=False)

    # 3. cross-method agreement, with two reference partitions
    parts = {m_: lab[m_].to_numpy() for m_ in METHODS}
    parts["lts_classic"] = s.lts_classic.to_numpy().astype(int)
    parts["n_spikes>=3"] = (s.n_spikes.to_numpy() >= 3).astype(int)
    names = list(parts)
    rows = []
    for i in names:
        for j in names:
            rows.append(dict(a=i, b=j, ari=adjusted_rand_score(parts[i], parts[j]),
                             nmi=normalized_mutual_info_score(parts[i], parts[j])))
    pd.DataFrame(rows).to_csv(RESULTS / "cross_method_agreement.csv", index=False)

    # 4. cluster profiles per method (medians of raw features and descriptors, LTS fraction)
    prof = []
    raw = s.assign(**{c: X[c] for c in F.FEATURES})
    for meth in METHODS:
        y = lab[meth].to_numpy()
        for c in np.unique(y):
            sub = raw[y == c]
            prof.append(dict(method=meth, cluster=int(c), frac=len(sub) / len(raw), n=len(sub),
                             lts_classic=sub.lts_classic.mean(), frac_n3=(sub.n_spikes >= 3).mean(),
                             n_spikes_med=sub.n_spikes.median(), n_spikes_mean=sub.n_spikes.mean(),
                             isi1_ms=sub.isi_1.median(), pre_ms=sub.pre_silence_ms.median(),
                             post_ms=sub.post_silence_ms.median(), ibi_ms=sub.prev_event_ms.median(),
                             rate_before=sub.rate_before_hz.median(), isi_prog=sub.isi_prog.median(),
                             amp_dec=sub.amp_dec.mean(), sync_rel=sub.sync_rel.mean(),
                             n_mice=sub.mouse.nunique()))
    pd.DataFrame(prof).to_csv(RESULTS / "cluster_profiles_by_method.csv", index=False)
    log("stability done")


# ------------------------------------------------------------------ stage: consensus
N_EAC = int(os.environ.get("N_EAC", "12000"))


def stage_consensus():
    """Evidence accumulation: co-association over every method's full and subset partitions,
    each method weighted equally; average linkage; cut at the largest gap in merge heights."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from sklearn.model_selection import cross_val_score
    from sklearn.neighbors import KNeighborsClassifier
    s, X, Z, mu, sd = load_fit()
    lab = pd.read_parquet(CDIR / "labels_fit.parquet")
    with open(CDIR / "boots.pkl", "rb") as f:
        boots = pickle.load(f)["boots"]
    rng = np.random.default_rng(SEED + 3)
    idx = np.sort(rng.choice(len(Z), min(N_EAC, len(Z)), replace=False))
    C = np.zeros((len(idx), len(idx)), np.float32)
    voters = []
    for meth in METHODS:  # methods with < 2 clusters of >= 1% carry no partition and do not vote
        y_ = lab[meth].to_numpy()
        if (np.bincount(y_[y_ >= 0]) / len(y_) >= 0.01).sum() >= 2:
            voters.append(meth)
    for meth in voters:
        parts = [lab[meth].to_numpy()] + [np.asarray(b) for b in boots[meth]]
        Cm = np.zeros_like(C)
        for p in parts:
            y = p[idx]
            same = (y[:, None] == y[None, :]) & (y[:, None] >= 0)
            Cm += same
        C += Cm / len(parts)
    C /= len(voters)
    np.fill_diagonal(C, 1.0)
    D = squareform(1.0 - C, checks=False).astype(np.float64)
    L = linkage(D, method="average")
    del D
    heights = L[:, 2]
    rows = []
    for k in range(2, 13):
        y = fcluster(L, k, criterion="maxclust")
        sizes = np.bincount(y)[1:] / len(y)
        lo, hi = heights[-k], heights[-k + 1] if k > 1 else 1.0  # lifetime of the k-cluster cut
        rows.append(dict(k=k, lifetime=float(hi - lo), n_ge_1pct=int((sizes >= 0.01).sum()),
                         min_size=float(sizes.min())))
    cut = pd.DataFrame(rows)
    # Final types: majority vote (Fred & Jain 2002), i.e. cut the average-linkage tree at co-association
    # 0.5, so that two events of a type are, on average, put together by at least half of the partitions.
    # The longest-lived cuts are kept as the upper levels of the hierarchy.
    cut["k_eff"] = cut.n_ge_1pct
    best = cut.sort_values(["lifetime", "k"], ascending=[False, True]).iloc[0]
    y = fcluster(L, 0.5, criterion="distance")
    sizes = np.bincount(y, minlength=y.max() + 1) / len(y)
    big = [c for c in range(1, y.max() + 1) if sizes[c] >= 0.01]
    for c in range(1, y.max() + 1):  # fold tiny clusters into the big one they co-associate with most
        if c not in big and (y == c).any():
            mem = y == c
            y[mem] = big[int(np.argmax([C[np.ix_(mem, y == b)].mean() for b in big]))]
    y = relabel_by_size(y)
    cut.to_csv(RESULTS / "consensus_cut.csv", index=False)
    lev = pd.DataFrame({"type": y, "level2": fcluster(L, 2, criterion="maxclust"),
                        "level3": fcluster(L, 3, criterion="maxclust")})
    lev.value_counts().rename("n").reset_index().sort_values("type").to_csv(
        RESULTS / "consensus_hierarchy.csv", index=False)
    # mean co-association within and between consensus types
    K = y.max() + 1
    M = np.array([[C[np.ix_(y == a, y == b)].mean() for b in range(K)] for a in range(K)])
    # per-method co-association within and between the final types
    rows = []
    for meth in voters:
        parts = [lab[meth].to_numpy()] + [np.asarray(b) for b in boots[meth]]
        for a in range(K):
            ia = idx[y == a]
            w = np.mean([np.mean(p[ia][:, None] == p[ia][None, :]) for p in parts[:3]])
            rows.append(dict(method=meth, type=a, within=w))
    pd.DataFrame(rows).to_csv(RESULTS / "consensus_within_by_method.csv", index=False)
    pd.DataFrame(M).to_csv(RESULTS / "consensus_coassociation.csv", index=False)
    # kNN propagation model on the scaled clustering features; 5-fold CV accuracy
    clf = KNeighborsClassifier(n_neighbors=15, algorithm="kd_tree", n_jobs=N_PROC)
    cv = cross_val_score(clf, Z[idx], y, cv=5)
    clf.fit(Z[idx], y)
    full = clf.predict(Z)
    lab["consensus"] = full
    lab.to_parquet(CDIR / "labels_fit.parquet")
    with open(CDIR / "consensus.pkl", "wb") as f:
        pickle.dump(dict(knn=clf, idx=idx, labels_eac=y, mu=mu, sd=sd, features=CLU), f)
    from sklearn.metrics import adjusted_rand_score
    agree = {m_: float(adjusted_rand_score(full, lab[m_])) for m_ in METHODS}
    (RESULTS / "consensus_summary.json").write_text(json.dumps(dict(
        k=int(K), rule="majority vote: average-linkage cut at co-association 0.5, clusters < 1% merged",
        longest_lived_k=int(best.k), voters=voters, lifetime=float(best.lifetime), knn_cv_accuracy=float(np.mean(cv)),
        knn_cv_sd=float(np.std(cv)), n_eac=len(idx), sizes=np.bincount(full).tolist(),
        ari_with_methods=agree), indent=1))
    log("consensus", K, "types; cv", np.round(cv, 3), agree)


# ------------------------------------------------------------------ stage: featureset
def stage_featureset():
    """k-means reproducibility with the 7 timing features vs all 9 (adding amplitude and synchrony),
    plus the agreement between the two partitions at the chosen k."""
    from sklearn.cluster import KMeans
    s, X, Z, mu, sd = load_fit()
    subsets = mouse_subsets(s, 5, seed=SEED + 11)
    rows = []
    sets = {"timing7": CLU, "all9": F.FEATURES}
    ref = {}
    for name, cols in sets.items():
        Zs = ((X[cols] - X[cols].mean()) / X[cols].std()).to_numpy(np.float32)
        for k in range(2, 11):
            y0 = KMeans(k, n_init=3, random_state=0).fit(Zs).labels_
            a = [_ari(y0, KMeans(k, n_init=2, random_state=b + 1).fit(Zs[sub]).predict(Zs))
                 for b, sub in enumerate(subsets)]
            ref[(name, k)] = y0
            rows.append(dict(feature_set=name, k=k, stability=np.mean(a), stability_min=np.min(a)))
            log("featureset", name, k, round(np.mean(a), 3))
    t = pd.DataFrame(rows)
    k_ch = json.loads((RESULTS / "chosen_params.json").read_text())["kmeans_k"]
    t["ari_timing7_vs_all9_same_k"] = [_ari(ref[("timing7", k)], ref[("all9", k)]) for k in t.k]
    t["chosen_k"] = k_ch
    t.to_csv(RESULTS / "feature_set_stability.csv", index=False)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    stages = ["sample", "fit", "stability", "consensus"] if stage == "all" else [stage]
    for st in stages:
        with log_timing(f"cluster_{st}"):
            globals()[f"stage_{st}"]()


if __name__ == "__main__":
    main()
