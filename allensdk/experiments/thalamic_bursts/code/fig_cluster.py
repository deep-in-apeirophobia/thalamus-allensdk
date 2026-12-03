"""Clustering figures: model selection, agreement and reproducibility, taxonomy, synthetic check.

    python fig_cluster.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402
from style import GRAY, LS, RESULTS, THAL, TYPE_COLORS, WORK, color, plt, save  # noqa: E402

RNG = np.random.default_rng(0)
METHOD_LABEL = {"kmeans": "k-means", "gmm": "GMM", "leiden": "kNN-graph Leiden", "hdbscan": "HDBSCAN",
                "ae": "autoencoder + GMM", "lts_classic": "LTS criterion", "n_spikes>=3": "≥3 spikes",
                "consensus": "consensus"}


def type_names():
    p = RESULTS / "type_names.json"
    return {int(k): v for k, v in json.loads(p.read_text()).items()} if p.exists() else {}


def tname(k, names=None):
    names = names if names is not None else type_names()
    return f"T{k}: {names[k]}" if k in names else f"T{k}"


def fig_model_selection():
    ms = pd.read_csv(RESULTS / "model_selection.csv")
    ch = json.loads((RESULTS / "chosen_params.json").read_text())
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.0), constrained_layout=True)
    km = ms[ms.method == "kmeans"].assign(value=lambda d: d.value.astype(float))
    ax = axs[0]
    ax.plot(km.value, km.stability, "o-", color="k", label="stability (ARI, 80% of mice)")
    ax.plot(km.value, km.silhouette, "s-", color=GRAY, label="silhouette")
    ax.axvline(ch["kmeans_k"], color="k", lw=0.8, ls=":")
    ax.set_xlabel("k")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0.0, 0.3))
    ax.set_title(f"k-means: k = {ch['kmeans_k']} (stability within 0.01 of best)")
    gm = ms[ms.method == "gmm"].assign(value=lambda d: d.value.astype(float)).sort_values("value")
    ax = axs[1]
    ax.plot(gm.value, gm.bic / 1e3, "o-", color="k")
    ax.axvline(ch["gmm_k"], color="k", lw=0.8, ls=":")
    ax.set_xlabel("components")
    ax.set_ylabel("BIC (thousands)")
    ax.set_title(f"GMM: BIC elbow at {ch['gmm_k']} components")
    le = ms[ms.method == "leiden"].assign(value=lambda d: d.value.astype(float))
    ax = axs[2]
    ax.plot(le.value, le.stability, "o-", color="k", label="stability")
    ax.set_xscale("log")
    ax.set_xlabel("resolution")
    ax.set_ylabel("stability (ARI)")
    ax.set_ylim(0, 1.02)
    for _, r in le.iterrows():
        ax.annotate(f"{int(r.n_clusters_1pct)}", (r.value, r.stability), textcoords="offset points", xytext=(0, 5),
                    fontsize=7, ha="center")
    ax.axvline(ch["leiden_resolution"], color="k", lw=0.8, ls=":")
    ax.set_title(f"Leiden: resolution {ch['leiden_resolution']:g}\n(labels: communities ≥1%)")
    ae = ms[ms.method == "ae"].assign(value=lambda d: d.value.astype(float)).sort_values("value")
    ax = axs[3]
    ax.plot(ae.value, ae.bic / 1e3, "o-", color="k")
    ax.axvline(ch["ae_k"], color="k", lw=0.8, ls=":")
    ax.set_xlabel("components in latent space")
    ax.set_ylabel("BIC (thousands)")
    ax.set_title(f"Autoencoder latent GMM: k = {ch['ae_k']}")
    save(fig, "fig06_model_selection")


def fig_agreement():
    ag = pd.read_csv(RESULTS / "cross_method_agreement.csv")
    cm = pd.read_csv(RESULTS / "cross_mouse_knn.csv")
    names = list(dict.fromkeys(ag.a))
    M = ag.pivot(index="a", columns="b", values="ari").loc[names, names]
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.9), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    im = ax.imshow(M.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    labs = [METHOD_LABEL.get(n, n) for n in names]
    ax.set_xticks(range(len(names)), labs, rotation=35, ha="right")
    ax.set_yticks(range(len(names)), labs)
    for i in range(len(names)):
        for j in range(len(names)):
            v = M.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else "k")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="adjusted Rand index")
    ax.set_title("Methods agree only partly with each other")
    ax = axs[1]
    meths = list(dict.fromkeys(cm.method))
    for i, m in enumerate(meths):
        v = cm[cm.method == m]
        ax.scatter(np.full(len(v), i) + RNG.uniform(-0.1, 0.1, len(v)), v.ari, color=GRAY, s=14)
        ax.plot([i - 0.25, i + 0.25], [v.ari.mean()] * 2, color="k", lw=2)
        ax.text(i, min(1.0, v.ari.max() + 0.04), f"{v.ari.mean():.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(meths)), [METHOD_LABEL[m] for m in meths], rotation=25, ha="right")
    ax.set_ylabel("ARI: kNN from half A vs\nhalf B's own clustering")
    ax.set_ylim(-0.1, 1.08)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_title(f"Cross-mouse reproducibility ({cm.split.nunique()} random splits of mice)")
    save(fig, "fig07_agreement")


def type_table():
    """Per-type medians from the fit sample with consensus labels."""
    s = pd.read_parquet(WORK / "fit_sample.parquet")
    s = s[~s.flagged].reset_index(drop=True)
    lab = pd.read_parquet(WORK / "cluster" / "labels_fit.parquet")
    X = F.compute(s, s.sync_base)
    s = pd.concat([s, X[["amp_dec", "sync_rel", "isi_prog"]]], axis=1)
    s["type"] = lab.consensus.to_numpy()
    return s


def type_profiles(s):
    """Per-type medians computed per session, then mean over sessions with bootstrap 95% CI."""
    meas = {"share": None, "n_spikes": "median", "isi_1": "median", "isi_prog": "median",
            "pre_silence_ms": "median", "post_silence_ms": "median", "prev_event_ms": "median",
            "rate_before_hz": "median", "amp_dec": "mean", "sync_rel": "mean", "lts_classic": "mean",
            "frac_n3": "mean"}
    s = s.assign(frac_n3=(s.n_spikes >= 3).astype(float), lts_classic=s.lts_classic.astype(float))
    per = s.groupby(["session", "type"]).agg(**{m: (m, f) for m, f in meas.items() if f}).reset_index()
    sh = s.groupby("session").type.value_counts(normalize=True).rename("share").reset_index()
    per = per.merge(sh, on=["session", "type"], how="right")
    rows = []
    for k, sub in per.groupby("type"):
        r = dict(type=int(k), n_sessions=len(sub), n_events_fit=int((s.type == k).sum()))
        for m in meas:
            x = sub[m].to_numpy(float)
            x = x[np.isfinite(x)]
            b = RNG.choice(x, (2000, len(x))).mean(1)
            r[m], r[m + "_lo"], r[m + "_hi"] = x.mean(), *np.percentile(b, [2.5, 97.5])
        rows.append(r)
    t = pd.DataFrame(rows)
    # where do classic LTS events go
    lts = s[s.lts_classic > 0].type.value_counts(normalize=True).rename("share_of_lts_events")
    t = t.merge(lts, left_on="type", right_index=True, how="left")
    t.to_csv(RESULTS / "type_profiles.csv", index=False)
    return t


def fig_types(s, names):
    K = s.type.max() + 1
    cols = [("n_spikes", "spikes per event", [2, 3, 5, 10, 20]), ("isi_1", "first ISI (ms)", [0.3, 1, 2, 4, 8]),
            ("isi_prog", "log10 last/first ISI", None), ("pre_silence_ms", "pre-silence (ms)", [1, 10, 100, 1000, 1e4]),
            ("post_silence_ms", "post-silence (ms)", [1, 10, 100, 1000, 1e4]),
            ("prev_event_ms", "interval since previous event (ms)", [10, 100, 1000, 1e4, 1e5]),
            ("rate_before_hz", "spikes in prior 1 s", None), ("amp_dec", "log10 last/first amplitude", None),
            ("sync_rel", "relative synchrony (log)", None)]
    fig, axs = plt.subplots(3, 3, figsize=(12, 8.2), constrained_layout=True)
    for ax, (c, lab, logy) in zip(axs.ravel(), cols):
        data = []
        for k in range(K):
            v = s.loc[s.type == k, c].to_numpy(float)
            v = v[np.isfinite(v)]
            if logy is not None:
                v = np.log10(np.clip(v, 1e-1, None))
            data.append(v)
        parts = ax.violinplot(data, positions=range(K), showextrema=False, widths=0.8)
        for k, b in enumerate(parts["bodies"]):
            b.set_facecolor(TYPE_COLORS[k])
            b.set_alpha(0.55)
        med = [np.median(d) for d in data]
        ax.scatter(range(K), med, color="k", s=12, zorder=3)
        if logy is not None:
            ax.set_yticks(np.log10(logy), [f"{t:g}" for t in logy])
        ax.set_xticks(range(K), [f"T{k}" for k in range(K)])
        ax.set_ylabel(lab)
    fig.suptitle("Consensus types separate on spike count, pre-silence and firing context; amplitude ratio and "
                 "synchrony (bottom middle, right; not clustered on) differ little", fontsize=10)
    save(fig, "fig08_type_features")


def fig_sequences(s, names):
    """Mean log ISI and amplitude by position for 3-6 spike events of each type, plus composition."""
    K = s.type.max() + 1
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4), constrained_layout=True)
    rows = []
    for k in range(K):
        sub = s[(s.type == k) & (s.n_spikes >= 4)]
        if len(sub) < 50:
            continue
        isi = np.log10(sub[[f"isi_{i}" for i in range(1, 4)]].to_numpy(float))
        amp = sub[[f"amp_{i}" for i in range(1, 5)]].to_numpy(float)
        mi, ma = np.nanmedian(isi, 0), np.nanmedian(amp, 0)
        axs[0].plot(range(1, 4), 10 ** mi, "o-", color=TYPE_COLORS[k], label=f"T{k} (n={len(sub)})")
        axs[1].plot(range(1, 5), ma, "o-", color=TYPE_COLORS[k])
        rows += [dict(type=k, measure="isi_ms", pos=i + 1, value=10 ** v) for i, v in enumerate(mi)]
        rows += [dict(type=k, measure="amp", pos=i + 1, value=v) for i, v in enumerate(ma)]
    axs[0].set_xlabel("ISI position (events with ≥4 spikes)")
    axs[0].set_ylabel("median ISI (ms)")
    axs[0].set_title("ISI progression within bursts")
    axs[0].legend(fontsize=7)
    axs[0].set_xticks([1, 2, 3])
    axs[1].set_xlabel("spike position (events with ≥4 spikes)")
    axs[1].set_ylabel("amplitude / unit median")
    axs[1].set_title("Amplitude by spike position")
    axs[1].set_xticks([1, 2, 3, 4])
    # composition by region (per session shares, then mean)
    comp = s.groupby(["session", "group"]).type.value_counts(normalize=True).rename("share").reset_index()
    m = comp.groupby(["group", "type"]).share.mean().unstack(fill_value=0).reindex(THAL)
    m = m.div(m.sum(1), axis=0)
    left = np.zeros(len(m))
    for k in m.columns:
        axs[2].barh(range(len(m)), m[k], left=left, color=TYPE_COLORS[k], label=f"T{k}")
        for i, (l_, v) in enumerate(zip(left, m[k])):
            if v > 0.06:
                axs[2].text(l_ + v / 2, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=7, color="white")
        left += m[k].to_numpy()
    axs[2].set_yticks(range(len(m)), m.index)
    axs[2].invert_yaxis()
    axs[2].set_xlabel("share of events (mean over sessions)")
    axs[2].set_title("Type composition by region (%)")
    axs[2].legend(ncol=K, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.08))
    axs[2].grid(False)
    pd.DataFrame(rows).to_csv(RESULTS / "type_sequences.csv", index=False)
    m.to_csv(RESULTS / "type_composition_region.csv")
    save(fig, "fig09_type_sequences")


def fig_synthetic():
    det = pd.read_csv(RESULTS / "synthetic_detection.csv")
    res = pd.read_csv(RESULTS / "synthetic_methods.csv")
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.2), constrained_layout=True)
    d = det[det.kind != "tonic_chance"]
    x = np.arange(len(d))
    axs[0].bar(x - 0.27, d.detected, 0.27, color="k", label="first spike found")
    axs[0].bar(x, d.exact_n, 0.27, color=GRAY, label="all spikes in one event")
    axs[0].bar(x + 0.27, d.lts_label, 0.27, color="#9ab", label="labelled LTS (classic)")
    axs[0].set_xticks(x, d.kind)
    axs[0].set_ylim(0, 1.05)
    axs[0].set_ylabel("fraction of planted events")
    axs[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    ch = det[det.kind == "tonic_chance"].lts_label.iloc[0]
    axs[0].set_title(f"Detector on synthetic trains\n(chance doublets labelled LTS: {100 * ch:.0f}%)")
    ax = axs[1]
    meths = ["kmeans", "gmm", "leiden", "hdbscan", "ae"]
    for i, m in enumerate(meths):
        t = res[res.method == m]
        ax.scatter(np.full(len(t), i), t.ari_truth, color=GRAY, s=12)
        c = t[t.chosen]
        ax.scatter(np.full(len(c), i), c.ari_truth, color="k", s=40, marker="D", zorder=3)
        if len(c):
            ax.text(i + 0.12, c.ari_truth.iloc[0], f"{c.ari_truth.iloc[0]:.2f}", fontsize=7, va="center")
    ax.set_xticks(range(len(meths)), [METHOD_LABEL[m] for m in meths], rotation=20, ha="right")
    ax.set_ylabel("ARI with planted types")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Recovery of planted types\n(gray: parameter grid; diamond: selection rule)")
    p = RESULTS / "synthetic_real_types.csv"
    if p.exists():
        ct = pd.read_csv(p, index_col=0)
        ax = axs[2]
        im = ax.imshow(ct.to_numpy(), cmap="Blues", vmin=0, vmax=1)
        ax.set_yticks(range(len(ct)), ct.index)
        ax.set_xticks(range(ct.shape[1]), [f"T{c}" for c in ct.columns])
        for i in range(ct.shape[0]):
            for j in range(ct.shape[1]):
                v = ct.iloc[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else "k")
        ax.grid(False)
        ax.set_xlabel("real-data type assigned by the kNN classifier")
        ax.set_title("What the real types call planted events")
    save(fig, "fig10_synthetic")


def main():
    names = type_names()
    fig_model_selection()
    fig_agreement()
    s = type_table()
    type_profiles(s)
    fig_types(s, names)
    fig_sequences(s, names)
    if (RESULTS / "synthetic_methods.csv").exists():
        fig_synthetic()


if __name__ == "__main__":
    main()
