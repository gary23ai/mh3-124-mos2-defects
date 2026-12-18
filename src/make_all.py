"""Run the full 1.24 workflow + figures + drift validation (run on Colab, not locally).

    python src/make_all.py --data /content/data/1.24 --out results [--series 34 12] [--bias-step 1]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import cpu_limits  # noqa: E402,F401
import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from scipy.ndimage import gaussian_filter, shift as ndshift  # noqa: E402

from pipeline import run  # noqa: E402
from register import estimate_drift, line_level, same_bias_links  # noqa: E402

DS_COL = {1: "tab:red", 2: "tab:blue", 3: "tab:red", 4: "tab:blue"}
DS_LAB = {1: "DS1 sweep +2→−2 V", 2: "DS2 sweep −2→+2 V", 3: "DS3 sweep +2→−2 V", 4: "DS4 sweep −2→+2 V"}


def fig_drift(R, out, tag):
    dr, scans = R["drift"], R["scans"]
    tt = np.array([s["_t"] for s in scans]) / 60
    pos, sig, chain, sup = dr["pos"], dr["sig"], dr["chain"], dr["support"]
    px = R["meta"]["px_nm"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    for k, lab in enumerate(["y (slow axis)", "x (fast axis)"]):
        a = ax[k]
        a.fill_between(tt, (pos[:, k] - 2 * sig) * px, (pos[:, k] + 2 * sig) * px, color="0.8", label="±2σ")
        a.plot(tt, chain[:, k] * px, ":", color="tab:red", lw=1, label="naive consecutive chaining")
        a.plot(tt, pos[:, k] * px, "-", color="k", lw=1.2, label="pose graph (ours)")
        sc = a.scatter(tt, pos[:, k] * px, c=np.minimum(sup, 12), cmap="viridis", s=12, zorder=3)
        a.set_xlabel("acquisition time (min)")
        a.set_ylabel(f"drift {lab} (nm)")
        a.legend(fontsize=7, loc="best")
    plt.colorbar(sc, ax=ax[1], label="# confident pair matches")
    n = len(scans)
    M = np.full((n, n), np.nan)
    for p in dr["pairs"]:
        M[p["i"], p["j"]] = M[p["j"], p["i"]] = p["conf"]
    im = ax[2].imshow(M, cmap="magma", vmin=0.5, vmax=6, origin="lower")
    ax[2].set_title("pair match confidence (NCC peak / null peak)")
    ax[2].set_xlabel("frame j")
    ax[2].set_ylabel("frame i")
    plt.colorbar(im, ax=ax[2])
    V = np.array([s["bias"] for s in scans])
    a2 = ax[0].twinx()
    a2.plot(tt, V, color="tab:orange", alpha=.35, lw=1)
    a2.set_ylabel("bias (V)", color="tab:orange")
    fig.suptitle(f"Series {tag}: drift trajectory (λ={dr['lam']} chosen by CV)")
    plt.tight_layout()
    plt.savefig(os.path.join(out, f"fig_drift_{tag}.png"), dpi=130)
    plt.close()


def fig_maps(R, out, tag):
    E, cands, aligned, scans = R["E"], R["cands"], R["aligned"], R["scans"]
    sig = sorted(E)
    fig, ax = plt.subplots(1, len(sig), figsize=(5 * len(sig), 4.6))
    for a, s in zip(np.atleast_1d(ax), sig):
        e = np.where(R["valid"], E[s], np.nan)
        im = a.imshow(e, origin="lower", cmap="viridis")
        plt.colorbar(im, ax=a, label="evidence (top-20% mean |z|)")
        for i, c in enumerate(cands):
            if c["sigma"] == s:
                a.add_patch(Circle((c["x"], c["y"]), 1.2 * s, fill=False, ec="r", lw=1.5))
                a.text(c["x"], c["y"] + 1.5 * s, f"D{i}", color="r", ha="center")
        a.set_title(f"scale σ={s:g}px ({s * R['meta']['px_nm']:.2f} nm)")
    plt.tight_layout()
    plt.savefig(os.path.join(out, f"fig_evidence_{tag}.png"), dpi=110)
    plt.close()
    # aligned montage at selected biases (first repeat of each dataset)
    V = np.array([s["bias"] for s in scans])
    ds = np.array([s["dataset"] for s in scans])
    sel_b = [2.0, 1.5, 1.0, 0.5, 0.0, -0.4, -0.6, -1.0, -1.5, -1.9]
    dsets = sorted(set(ds))
    fig, ax = plt.subplots(len(dsets), len(sel_b), figsize=(2.3 * len(sel_b), 2.5 * len(dsets)), squeeze=False)
    for r, d in enumerate(dsets):
        for c, b in enumerate(sel_b):
            a = ax[r, c]
            a.axis("off")
            k = np.where((ds == d) & (np.abs(V - b) < 1e-6))[0]
            if not len(k):
                continue
            img = aligned[k[0]]
            img = img - np.nanmedian(img, axis=1, keepdims=True)
            g = np.where(np.isfinite(img), img, np.nanmedian(img))
            g = gaussian_filter(g, 2)
            g[~np.isfinite(img)] = np.nan
            lo, hi = np.nanpercentile(g, [1, 99])
            a.imshow(g * 1e9, origin="lower", cmap="inferno", vmin=lo * 1e9, vmax=hi * 1e9)
            for i, cd in enumerate(cands):
                a.add_patch(Circle((cd["x"], cd["y"]), 1.2 * cd["sigma"], fill=False, ec="c", lw=0.8))
            a.set_title(f"DS{d} {b:+.1f} V", fontsize=8)
    fig.suptitle(f"Series {tag}: drift-corrected current (line-levelled), cyan = detected defects")
    plt.tight_layout()
    plt.savefig(os.path.join(out, f"fig_aligned_{tag}.png"), dpi=110)
    plt.close()


def shade_flags(a, curve, ymin, ymax):
    for c in curve:
        if not c["distinguishable"]:
            a.axvspan(c["bias"] - 0.05, c["bias"] + 0.05, color="0.85", lw=0, zorder=0)
        if not c["track_ok"]:
            a.axvspan(c["bias"] - 0.05, c["bias"] + 0.05, color="tab:pink", alpha=.25, lw=0, zorder=0)


def fig_iv(R, out, tag):
    for i, D in enumerate(R["defects"]):
        fig, ax = plt.subplots(3, 1, figsize=(7.5, 10), sharex=True)
        for ds, curve in D["curves"].items():
            V = np.array([c["bias"] for c in curve])
            col = DS_COL[ds]
            Id = np.array([c["I_def"] for c in curve]) * 1e9
            Ib = np.array([c["I_bg"] for c in curve]) * 1e9
            sd = np.array([c["I_rep_sd"] for c in curve]) * 1e9
            ax[0].plot(V, Id, "-o", ms=3, color=col, label=f"defect, {DS_LAB[ds]}")
            ax[0].fill_between(V, Id - sd, Id + sd, color=col, alpha=.25)
            ax[0].plot(V, Ib, "--", color=col, alpha=.7, label=f"local background, DS{ds}")
            dI = np.array([c["dI"] for c in curve]) * 1e12
            se = np.array([c["dI_se"] for c in curve]) * 1e12
            ax[1].errorbar(V, dI, yerr=2 * se, fmt="-o", ms=3, color=col, capsize=2, label=f"DS{ds}")
            for key, ls in (("dIdV_I_def", "-"), ("dIdV_I_bg", "--")):
                ax[2].plot(V, np.array([c[key] for c in curve]) * 1e9, ls, color=col,
                           label=f"{'defect' if 'def' in key else 'background'} DS{ds}")
        first = list(D["curves"].values())[0]
        for a in ax:
            shade_flags(a, first, 0, 1)
        ax[0].set_ylabel("I (nA)")
        ax[0].legend(fontsize=7)
        ax[0].set_title(f"Defect D{i} @ (x={D['cand']['x']:.0f}, y={D['cand']['y']:.0f}) px, r={D['r_in']:.0f}px")
        ax[1].axhline(0, color="k", lw=.6)
        ax[1].set_ylabel("ΔI = I_def − I_bg (pA), ±2σ")
        ax[1].legend(fontsize=7)
        ax[2].set_ylabel("dI/dV (nA/V), SG window 5")
        ax[2].set_xlabel("sample bias (V)")
        ax[2].legend(fontsize=7)
        ax[2].text(0.01, 0.95, "grey: |z|<3 (indistinguishable)  pink: tracking unreliable",
                   transform=ax[2].transAxes, fontsize=7, va="top")
        plt.tight_layout()
        plt.savefig(os.path.join(out, f"fig_iv_{tag}_D{i}.png"), dpi=130)
        plt.close()


def write_csv(R, out, tag):
    for i, D in enumerate(R["defects"]):
        rows = []
        for ds, curve in D["curves"].items():
            for c in curve:
                rows.append(dict(dataset=ds, **{k: c[k] for k in (
                    "bias", "n", "I_def", "I_bg", "dI", "dI_se", "z", "rep_sd", "I_rep_sd", "null_sd",
                    "dIdV_I_def", "dIdV_I_bg", "dIdV_dI", "n_tracked", "drift_sigma", "distinguishable",
                    "track_ok")}))
        with open(os.path.join(out, f"iv_{tag}_D{i}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def flagged_ranges(curve, key):
    """Contiguous bias ranges where curve[key] is False."""
    out, cur = [], None
    for c in sorted(curve, key=lambda c: c["bias"]):
        if not c[key]:
            cur = [c["bias"], c["bias"]] if cur is None else [cur[0], c["bias"]]
        elif cur is not None:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return [[round(a, 2), round(b, 2)] for a, b in out]


def synth_validation(imgs, t, cfg, out, tag, n_rep=3, amp_px=25, crop=200, seed=0, links=()):
    """Semi-synthetic test: add a KNOWN smooth drift on top of the real (already drifting)
    frames and check that the change in estimated positions equals the added drift.
    Keeps the real bias-dependent contrast and the featureless frames."""
    rng = np.random.default_rng(seed)
    n = len(imgs)
    H = imgs[0].shape[0]
    o = (H - crop) // 2
    crop_of = lambda im: im[o:o + crop, o:o + crop]  # noqa: E731
    kw = dict(prep_scales=cfg["prep"], K=cfg["K"], max_shift=cfg["max_shift"], px_per_frame=cfg["px_per_frame"],
              extra_pairs=links)
    base = estimate_drift([crop_of(im) for im in imgs], t, **kw)
    res = []
    for r in range(n_rep):
        steps = rng.normal(size=(n, 2))
        walk = np.cumsum(gaussian_filter(steps, (6, 0)), axis=0)
        walk -= walk[0]
        walk *= amp_px / (np.abs(walk).max() + 1e-9)
        sh = [crop_of(ndshift(im, d, order=1, mode="nearest")) for im, d in zip(imgs, walk)]
        est = estimate_drift(sh, t, **kw)
        for name, a, b in (("pose_graph", est["pos"], base["pos"]), ("naive_chain", est["chain"], base["chain"])):
            e = np.hypot(*((a - b) - walk).T)
            res.append(dict(rep=r, method=name, rmse=float(np.sqrt(np.mean(e ** 2))), p90=float(np.percentile(e, 90)),
                            rmse_supported=float(np.sqrt(np.mean(e[est["support"] > 0] ** 2))),
                            rmse_unsupported=float(np.sqrt(np.mean(e[est["support"] == 0] ** 2)))
                            if (est["support"] == 0).any() else None))
        res.append(dict(rep=r, method="no_correction", rmse=float(np.sqrt(np.mean(np.sum(walk ** 2, 1)))),
                        p90=float(np.percentile(np.hypot(*walk.T), 90))))
        if r == 0:
            fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
            for k, lab in enumerate("yx"):
                ax[k].plot(walk[:, k], "k-", lw=2, label="injected drift (truth)")
                ax[k].plot(est["pos"][:, k] - base["pos"][:, k], "g-", label="pose graph")
                ax[k].plot(est["chain"][:, k] - base["chain"][:, k], "r:", label="naive chain")
                ax[k].set_xlabel("frame")
                ax[k].set_ylabel(f"{lab} (px)")
                ax[k].legend(fontsize=7)
            fig.suptitle(f"Semi-synthetic drift recovery, series {tag}")
            plt.tight_layout()
            plt.savefig(os.path.join(out, f"fig_synth_drift_{tag}.png"), dpi=120)
            plt.close()
    agg = {}
    for m in ("pose_graph", "naive_chain", "no_correction"):
        v = [r["rmse"] for r in res if r["method"] == m]
        agg[m] = dict(rmse_px_mean=float(np.mean(v)), rmse_px_sd=float(np.std(v)))
    return dict(reps=res, summary=agg, amp_px=amp_px, crop=crop)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--series", nargs="*", default=["34", "12"])
    ap.add_argument("--bias-step", type=int, default=1)
    ap.add_argument("--no-synth", action="store_true")
    ap.add_argument("--wide", action="store_true", help="also measure each defect with the next-larger aperture")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    metrics = {}
    for tag in a.series:
        t0 = time.time()
        R = run(a.data, [int(c) for c in tag], a.out, tag, bias_step=a.bias_step, wide_apertures=a.wide)
        from pipeline import acq_seconds
        T = np.array([acq_seconds(s) for s in R["scans"]])
        for s, v in zip(R["scans"], T - T[0]):
            s["_t"] = v
        fig_drift(R, a.out, tag)
        fig_maps(R, a.out, tag)
        if R["defects"]:
            fig_iv(R, a.out, tag)
            write_csv(R, a.out, tag)
        m = dict(meta={k: v for k, v in R["meta"].items() if k != "files"}, runtime_s=time.time() - t0, defects=[])
        for i, D in enumerate(R["defects"]):
            dm = dict(id=f"D{i}", **{k: D["cand"][k] for k in ("x", "y", "sigma", "score")},
                      r_in_px=D["r_in"], n_null_patches=D["n_null"])
            for ds, curve in D["curves"].items():
                dm[f"DS{ds}"] = dict(
                    indistinguishable_ranges_V=flagged_ranges(curve, "distinguishable"),
                    untracked_ranges_V=flagged_ranges(curve, "track_ok"),
                    frac_biases_distinguishable=float(np.mean([c["distinguishable"] for c in curve])),
                    frac_frames_detected=float(np.mean([c["n_tracked"] / c["n"] for c in curve])),
                    max_abs_z=float(np.nanmax(np.abs([c["z"] for c in curve]))))
            m["defects"].append(dm)
        try:
            v2_extras(R, a.out, tag, m)
        except Exception as e:  # noqa: BLE001
            m["v2_error"] = repr(e)
        if not a.no_synth:
            from pipeline import series_config
            cfg = series_config(R["meta"]["scan_nm"])
            imgs = [s["channels"]["CurrentTrace"] for s in R["scans"]]
            m["synthetic_drift_validation"] = synth_validation(imgs, T - T[0], cfg, a.out, tag, links=same_bias_links(
                np.array([s["bias"] for s in R["scans"]]), [s["dataset"] for s in R["scans"]]))
        metrics[tag] = m
        print(json.dumps(m, default=float)[:3000], flush=True)
        with open(os.path.join(a.out, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=1, default=float)



# ----------------------------------------------------------------- v2 additions
def onsets(curve, key, nsig=3.0):
    """Conduction onset voltages on each polarity: first |V| from 0 beyond which
    |I - I(0V)| stays > nsig * repeat noise (and > 5 pA floor). Also rectification."""
    cs = sorted(curve, key=lambda c: c["bias"])
    V = np.array([c["bias"] for c in cs])
    I = np.array([c[key] for c in cs])
    noise = np.array([c["I_rep_sd"] for c in cs])
    i0 = int(np.argmin(np.abs(V)))
    dI = I - I[i0]
    thr = np.maximum(nsig * np.nan_to_num(noise, nan=0), 5e-12)
    out = {}
    for side, idx in (("pos", range(i0, len(V))), ("neg", range(i0, -1, -1))):
        idx = list(idx)
        on = None
        for j, k in enumerate(idx):
            if all(abs(dI[kk]) > thr[kk] for kk in idx[j:]):
                on = float(V[k])
                break
        out[f"onset_{side}_V"] = on
    ip, ineg = dI[np.argmax(V)], dI[np.argmin(V)]
    out["I_at_+2V_nA"] = float(ip * 1e9)
    out["I_at_-2V_nA"] = float(ineg * 1e9)
    out["rectification_|I+|/|I-|"] = float(abs(ip) / max(abs(ineg), 1e-15))
    return out


def fig_unmix(U, out, tag, ds):
    from matplotlib.colors import ListedColormap
    k = U["k"]
    cols = plt.cm.tab10(np.arange(10))
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.6))
    lm = np.where(U["labmap"] >= 0, U["labmap"], np.nan)
    ax[0].imshow(lm, origin="lower", cmap=ListedColormap(cols[:k]), vmin=-.5, vmax=k - .5, interpolation="nearest")
    ax[0].set_title(f"GMM classes (k={k} by BIC), repeat A")
    lb = np.where(U["labmap_B"] >= 0, U["labmap_B"], np.nan)
    ax[1].imshow(lb, origin="lower", cmap=ListedColormap(cols[:k]), vmin=-.5, vmax=k - .5, interpolation="nearest")
    ax[1].set_title(f"repeat B (same model): ARI={U['ari_repeat']:.2f} (shuffled ctrl {U['ari_control']:.2f})")
    V = np.array(U["biases"])
    for c in U["classes"]:
        if c["I_mean"] is None:
            continue
        m, s = np.array(c["I_mean"]) * 1e9, np.array(c["I_sd"]) * 1e9
        ax[2].plot(V, m, "-", color=cols[c["cls"]], label=f"class {c['cls']} ({100 * c['frac']:.0f}% px)")
        ax[2].fill_between(V, m - s, m + s, color=cols[c["cls"]], alpha=.2)
        ax[3].plot(V, c["contrast_A"], "-", color=cols[c["cls"]])
        ax[3].plot(V, c["contrast_B"], "--", color=cols[c["cls"]])
    ax[2].set_xlabel("bias (V)")
    ax[2].set_ylabel("I (nA), mean ± pixel sd")
    ax[2].legend(fontsize=7)
    ax[3].axhline(0, color="k", lw=.5)
    ax[3].set_xlabel("bias (V)")
    ax[3].set_ylabel("local contrast (noise units); solid A, dashed B")
    fig.suptitle(f"Series {tag} DS{ds}: unsupervised spectral classes of the (x,y,V) cube")
    plt.tight_layout()
    plt.savefig(os.path.join(out, f"fig_unmix_{tag}_DS{ds}.png"), dpi=110)
    plt.close()
    n = len(U["nmf_H"])
    fig, ax = plt.subplots(1, n + 1, figsize=(4.5 * (n + 1), 4))
    for j in range(n):
        ax[j].imshow(np.where(U["labmap"] >= 0, U["nmf_maps"][j], np.nan), origin="lower", cmap="magma")
        ax[j].set_title(f"NMF abundance {j}")
        ax[n].plot(V, np.array(U["nmf_H"][j]) * 1e9, label=f"endmember {j}")
    ax[n].set_xlabel("bias (V)")
    ax[n].set_ylabel("|I − I(0)| (nA)")
    ax[n].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out, f"fig_nmf_{tag}_DS{ds}.png"), dpi=110)
    plt.close()


def replication(D, z_thr=3.0):
    """Held-out replication across the two sweep directions (and the two repeats).

    A bias-window claim for a defect must show |z| >= z_thr with the same sign in BOTH the
    descending and the ascending sweep (bias and elapsed time are confounded inside one
    sweep, so a one-sweep feature may be a tip change). The same statistic is computed for
    empty background apertures (shifted-site null) -> false-replication rate."""
    fr = D["frames"]
    dss = sorted(set(f["dataset"] for f in fr))
    if len(dss) < 2:
        return None
    biases = sorted(set(round(f["bias"], 2) for f in fr))
    npatch = len(fr[0]["null_dI"])

    def zs(ds, b, patch=None):
        r = [f for f in fr if f["dataset"] == ds and abs(f["bias"] - b) < 1e-6]
        if not r:
            return np.nan, np.nan, np.nan
        sd = np.sqrt(np.nanmean([f["null_sd"] ** 2 for f in r]))
        vals = [f["dI"] if patch is None else f["null_dI"][patch] for f in r]
        zr = [v / sd for v in vals]  # per-repeat z
        return np.nanmean(vals) / (sd / np.sqrt(len(r))), zr[0], zr[-1]

    rows, n_rep_def = [], 0
    for b in biases:
        za, a1, a2 = zs(dss[0], b)
        zb, b1, b2 = zs(dss[1], b)
        rep = bool(abs(za) >= z_thr and abs(zb) >= z_thr and np.sign(za) == np.sign(zb))
        one = bool((abs(za) >= z_thr) != (abs(zb) >= z_thr) or (abs(za) >= z_thr and abs(zb) >= z_thr and not rep))
        rows.append(dict(bias=b, z_sweepA=float(za), z_sweepB=float(zb), replicated=rep, one_sweep_only=one,
                         repeats_agree=bool(np.sign(a1) == np.sign(a2) == np.sign(b1) == np.sign(b2))))
        n_rep_def += rep
    nul = []
    for pt in range(npatch):
        k = 0
        for b in biases:
            za = zs(dss[0], b, pt)[0]
            zb = zs(dss[1], b, pt)[0]
            k += bool(abs(za) >= z_thr and abs(zb) >= z_thr and np.sign(za) == np.sign(zb))
        nul.append(k)
    nul = np.array(nul, float)
    return dict(per_bias=rows, n_replicated_biases=int(n_rep_def), n_biases=len(biases),
                replicated_V=[r["bias"] for r in rows if r["replicated"]],
                one_sweep_only_V=[r["bias"] for r in rows if r["one_sweep_only"]],
                null_replicated_per_patch_mean=float(nul.mean()), null_replicated_per_patch_p95=float(np.percentile(nul, 95)),
                null_false_replication_rate=float(nul.sum() / (len(nul) * len(biases))),
                empirical_p=float((1 + (nul >= n_rep_def).sum()) / (1 + len(nul))))


def v2_extras(R, out, tag, m):
    from unmix import build_cubes, unmix
    m["unmixing"] = {}
    for ds in sorted(set(s["dataset"] for s in R["scans"])):
        try:
            U = unmix(*build_cubes(R["aligned"], R["scans"], ds))
        except Exception as e:  # noqa: BLE001
            m["unmixing"][f"DS{ds}"] = dict(error=repr(e))
            continue
        fig_unmix(U, out, tag, ds)
        m["unmixing"][f"DS{ds}"] = {k: U[k] for k in ("k", "bic", "ari_repeat", "ari_control", "pca_explained",
                                                    "nmf_recon_err")}
        m["unmixing"][f"DS{ds}"]["class_frac"] = [c["frac"] for c in U["classes"]]
    for i, D in enumerate(R["defects"]):
        rp = replication(D)
        if rp is not None:
            m["defects"][i]["descriptive_concordance"] = {k: v for k, v in rp.items() if k != "per_bias"}
            m["defects"][i]["descriptive_concordance_per_bias"] = rp["per_bias"]
            fig, a = plt.subplots(figsize=(8, 3.6))
            Vb = [r["bias"] for r in rp["per_bias"]]
            dss = sorted(D["curves"])
            a.plot(Vb, [r["z_sweepA"] for r in rp["per_bias"]], "-o", ms=3, color=DS_COL[dss[0]], label=DS_LAB[dss[0]])
            a.plot(Vb, [r["z_sweepB"] for r in rp["per_bias"]], "-s", ms=3, color=DS_COL[dss[1]], label=DS_LAB[dss[1]])
            a.axhspan(-3, 3, color="0.88", zorder=0, label="|z|<3: indistinguishable")
            for r in rp["per_bias"]:
                if r["replicated"]:
                    a.axvspan(r["bias"] - .05, r["bias"] + .05, color="tab:green", alpha=.3, lw=0)
            a.set_yscale("symlog", linthresh=3)
            a.set_xlabel("sample bias (V)")
            a.set_ylabel("defect contrast z (vs empty-aperture null)")
            a.set_title(f"D{i}: DESCRIPTIVE concordance (sites selected using both sweeps, no p-value): "
                        f"{rp['n_replicated_biases']}/{rp['n_biases']} biases same-sign |z|>=3 in both sweeps", fontsize=8)
            a.legend(fontsize=7)
            plt.tight_layout()
            plt.savefig(os.path.join(out, f"fig_concordance_{tag}_D{i}.png"), dpi=130)
            plt.close()
        for ds, curve in D["curves"].items():
            m["defects"][i][f"DS{ds}"]["onsets_defect"] = onsets(curve, "I_def")
            m["defects"][i][f"DS{ds}"]["onsets_background"] = onsets(curve, "I_bg")


if __name__ == "__main__":
    main()
