"""Round 2 for 1.24 (Colab, multi-core). Frozen-discovery held-out replication with matched
nulls, injection curve, f(V)+g(t), GP dI/dV, merged candidates, lattice-ruler variant,
headline figure.

    python src/round2.py --data /content/data/1.24 --out results/round2 --n-proc 8
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

import make_all as MA  # noqa: E402
from pipeline import run, acq_seconds  # noqa: E402
from stats124 import frozen_test, injection_curve, fit_f_plus_g, gp_didv  # noqa: E402


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


_T_cache = {}


def analyse(R, out, tag):
    T = np.array([acq_seconds(s) for s in R["scans"]])
    for s, v in zip(R["scans"], T - T[0]):
        s["_t"] = v
    MA.fig_drift(R, out, tag)
    MA.fig_maps(R, out, tag)
    MA.fig_iv(R, out, tag)
    MA.write_csv(R, out, tag)
    m = dict(meta={k: v for k, v in R["meta"].items() if k != "files"}, defects=[])
    for i, D in enumerate(R["defects"]):
        dm = dict(id=f"D{i}", **{k: D["cand"][k] for k in ("x", "y", "sigma", "score")},
                  merged_from=D["cand"].get("merged", []), r_in_px=D["r_in"],
                  n_null_random=D["n_null"], n_null_matched=D.get("n_match", 0))
        for ds, curve in D["curves"].items():
            dm[f"DS{ds}"] = dict(indistinguishable_ranges_V=MA.flagged_ranges(curve, "distinguishable"),
                                 frac_biases_distinguishable=float(np.mean([c["distinguishable"] for c in curve])),
                                 onsets_defect=MA.onsets(curve, "I_def"), onsets_background=MA.onsets(curve, "I_bg"))
        fr = D["frames"]
        V = np.array([f["bias"] for f in fr])
        tt = np.array([f["t"] for f in fr]) / 60.0
        ds = np.array([f["dataset"] for f in fr])
        sd = np.array([f["null_sd"] for f in fr])
        dI = np.array([f["dI"] for f in fr])
        # (1) frozen held-out replication + matched nulls + bootstrap CI
        ft = frozen_test(D)
        _T_cache[(tag, i)] = ft["nulls"]["matched"]["_T_rev"]
        dm["frozen_test"] = strip(ft)
        # (2) decision-level injection curve (main defects only, to save time)
        if i < 3 and D.get("n_match", 0) > 20:
            dm["injection"] = injection_curve(D)
        # (3) f(V)+g(t): defect contrast in null-sd units, and background log-current (V >= 0.6 V)
        dm["fg_contrast"] = fit_f_plus_g(V, tt, dI / sd)
        Ib = np.array([f["I_bg"] for f in fr])
        sel = V >= 0.6
        y = np.full_like(Ib, np.nan)
        y[sel] = np.log10(np.clip(Ib[sel], 1e-12, None))
        fb = fit_f_plus_g(V, tt, y)
        fb["tip_factor_max_over_min"] = float(10 ** fb["g_range"])
        dm["fg_background_log10I"] = fb
        # sweep-resolved background ratio at the host-flagged +1 V region
        r = {}
        for b in (0.8, 1.0, 1.2, 1.4):
            a1 = Ib[(np.abs(V - b) < 1e-6) & (ds == ds.min())]
            a2 = Ib[(np.abs(V - b) < 1e-6) & (ds == ds.max())]
            r[str(b)] = float(np.nanmean(a1) / np.nanmean(a2))
        dm["bg_ratio_desc_over_asc"] = r
        # (6) GP dI/dV per sweep
        gps = {}
        for d_ in sorted(set(ds)):
            mk = ds == d_
            for key, arr in (("I_def", np.array([f["I_def"] for f in fr])), ("I_bg", Ib), ("dI", dI)):
                try:
                    gps[f"DS{d_}_{key}"] = gp_didv(V[mk], arr[mk] * 1e9)
                except Exception as e:  # noqa: BLE001
                    gps[f"DS{d_}_{key}"] = dict(error=repr(e))
        dm["_gp"] = gps
        with open(os.path.join(out, f"gp_didv_{tag}_D{i}.json"), "w") as f:
            json.dump(gps, f)
        m["defects"].append(dm)
    try:
        MA.v2_extras(R, out, tag, m)  # unmixing + descriptive concordance figures
    except Exception as e:  # noqa: BLE001
        m["v2_error"] = repr(e)
    return m


def fig_frozen(R, m, out, tag):
    for i, (D, dm) in enumerate(zip(R["defects"], m["defects"])):
        ft = dm["frozen_test"]
        d = ft["defect"]
        fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[2.2, 1]))
        if d["nW"]:
            Wv = np.array(d["W"])
            ax[0].bar(Wv - 0.02, np.array(d["sign"]) * 3, width=0.035, color="0.6", label="discovery window (scan 1, desc.), |z|≥3")
            ax[0].plot(Wv, np.array(d["z_rev"]), "s", color="tab:blue", label="held-out ascending sweep z")
            ax[0].plot(Wv, np.array(d["z_rep2"]), "o", mfc="none", color="tab:red", label="held-out desc. scan 2 z")
        ax[0].axhspan(-3, 3, color="0.92", zorder=0)
        ax[0].axhline(0, color="k", lw=.5)
        ax[0].set_xlim(-2.1, 2.1)
        ax[0].set_xlabel("sample bias (V)")
        ax[0].set_ylabel("z (vs empty-aperture null)")
        ax[0].legend(fontsize=7)
        nm = ft["nulls"]["matched"]
        Tn = np.array(_T_cache.get((tag, i), []))
        if Tn.size:
            ax[1].hist(Tn, bins=30, color="0.7", label=f"null sites through identical search (eligible n={Tn.size})")
        if np.isfinite(d.get("T_rev", np.nan)):
            ax[1].axvline(d["T_rev"], color="tab:blue", lw=2, label=f"defect T={d['T_rev']:.1f}, p={nm.get('p_T_rev')}")
        ax[1].set_xlabel("held-out statistic T (mean signed z on ascending sweep)")
        ax[1].legend(fontsize=7)
        fig.suptitle(f"Series {tag} D{i}: frozen discovery on descending scan 1 -> held-out test", fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(out, f"fig_frozen_{tag}_D{i}.png"), dpi=130)
        plt.close()


def fig_headline(R, m, out, tag, k_def=0):
    D, dm = R["defects"][k_def], m["defects"][k_def]  # noqa: F841
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 3)
    scans, aligned = R["scans"], R["aligned"]
    V = np.array([s["bias"] for s in scans])
    ds = np.array([s["dataset"] for s in scans])
    for c, b in enumerate((1.5, -0.4)):
        a = fig.add_subplot(gs[0, c])
        k = np.where((ds == ds.min()) & (np.abs(V - b) < 1e-6))[0][0]
        img = aligned[k] - np.nanmedian(aligned[k], axis=1, keepdims=True)
        g = gaussian_filter(np.nan_to_num(img, nan=0), 1.5)
        g[~np.isfinite(img)] = np.nan
        lo, hi = np.nanpercentile(g, [1, 99])
        a.imshow(g * 1e9, origin="lower", cmap="inferno", vmin=lo * 1e9, vmax=hi * 1e9)
        for i, cd in enumerate(R["cands"]):
            a.add_patch(Circle((cd["x"], cd["y"]), 1.2 * cd["sigma"], fill=False, ec="c", lw=1))
            a.text(cd["x"] + 2 * cd["sigma"], cd["y"], f"D{i}", color="c", fontsize=8)
        a.set_title(f"({'ab'[c]}) drift-corrected current, {b:+.1f} V (descending sweep)", fontsize=9)
        a.axis("off")
        if c == 0:
            ins = a.inset_axes([0.62, 0.02, 0.36, 0.3])
            dr = R["drift"]
            tt = np.array([s["_t"] for s in scans]) / 60
            px = R["meta"]["px_nm"]
            ins.plot(tt, dr["pos"][:, 1] * px, "w-", lw=1)
            ins.plot(tt, dr["pos"][:, 0] * px, "y-", lw=1)
            ins.set_facecolor("k")
            ins.tick_params(colors="w", labelsize=6)
            ins.set_title("drift (nm) vs time: x white, y yellow", color="k", fontsize=6)
    # (c) frozen test (all strong candidates share the same matched null when sigma matches)
    a = fig.add_subplot(gs[0, 2])
    Tn = np.array(_T_cache.get((tag, k_def), []))
    if Tn.size:
        a.hist(Tn, bins=30, color="0.7", label=f"null sites through identical search (eligible n={Tn.size})")
    for j, col in ((0, "tab:blue"), (1, "tab:purple")):
        if j >= len(m["defects"]):
            continue
        dj = m["defects"][j]["frozen_test"]["defect"]
        nj = m["defects"][j]["frozen_test"]["nulls"]["matched"]
        if not np.isfinite(dj.get("T_rev", np.nan)):
            continue
        ci = dj.get("T_rev_CI95", [np.nan, np.nan])
        a.axvline(dj["T_rev"], color=col, lw=2.5,
                  label=f"D{j}: T={dj['T_rev']:.1f} [{ci[0]:.1f}, {ci[1]:.1f}], p={nj.get('p_T_rev'):.3f}")
    if Tn.size:
        a.axvline(np.percentile(Tn, 95), color="k", ls=":", label="null 95th pct")
    a.set_xlabel("held-out ascending-sweep statistic T (mean signed z)")
    a.set_title("(c) frozen discovery (desc. scan 1) -> held-out test", fontsize=9)
    a.legend(fontsize=7)
    # (d) Delta I with z flags both sweeps
    d = dm["frozen_test"]["defect"]
    a = fig.add_subplot(gs[1, :2])
    for dsn, curve in D["curves"].items():
        Vb = np.array([c["bias"] for c in curve])
        y = np.array([c["dI"] for c in curve]) * 1e12
        e = np.array([c["dI_se"] for c in curve]) * 1e12
        a.errorbar(Vb, y, 2 * e, fmt="-o", ms=3, capsize=2, color=MA.DS_COL[dsn], label=MA.DS_LAB[dsn])
    for w in d["W"]:
        if w in d["replicated_V_rev"]:
            a.axvspan(w - .05, w + .05, color="tab:green", alpha=.25, lw=0)
    a.axhline(0, color="k", lw=.5)
    a.set_yscale("symlog", linthresh=20)
    a.set_xlabel("sample bias (V)")
    a.set_ylabel("ΔI = I_def − I_bg (pA), ±2σ")
    a.set_title("(d) defect contrast; green = discovered on desc. scan 1 AND replicated (z≥3) on held-out ascending sweep", fontsize=9)
    a.legend(fontsize=7)
    # (e) GP dI/dV of defect and background
    a = fig.add_subplot(gs[1, 2])
    gp = dm["_gp"]
    for key, ls in (("I_def", "-"), ("I_bg", "--")):
        for dsn in sorted(D["curves"]):
            g = gp.get(f"DS{dsn}_{key}")
            if not g or "error" in g:
                continue
            Vg = np.array(g["V"])
            a.plot(Vg, g["dIdV_mean"], ls, color=MA.DS_COL[dsn], label=f"{'defect' if key == 'I_def' else 'background'} DS{dsn}")
            a.fill_between(Vg, g["dIdV_lo"], g["dIdV_hi"], color=MA.DS_COL[dsn], alpha=.15)
    a.set_xlabel("sample bias (V)")
    a.set_ylabel("GP dI/dV (nA/V), 95% band")
    a.set_title("(e) dI/dV with uncertainty (edges included)", fontsize=9)
    a.legend(fontsize=6)
    fig.suptitle(f"MoS₂ cAFM series {tag}: drift-corrected forced photometry with held-out sweep replication", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(out, f"fig_headline_{tag}.png"), dpi=140)
    plt.close()


def fig_fg(m, out, tag):
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
    for i, dm in enumerate(m["defects"][:3]):
        for a, key in zip(ax, ("fg_contrast", "fg_background_log10I")):
            f = dm[key]
            a.plot(f["t"], f["g"], label=f"D{i}: F-test p={f['p']:.1e}, range={f['g_range']:.2f}")
    ax[0].set_ylabel("g(t) of contrast (null-sd units)")
    ax[1].set_ylabel("g(t) of log10 I_background (V≥0.6 V)")
    for a in ax:
        a.set_xlabel("acquisition time (min)")
        a.legend(fontsize=7)
    fig.suptitle(f"Series {tag}: time-only component from contrast = f(V) + g(t) over both sweeps", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out, f"fig_fg_{tag}.png"), dpi=130)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/round2")
    ap.add_argument("--n-proc", type=int, default=8)
    ap.add_argument("--configs", nargs="*", default=["12", "34", "34L"])
    ap.add_argument("--n-null", type=int, default=200)
    ap.add_argument("--n-match", type=int, default=200)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    allm = {}
    for cfg in a.configs:
        t0 = time.time()
        tag = cfg.rstrip("L")
        lat = cfg.endswith("L")
        R = run(a.data, [int(c) for c in tag], a.out, cfg, n_null=a.n_null, merge_factor=6.0, lattice=lat,
                frozen=True, n_match=a.n_match, n_proc=a.n_proc)
        m = analyse(R, a.out, cfg)
        fig_frozen(R, m, a.out, cfg)
        fig_fg(m, a.out, cfg)
        if R["defects"]:
            try:
                fig_headline(R, m, a.out, cfg)
            except Exception as e:  # noqa: BLE001
                m["headline_error"] = repr(e)
        m["runtime_s"] = time.time() - t0
        if lat:
            m["lattice"] = {k: R["drift"].get(k) for k in ("n_lattice_pairs", "n_lattice_good", "lattice_conf_median")}
        allm[cfg] = strip(m)
        with open(os.path.join(a.out, "metrics_round2.json"), "w") as f:
            json.dump(allm, f, indent=1, default=float)
        print(cfg, "done", m["runtime_s"], flush=True)


if __name__ == "__main__":
    main()
