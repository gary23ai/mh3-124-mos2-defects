"""End-to-end cAFM bias-series pipeline.

    python src/pipeline.py --data <data/1.24> --series 34 --out results

series "34" = datasets 3 (+2 -> -2 V) and 4 (-2 -> +2 V) of the same defect,
registered jointly in one pose graph (acquisition-time order) so both sweep
directions live in one coordinate frame.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import cpu_limits  # noqa: E402,F401  (thread caps + low priority, before numpy)
import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
from scipy.ndimage import shift as ndshift

from io_ibw import load_dataset  # noqa: E402
from register import estimate_drift, estimate_drift_lattice, same_bias_links  # noqa: E402
from detect import zmap, evidence_from_z, find_candidates, refine_center, track_z  # noqa: E402
from spectra import contrast, null_patches, sg_derivative  # noqa: E402

CH = "CurrentTrace"
SAT = 19.5e-9


def acq_seconds(s):
    d = dt.datetime.strptime(f"{s['date']} {s['time']}", "%Y-%m-%d %I:%M:%S %p")
    return d.timestamp()


def series_config(scan_nm):
    # scales in nm -> px; chosen from physics: defect electronic footprint ~0.5-3 nm
    px = scan_nm / 256.0
    if scan_nm <= 20:
        return dict(prep=(3.0, 30.0), sigmas=[6.0, 12.0, 24.0], px_per_frame=3.0, max_shift=60, K=6)
    return dict(prep=(1.5, 15.0), sigmas=[2.0, 4.0, 8.0], px_per_frame=3.0, max_shift=60, K=6, px_nm=px)


_G = {}


def _spectra_job(job):
    """Forced photometry for one defect (+ random nulls + matched null sites) in all frames."""
    ci, match_sites = job
    g = _G
    aligned, cands, valid, defect_mask, yy, xx = g["aligned"], g["cands"], g["valid"], g["defect_mask"], g["yy"], g["xx"]
    c = cands[ci]
    s = c["sigma"]
    r_in, r0, r1 = 1.2 * s, 2.5 * s, 4.0 * s
    excl = np.zeros(valid.shape, bool)
    for cj, c2 in enumerate(cands):
        if cj != ci:
            excl |= np.hypot(yy - c2["y"], xx - c2["x"]) <= 2.0 * c2["sigma"]
    nulls = [(float(round(a)), float(round(b))) for a, b in
             null_patches(valid, defect_mask, r_in, r1, n=g["n_null"])]
    match_sites = [(float(round(a)), float(round(b))) for a, b in match_sites]
    rows = []
    for k, a in enumerate(aligned):
        idf, ibg, d, rws = contrast(a, c["y"], c["x"], r_in, r0, r1, excl, return_rows=True)
        nd_all = np.array([contrast(a, py, px, r_in, r0, r1, defect_mask)[2] for py, px in nulls])
        md_all = np.array([contrast(a, py, px, r_in, r0, r1, defect_mask)[2] for py, px in match_sites])
        nd = nd_all[np.isfinite(nd_all)]
        sn = 1.4826 * np.median(np.abs(nd - np.median(nd))) if nd.size >= 5 else np.nan
        m = g["trk"][k].get(ci)
        sc = g["scans"][k]
        rows.append(dict(frame=k, file=sc["file"], dataset=sc["dataset"], bias=g["V"][k],
                         t=g["t"][k], scan_down=sc["scan_down"], I_def=idf, I_bg=ibg, dI=d,
                         null_sd=sn, n_null=int(nd.size), null_dI=nd_all.tolist(), match_dI=md_all.tolist(),
                         tracked=m is not None, z_det=(m[2] if m else np.nan), drift_sigma=float(g["psig"][k]),
                         rows_dI=(rws[0].tolist() if rws is not None else []),
                         rows_w=(rws[1].tolist() if rws is not None else [])))
    return dict(cand=c, r_in=r_in, r_bg=(r0, r1), n_null=len(nulls), n_match=len(match_sites),
                match_sites=match_sites, frames=rows)


def merge_candidates(cands, factor=6.0):
    """Greedy merge (by score) of candidates closer than factor * max(sigma): one physical
    defect can yield several peaks at different scales / slightly offset positions."""
    keep = []
    for c in sorted(cands, key=lambda c: -c["score"]):
        hit = [k for k in keep if np.hypot(c["y"] - k["y"], c["x"] - k["x"]) < factor * max(c["sigma"], k["sigma"])]
        if hit:
            hit[0].setdefault("merged", []).append({k: c[k] for k in ("x", "y", "sigma", "score")})
        else:
            keep.append(dict(c))
    return keep


def align_stack(imgs, pos, pad):
    H, W = imgs[0].shape
    out = []
    for im, p in zip(imgs, pos):
        c = np.full((H + 2 * pad, W + 2 * pad), np.nan)
        c[pad:pad + H, pad:pad + W] = im
        out.append(ndshift(c, -np.asarray(p), order=1, mode="constant", cval=np.nan))
    return out


def run(data, datasets, out, tag, bias_step=1, wide_apertures=False, cross_links=True, n_null=40,
        merge_factor=None, n_boot=0, lattice=False, frozen=False, n_match=200, n_proc=1, thr_mad=6.0, disc_ds=None):
    """bias_step>1 keeps every k-th bias level (smoke tests on a subset).

    frozen=True: defect discovery (locations, widths) uses ONLY the descending sweep, scan 1
    (first repeat at each bias). Every other frame is held out for testing. For each defect
    we also measure `n_match` matched null sites: the strongest local maxima of the SAME
    discovery-half evidence map away from all candidates, so nulls pass the same search.
    Drift registration still uses all frames (geometry only, no defect selection)."""
    scans = []
    for n in datasets:
        for s in load_dataset(data, n):
            s["dataset"] = n
            if bias_step > 1 and int(round(abs(s["bias"]) * 10)) % bias_step:
                continue
            scans.append(s)
    scans.sort(key=acq_seconds)
    t = np.array([acq_seconds(s) for s in scans])
    t -= t[0]
    V = np.array([s["bias"] for s in scans])
    scan_nm = scans[0]["scan_size"] * 1e9
    px_nm = scan_nm / scans[0]["npx"]
    cfg = series_config(scan_nm)
    imgs = [s["channels"][CH] for s in scans]
    sat_frac = [float((np.abs(im) >= SAT).mean()) for im in imgs]
    os.makedirs(out, exist_ok=True)

    # ---------------- 1. drift: pairwise sign-agnostic NCC + pose graph (lambda by CV)
    links = same_bias_links(V, [s["dataset"] for s in scans]) if cross_links else []
    dkw = dict(prep_scales=cfg["prep"], K=cfg["K"], max_shift=cfg["max_shift"], px_per_frame=cfg["px_per_frame"],
               extra_pairs=links)
    if lattice:
        dr = estimate_drift_lattice(imgs, t, [s["scan_down"] for s in scans], **dkw)
    else:
        dr = estimate_drift(imgs, t, **dkw)
    dr["n_cross_links"] = len(links)
    pos, psig, support, pairs, chain = dr["pos"], dr["sig"], dr["support"], dr["pairs"], dr["chain"]
    pad = int(np.ceil(np.abs(pos).max())) + 2
    aligned = align_stack(imgs, pos, pad)
    cover = np.mean([np.isfinite(a) for a in aligned], axis=0)
    valid = cover >= 0.5

    # ---------------- 2. detection (no prior on location / bias): z-maps computed in each
    # native frame (no NaN edges), border of 1 sigma blanked, then mapped to the drift-free canvas
    zst = {}
    for sg in cfg["sigmas"]:
        zs = []
        for im in imgs:
            z = zmap(im, sg)
            b = int(sg)
            z[:b], z[-b:], z[:, :b], z[:, -b:] = np.nan, np.nan, np.nan, np.nan
            zs.append(z)
        zst[sg] = align_stack(zs, pos, pad)
    # discovery half: descending sweep (first dataset in time) and scan 1 of each bias
    first_ds = disc_ds or scans[0]["dataset"]
    seen, disc_idx = set(), []
    for k, s_ in enumerate(scans):
        key = (s_["dataset"], round(s_["bias"], 2))
        if s_["dataset"] == first_ds and key not in seen:
            disc_idx.append(k)
        seen.add(key)
    split = np.array(["disc" if k in disc_idx else
                      ("rep2" if scans[k]["dataset"] == first_ds else "rev") for k in range(len(scans))])
    if frozen:
        E = evidence_from_z({sg: [zst[sg][k] for k in disc_idx] for sg in zst})
    else:
        E = evidence_from_z(zst)
    cands = find_candidates(E, cfg["sigmas"], valid, thr_mad=thr_mad)
    # drop candidates whose aperture is not fully inside the well-covered area (edge artefacts)
    from scipy.ndimage import distance_transform_edt
    dist_in = distance_transform_edt(valid)
    cands = [c for c in cands if dist_in[int(round(c["y"])), int(round(c["x"]))] >= 2.0 * c["sigma"]]
    if merge_factor:
        cands = merge_candidates(cands, merge_factor)
    if wide_apertures:
        # same position, next-larger aperture: the defect footprint changes with tip state
        sg = sorted(cfg["sigmas"])
        extra = [dict(c, sigma=sg[sg.index(c["sigma"]) + 1], wide_of=i) for i, c in enumerate(cands)
                 if sg.index(c["sigma"]) + 1 < len(sg)]
        cands = cands + extra
    cands = [refine_center(E[c["sigma"]], c) for c in cands]
    trk = track_z(zst, cands)

    # ---------------- 3. spectra
    defect_mask = np.zeros(valid.shape, bool)
    yy, xx = np.mgrid[:valid.shape[0], :valid.shape[1]]
    for c in cands:
        defect_mask |= np.hypot(yy - c["y"], xx - c["x"]) <= 2.0 * c["sigma"]
    biases = np.round(np.unique(np.round(V, 2)), 2)
    from scipy.ndimage import distance_transform_edt as _edt
    from skimage.feature import peak_local_max as _plm
    dist_c = _edt(~defect_mask)
    global _G
    _G = dict(aligned=aligned, cands=cands, valid=valid, defect_mask=defect_mask, yy=yy, xx=xx, scans=scans,
              V=V, t=t, psig=psig, trk=trk, n_null=n_null)
    jobs = []
    for ci, c in enumerate(cands):
        sgm = c["sigma"]
        msk = valid & (dist_in >= 4.0 * sgm) & (dist_c >= 4.0 * sgm)
        e = np.where(msk, np.nan_to_num(E[sgm], nan=0.0), 0.0)
        mpk = _plm(e, min_distance=max(2, int(sgm)), num_peaks=n_match, exclude_border=False) if frozen else []
        jobs.append((ci, [(float(a), float(b)) for a, b in mpk]))
    if n_proc > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(n_proc, len(jobs))) as pool:
            per_def = pool.map(_spectra_job, jobs)
    else:
        per_def = [_spectra_job(j) for j in jobs]
    for D in per_def:
        D["split"] = split.tolist()

    # ---------------- 4. per-bias aggregation (two repeats) per sweep
    summary = []
    for D in per_def:
        fr = D["frames"]
        curves = {}
        for ds in datasets:
            sub = [f for f in fr if f["dataset"] == ds]
            curve = []
            for b in biases:
                r = [f for f in sub if abs(f["bias"] - b) < 1e-6]
                if not r:
                    continue
                dI = np.array([f["dI"] for f in r])
                Id = np.array([f["I_def"] for f in r])
                Ib = np.array([f["I_bg"] for f in r])
                sn = np.array([f["null_sd"] for f in r])
                ok = np.isfinite(dI) & np.isfinite(sn)
                nf = int(ok.sum())
                if nf == 0:
                    continue
                curve.append(dict(bias=float(b), n=nf, I_def=float(np.nanmean(Id[ok])), I_bg=float(np.nanmean(Ib[ok])),
                                  dI=float(np.mean(dI[ok])), dI_rep_diff=float(np.ptp(dI[ok])) if nf > 1 else np.nan,
                                  I_def_rep_diff=float(np.ptp(Id[ok])) if nf > 1 else np.nan,
                                  null_sd=float(np.sqrt(np.mean(sn[ok] ** 2) / nf)),
                                  n_tracked=int(sum(f["tracked"] for f in r)),
                                  drift_sigma=float(max(f["drift_sigma"] for f in r))))
            # repeat noise, pooled over +/-2 neighbouring biases (n=2 per bias is too few alone)
            rd = np.array([c["dI_rep_diff"] for c in curve])
            rdI = np.array([c["I_def_rep_diff"] for c in curve])
            for i, c in enumerate(curve):
                w = slice(max(0, i - 2), i + 3)
                c["rep_sd"] = float(np.sqrt(np.nanmean(rd[w] ** 2) / 2))  # per-scan sd from pair diffs
                c["I_rep_sd"] = float(np.sqrt(np.nanmean(rdI[w] ** 2) / 2))
                se = np.sqrt(c["null_sd"] ** 2 + c["rep_sd"] ** 2 / c["n"])
                c["dI_se"] = float(se)
                c["z"] = float(c["dI"] / se) if se > 0 else np.nan
                c["distinguishable"] = bool(abs(c["z"]) >= 3)
                c["track_ok"] = bool(c["n_tracked"] > 0 or c["drift_sigma"] < 0.5 * D["r_in"])
            Vb = np.array([c["bias"] for c in curve])
            for key in ("I_def", "I_bg", "dI"):
                g = sg_derivative(Vb, np.array([c[key] for c in curve]))
                for c, v in zip(curve, g):
                    c["dIdV_" + key] = float(v)
            curves[ds] = curve
        D["curves"] = curves
        summary.append(D)

    meta = dict(tag=tag, datasets=datasets, n_frames=len(scans), scan_nm=scan_nm, px_nm=px_nm,
                cfg={k: v for k, v in cfg.items()}, drift_lambda=dr["lam"], n_cross_links=dr["n_cross_links"], drift_cv=dr["cv"], sat_frac_max=max(sat_frac),
                files=[s["file"] for s in scans])
    np.savez_compressed(os.path.join(out, f"state_{tag}.npz"), pos=pos, psig=psig, chain=chain, t=t, V=V,
                        support=support, cover=cover, pad=pad,
                        **{f"E_{s}": E[s] for s in cfg["sigmas"]})
    with open(os.path.join(out, f"pairs_{tag}.json"), "w") as f:
        json.dump(pairs, f)
    with open(os.path.join(out, f"defects_{tag}.json"), "w") as f:
        json.dump(dict(meta=meta, defects=summary), f, indent=1, default=float)
    return dict(meta=meta, scans=scans, aligned=aligned, drift=dr, pad=pad, E=E, cands=cands, defects=summary, valid=valid, zst=zst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--series", default="34")
    ap.add_argument("--out", default="results")
    ap.add_argument("--bias-step", type=int, default=1, help="use every k-th bias (local smoke test)")
    a = ap.parse_args()
    ds = [int(c) for c in a.series]
    R = run(a.data, ds, a.out, a.series, bias_step=a.bias_step)
    print(json.dumps(R["meta"], default=str)[:600])
    for D in R["defects"]:
        print(D["cand"])
