"""Audit fix: null sites pushed through the FULL discovery path (multiscale find_candidates ->
edge filter -> merge -> refine_center) on the same discovery-half evidence map E. Real defects
are the outputs above the 6-MAD threshold; null sites are the next-ranked outputs of the same
path (below threshold, automatically >= merge distance from every higher-ranked output). Each
null site is measured with ITS OWN selected aperture (1.2 sigma) in every frame and given the
identical frozen window selection + held-out test.

    python src/fullnull.py --data /content/data/1.24 --out /content/r4 --n-proc 8
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

import pipeline as P  # noqa: E402
import round2 as R2  # noqa: E402
from detect import find_candidates, refine_center  # noqa: E402
from stats124 import site_stats  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="/content/r4")
    ap.add_argument("--n-proc", type=int, default=8)
    ap.add_argument("--n-sites", type=int, default=200)
    ap.add_argument("--n-null-rand", type=int, default=60)
    ap.add_argument("--null-sigmas", type=float, nargs="*", default=None,
                    help="restrict the null search path to these scales (scale-matched null)")
    ap.add_argument("--retrace-poses", action="store_true", help="use the challenger's retrace pose graph")
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--series", default="12")
    ap.add_argument("--disc-ds", type=int, default=None, help="dataset whose scan 1 is the discovery half")
    ap.add_argument("--thr", type=float, default=6.0, help="discovery threshold (MAD units), same for nulls")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tag, merge = a.series, 6.0
    dsets = [int(c) for c in a.series]
    if a.retrace_poses:
        from graph_retrace import graph
        from io_ibw import load_dataset
        sc = []
        for n in dsets:
            sc.extend(load_dataset(a.data, n))
        sc.sort(key=P.acq_seconds)
        x, cov, _ = graph(sc, auxiliary=True)
        del sc
        sig_ = np.sqrt(np.clip(np.diag(cov), 0, None))
        P.estimate_drift = lambda imgs, t_, **k: dict(pos=np.asarray(x, float), sig=sig_, support=np.ones(len(imgs)),
                                                      pairs=[], lam=float("nan"), cv={}, chain=np.asarray(x, float))
    R = P.run(a.data, dsets, a.out, tag, n_null=200, merge_factor=merge, frozen=True, n_match=200, n_proc=a.n_proc,
              thr_mad=a.thr, disc_ds=a.disc_ds)
    if not R["defects"]:
        json.dump(dict(series=tag, thr=a.thr, n_candidates=0), open(os.path.join(a.out, "fullpath_null_summary.json"), "w"))
        print("no candidates; done", flush=True)
        return
    m = R2.analyse(R, a.out, tag)

    # ---- identical discovery path with the threshold removed
    E, valid = R["E"], R["valid"]
    sig = a.null_sigmas or R["meta"]["cfg"]["sigmas"]
    allc = find_candidates(E, sig, valid, thr_mad=-1e9, max_n=10 ** 6)
    dist_in = distance_transform_edt(valid)
    allc = [c for c in allc if dist_in[int(round(c["y"])), int(round(c["x"]))] >= 2.0 * c["sigma"]]
    allc = P.merge_candidates(allc, merge)
    allc = [refine_center(E[c["sigma"]], c) for c in allc]
    real = [c for c in allc if c["score"] >= a.thr]
    nulls = [c for c in allc if c["score"] < a.thr][:a.n_sites]
    chk = [(round(c["x"], 1), round(c["y"], 1)) for c in real]
    orig = [(round(c["x"], 1), round(c["y"], 1)) for c in R["cands"]]
    print("reproduced real candidates:", chk == orig, chk, orig, flush=True)
    if a.null_sigmas:  # scale-matched: real = top outputs at these scales; must contain D0/D1
        print("scale-matched path: real outputs", chk, flush=True)

    # ---- forced photometry of each null site with its own aperture, all frames
    G = P._G
    G["cands"] = list(R["cands"]) + nulls
    G["trk"] = [{} for _ in R["aligned"]]
    G["n_null"] = a.n_null_rand
    n0 = len(R["cands"])
    jobs = [(n0 + i, []) for i in range(len(nulls))]
    with mp.get_context("fork").Pool(a.n_proc) as pool:
        per = pool.map(P._spectra_job, jobs, chunksize=4)
    split = np.array(R["defects"][0]["split"])
    V = np.array([f["bias"] for f in per[0]["frames"]])
    Tn = {"rev": [], "rep2": []}
    nW = []
    for D in per:
        fr = D["frames"]
        st = site_stats(np.array([f["dI"] for f in fr], float), np.array([f["null_sd"] for f in fr], float), V, split)
        nW.append(st["nW"])
        if st["nW"]:
            for sp in Tn:
                if np.isfinite(st[f"T_{sp}"]):
                    Tn[sp].append(st[f"T_{sp}"])
    res = dict(disc_ds=a.disc_ds, series=tag, thr=a.thr, null_sigmas=sig, retrace_poses=bool(a.retrace_poses), n_null_rand=a.n_null_rand, n_sites=len(nulls), n_eligible=int(np.sum(np.array(nW) > 0)), sigma_counts={str(s): sum(c["sigma"] == s for c in nulls) for s in sig},
               score_range=[float(nulls[-1]["score"]), float(nulls[0]["score"])] if nulls else None,
               reproduced_real=chk == orig, defects=[])
    for sp in Tn:
        T = np.array(Tn[sp])
        res[f"T_{sp}_null_p95"] = float(np.percentile(T, 95)) if T.size else None
        res[f"T_{sp}_null_max"] = float(T.max()) if T.size else None
    for i, dm in enumerate(m["defects"]):
        d = dm["frozen_test"]["defect"]
        row = dict(id=dm["id"], T_rev=d["T_rev"], T_rep2=d["T_rep2"])
        for sp in Tn:
            T = np.array(Tn[sp])
            ok = d["nW"] > 0 and T.size and np.isfinite(d[f"T_{sp}"])
            row[f"p_T_{sp}"] = float((1 + (T >= d[f"T_{sp}"]).sum()) / (1 + T.size)) if ok else None
            row[f"p_T_{sp}_incl_selection"] = float((1 + (T >= d[f"T_{sp}"]).sum()) / (1 + len(nulls))) if ok else None
            row[f"n_null_ge_{sp}"] = int((T >= d[f"T_{sp}"]).sum()) if ok else None
        dm["frozen_test_fullpath_null"] = row
        res["defects"].append(row)
        print(row, flush=True)
    res["_T_rev"] = Tn["rev"]
    m["fullpath_null"] = {k: v for k, v in res.items() if not k.startswith("_")}
    with open(os.path.join(a.out, "metrics_round2.json"), "w") as f:
        json.dump({tag: R2.strip(m)}, f, indent=1, default=float)
    with open(os.path.join(a.out, "fullpath_null_summary.json"), "w") as f:
        json.dump({k: v for k, v in res.items() if not k.startswith("_")}, f, indent=1, default=float)
    with open(os.path.join(a.out, "fullpath_null_T.json"), "w") as f:
        json.dump(Tn, f)

    if not a.figures:
        print("done", flush=True)
        return
    # ---- figures: headline panel (c) uses the full-path null
    mf = copy.deepcopy(m)
    for i, dm in enumerate(mf["defects"]):
        R2._T_cache[(tag, i)] = Tn["rev"]
        dm["frozen_test"]["nulls"]["matched"]["p_T_rev"] = dm["frozen_test_fullpath_null"]["p_T_rev"]
    R2.fig_frozen(R, mf, a.out, tag)
    R2.fig_fg(mf, a.out, tag)
    R2.fig_headline(R, mf, a.out, tag)
    print("done", flush=True)


if __name__ == "__main__":
    main()
