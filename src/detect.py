"""Prior-free defect detection on drift-corrected stacks + per-frame Hungarian tracking."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from skimage.feature import peak_local_max

from register import line_level, robust_std


def nan_gauss(a, s):
    m = np.isfinite(a)
    num = gaussian_filter(np.where(m, a, 0.0), s)
    den = gaussian_filter(m.astype(float), s)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den < 0.3] = np.nan
    return out


def nan_line_level(a):
    return a - np.nanmedian(a, axis=1, keepdims=True)


def zmap(img, sigma):
    """Band-pass (DoG sigma, 3 sigma) anomaly map in units of robust frame noise."""
    a = nan_line_level(img)
    d = nan_gauss(a, sigma) - nan_gauss(a, 3 * sigma)
    d = nan_line_level(d)
    return d / robust_std(d)


def evidence_maps(aligned, sigmas, top_frac=0.2):
    """E_sigma(x) = mean of the top `top_frac` |z| values over frames (defects may be
    visible only in a few bias frames, so we do not average over all of them)."""
    out = {}
    for s in sigmas:
        Z = np.stack([np.abs(zmap(f, s)) for f in aligned])
        k = max(1, int(round(top_frac * len(aligned))))
        Zs = np.sort(np.where(np.isfinite(Z), Z, -np.inf), axis=0)[-k:]
        Zs[~np.isfinite(Zs)] = np.nan
        out[s] = np.nanmean(Zs, axis=0)
    return out


def find_candidates(E, sigmas, valid, thr_mad=6.0, max_n=10, border=4):
    """Local maxima of scale-normalised evidence; robust threshold."""
    best = None
    for s in sigmas:
        e = np.where(valid, E[s], np.nan)
        med, mad = np.nanmedian(e), robust_std(e)
        zz = (e - med) / mad
        pk = peak_local_max(np.nan_to_num(zz, nan=-1e9), min_distance=int(2 * s), threshold_abs=thr_mad,
                            exclude_border=border)
        for y, x in pk:
            c = dict(y=float(y), x=float(x), sigma=float(s), score=float(zz[y, x]))
            if best is None:
                best = []
            best.append(c)
    if not best:
        return []
    # non-max suppression across scales: keep highest score within 1.5*sigma_max
    best.sort(key=lambda c: -c["score"])
    keep = []
    for c in best:
        if all(np.hypot(c["y"] - k["y"], c["x"] - k["x"]) > 1.5 * max(c["sigma"], k["sigma"]) for k in keep):
            keep.append(c)
    return keep[:max_n]


def refine_center(E, c, win_factor=1.5):
    """Evidence-weighted centroid around the peak (sub-pixel)."""
    s = c["sigma"]
    r = int(win_factor * s)
    y0, x0 = int(c["y"]), int(c["x"])
    yy, xx = np.mgrid[max(0, y0 - r):min(E.shape[0], y0 + r + 1), max(0, x0 - r):min(E.shape[1], x0 + r + 1)]
    w = E[yy, xx]
    w = np.where(np.isfinite(w), w, 0)
    w = np.clip(w - np.nanpercentile(w, 50), 0, None)
    if w.sum() > 0:
        c["y"], c["x"] = float((w * yy).sum() / w.sum()), float((w * xx).sum() / w.sum())
    return c


def track(aligned, cands, z_thr=4.0, gate_factor=0.6, min_gate=5.0):
    """Per-frame detection + Hungarian assignment to global candidates.

    Returns per-frame list of dicts {cand_idx: (y, x, z_signed)} for matched candidates.
    """
    if not cands:
        return [dict() for _ in aligned]
    sig = np.array([c["sigma"] for c in cands])
    gy = np.array([c["y"] for c in cands])
    gx = np.array([c["x"] for c in cands])
    out = []
    for f in aligned:
        dets = []
        for s in np.unique(sig):
            z = zmap(f, s)
            az = np.nan_to_num(np.abs(z), nan=0)
            for y, x in peak_local_max(az, min_distance=int(max(2, s)), threshold_abs=z_thr):
                dets.append((y, x, z[y, x], s))
        res = {}
        if dets:
            D = np.array([(d[0], d[1]) for d in dets], float)
            cost = np.hypot(gy[:, None] - D[None, :, 0], gx[:, None] - D[None, :, 1])
            gate = np.maximum(min_gate, gate_factor * sig)[:, None]
            # disallow scale mismatch
            sm = np.array([d[3] for d in dets])[None, :] != sig[:, None]
            big = 1e6
            C = np.where((cost > gate) | sm, big, cost)
            r, c = linear_sum_assignment(C)
            for ri, ci in zip(r, c):
                if C[ri, ci] < big:
                    res[int(ri)] = (float(D[ci, 0]), float(D[ci, 1]), float(dets[ci][2]))
        out.append(res)
    return out


def evidence_from_z(zst, top_frac=0.2):
    out = {}
    for s, zs in zst.items():
        Z = np.abs(np.stack(zs))
        k = max(1, int(round(top_frac * len(zs))))
        Zs = np.sort(np.where(np.isfinite(Z), Z, -np.inf), axis=0)[-k:]
        Zs[~np.isfinite(Zs)] = np.nan
        with np.errstate(all="ignore"):
            out[s] = np.nanmean(Zs, axis=0)
    return out


def track_z(zst, cands, z_thr=4.0, gate_factor=0.6, min_gate=5.0):
    """Per-frame blob detection on (aligned) z-maps + Hungarian assignment to candidates."""
    n = len(next(iter(zst.values())))
    if not cands:
        return [dict() for _ in range(n)]
    sig = np.array([c["sigma"] for c in cands])
    gy = np.array([c["y"] for c in cands])
    gx = np.array([c["x"] for c in cands])
    out = []
    for k in range(n):
        dets = []
        for s in np.unique(sig):
            z = zst[s][k]
            az = np.nan_to_num(np.abs(z), nan=0)
            for y, x in peak_local_max(az, min_distance=int(max(2, s)), threshold_abs=z_thr):
                dets.append((y, x, z[y, x], s))
        res = {}
        if dets:
            D = np.array([(d[0], d[1]) for d in dets], float)
            cost = np.hypot(gy[:, None] - D[None, :, 0], gx[:, None] - D[None, :, 1])
            gate = np.maximum(min_gate, gate_factor * sig)[:, None]
            sm = np.array([d[3] for d in dets])[None, :] != sig[:, None]
            big = 1e6
            C = np.where((cost > gate) | sm, big, cost)
            r, c = linear_sum_assignment(C)
            for ri, ci in zip(r, c):
                if C[ri, ci] < big:
                    res[int(ri)] = (float(D[ci, 0]), float(D[ci, 1]), float(dets[ci][2]))
        out.append(res)
    return out
