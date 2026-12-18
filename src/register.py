"""Drift correction for bias-series cAFM current maps.

Problem: defect contrast changes sign with bias and vanishes completely in some
frames, so chaining consecutive phase correlations breaks (one featureless frame
destroys the chain). We instead:

1. pre-process each frame into a band-passed, line-levelled, unit-variance map;
2. compute *sign-agnostic* normalised cross-correlation (NCC) between every pair
   of frames within a window of K frames in acquisition order; each pair gives a
   shift d_ij and a confidence (peak-to-sidelobe ratio, PSR);
3. solve a global weighted least-squares "pose graph" for every frame position
   p_k with a temporal smoothness prior (drift is a slow physical process:
   thermal/piezo creep), using IRLS (Huber) to reject wrong pair matches.

Frames with no usable contrast get their position from the smoothness prior
(interpolation in time), and their uncertainty is reported as large.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

try:  # optional GPU path for the O(N*K) FFT correlations
    import torch
    _DEV = "cuda" if torch.cuda.is_available() else None
except Exception:  # noqa: BLE001
    torch, _DEV = None, None


def line_level(img):
    """Remove per-scan-line offsets (median of each row), standard SPM line flattening."""
    return img - np.median(img, axis=1, keepdims=True)


def robust_std(x):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) + 1e-30


def prep(img, sigma_lo=2.0, sigma_hi=20.0):
    """Band-pass (DoG) + line levelling + robust normalisation."""
    a = line_level(img)
    a = gaussian_filter(a, sigma_lo) - gaussian_filter(a, sigma_hi)
    a = line_level(a)
    return a / robust_std(a)


def _tukey2d(n, alpha=0.3):
    from scipy.signal.windows import tukey
    w = tukey(n, alpha)
    return np.outer(w, w)


def _xcorr(a, b, N):
    if torch is not None and _DEV:
        ta = torch.as_tensor(a, device=_DEV)
        tb = torch.as_tensor(b, device=_DEV)
        c = torch.fft.irfft2(torch.fft.rfft2(tb, s=(N, N)) * torch.conj(torch.fft.rfft2(ta, s=(N, N))), s=(N, N))
        return c.cpu().numpy()
    return np.fft.irfft2(np.fft.rfft2(b, s=(N, N)) * np.conj(np.fft.rfft2(a, s=(N, N))), s=(N, N))


def ncc_shift(a, b, max_shift=60, win=None):
    """Shift s=(dy,dx) such that b(x) ~ +/- a(x - s). Returns s, signed peak, psr.

    Sign-agnostic: contrast can invert between biases, so we look for the largest
    |correlation| and report its sign.
    """
    n = a.shape[0]
    if win is None:
        win = _tukey2d(n)
    h = n // 2
    bn = np.roll(b, (h, h), axis=(0, 1))  # null: content moved far outside the search window
    bn = (bn - bn.mean()) * win
    a = (a - a.mean()) * win
    b = (b - b.mean()) * win
    N = 2 * n
    norm = np.sqrt((a ** 2).sum() * (b ** 2).sum()) + 1e-30
    c = np.fft.fftshift(_xcorr(a, b, N)) / norm
    ctr = n
    sub = c[ctr - max_shift:ctr + max_shift + 1, ctr - max_shift:ctr + max_shift + 1]
    cn = np.fft.fftshift(_xcorr(a, bn, N)) / (np.sqrt((a ** 2).sum() * (bn ** 2).sum()) + 1e-30)
    null = float(np.abs(cn[ctr - max_shift:ctr + max_shift + 1, ctr - max_shift:ctr + max_shift + 1]).max())
    k = np.unravel_index(np.argmax(np.abs(sub)), sub.shape)
    peak = sub[k]
    # sub-pixel parabolic refinement on |c|
    s = []
    for ax in range(2):
        idx = list(k)
        vals = []
        for d in (-1, 0, 1):
            idx2 = idx.copy()
            idx2[ax] = np.clip(idx[ax] + d, 0, sub.shape[ax] - 1)
            vals.append(abs(sub[tuple(idx2)]))
        den = vals[0] - 2 * vals[1] + vals[2]
        off = 0.5 * (vals[0] - vals[2]) / den if abs(den) > 1e-12 else 0.0
        s.append(k[ax] - max_shift + np.clip(off, -0.5, 0.5))
    # peak-to-sidelobe ratio: exclude 5px around peak
    mask = np.ones_like(sub, bool)
    mask[max(k[0] - 5, 0):k[0] + 6, max(k[1] - 5, 0):k[1] + 6] = False
    side = np.abs(sub[mask])
    psr = (abs(peak) - side.mean()) / (side.std() + 1e-12)
    return np.array(s), float(peak), float(psr), abs(float(peak)) / (null + 1e-12)


def pairwise(preps, K=6, max_shift=60, base_shift=10, px_per_frame=3.0, extra_pairs=()):
    """All pairs within K frames. Search radius grows with frame gap (max drift speed prior)."""
    n = len(preps)
    win = _tukey2d(preps[0].shape[0])
    pairs = []
    todo = [(i, j) for i in range(n) for j in range(i + 1, min(n, i + K + 1))] + list(extra_pairs)
    for i, j in todo:
        ms = int(min(max_shift, base_shift + px_per_frame * abs(j - i)))
        s, pk, psr, conf = ncc_shift(preps[i], preps[j], ms, win)
        pairs.append(dict(i=i, j=j, dy=s[0], dx=s[1], peak=pk, psr=psr, conf=conf))
    return pairs


def solve_positions(n, pairs, t=None, conf_min=2.0, lam=1.0, n_iter=10, huber=2.5, sigma_pair=3.0):
    """Robust weighted least squares ("pose graph") for frame positions p_k, p_0 := 0.

    Measurements: p_j - p_i = d_ij, noise sigma_pair / sqrt(min(conf-1, 3)) px, only
      pairs with conf >= conf_min (NCC peak >= conf_min x null peak).
    Prior: random-walk drift, p_{k+1} - p_k ~ N(0, lam^2 * dt/dt_med) px  (lam = typical
      drift per frame; chosen by cross-validation). In frames without usable contrast the
      solution therefore stays put instead of wandering, and its uncertainty grows ~sqrt(gap).
    IRLS with Huber weights (threshold `huber` in sigma units) rejects wrong matches.
    Returns positions (n,2), per-frame 1-sigma (px), pair residuals (px), robust weights, support.
    """
    if t is None:
        t = np.arange(n, dtype=float)
    t = np.asarray(t, float)
    good = [p for p in pairs if p["conf"] >= conf_min]
    n_pair = len(good)
    A_pair = np.zeros((n_pair, n))
    b_pair = np.zeros((n_pair, 2))
    w_pair = np.zeros(n_pair)
    for q, p in enumerate(good):
        A_pair[q, p["j"]] += 1
        A_pair[q, p["i"]] -= 1
        b_pair[q] = [p["dy"], p["dx"]]
        w_pair[q] = np.sqrt(min(p["conf"] - 1.0, 3.0)) / p.get("sigma", sigma_pair)
    h = np.diff(t)
    hm = np.median(h) if len(h) else 1.0
    A_v = np.zeros((n - 1, n))
    for k in range(n - 1):
        s = lam * np.sqrt(max(h[k], 1e-3) / hm)
        A_v[k, k], A_v[k, k + 1] = -1 / s, 1 / s
    anchor = np.zeros((1, n))
    anchor[0, 0] = 1e3
    rob = np.ones(n_pair)
    for _ in range(n_iter):
        W = w_pair * np.sqrt(rob)
        A = np.vstack([A_pair * W[:, None], A_v, anchor])
        b = np.vstack([b_pair * W[:, None], np.zeros((n - 1, 2)), np.zeros((1, 2))])
        P, *_ = np.linalg.lstsq(A, b, rcond=None)
        res = np.linalg.norm(A_pair @ P - b_pair, axis=1)
        z = res * w_pair
        rob = np.where(z <= huber, 1.0, huber / np.maximum(z, 1e-9))
    W = w_pair * np.sqrt(rob)
    A = np.vstack([A_pair * W[:, None], A_v, anchor])
    cov = np.linalg.pinv(A.T @ A)
    sig = np.sqrt(np.clip(np.diag(cov), 0, None))
    support = np.zeros(n, int)
    for p in good:
        support[p["i"]] += 1
        support[p["j"]] += 1
    return P, sig, res, rob, support


def apply_shift(img, s, order=1):
    from scipy.ndimage import shift as ndshift
    return ndshift(img, -np.asarray(s), order=order, mode="constant", cval=np.nan)


def cv_lambda(n, pairs, t, lams=(0.25, 0.5, 1.0, 2.0, 4.0), conf_min=2.0, folds=5, seed=0, **kw):
    """Choose the smoothness weight by K-fold cross-validation over confident pairs:
    hold out pairs, solve, measure |p_j - p_i - d_ij| on held-out pairs (px)."""
    rng = np.random.default_rng(seed)
    good = [p for p in pairs if p["conf"] >= conf_min]
    idx = rng.permutation(len(good))
    out = {}
    for lam in lams:
        errs = []
        for f in range(folds):
            te = set(idx[f::folds].tolist())
            train = [p for k, p in enumerate(good) if k not in te]
            P, *_ = solve_positions(n, train, t=t, conf_min=conf_min, lam=lam, **kw)
            for k in te:
                p = good[k]
                errs.append(np.hypot(*(P[p["j"]] - P[p["i"]] - [p["dy"], p["dx"]])))
        out[float(lam)] = float(np.median(errs)) if errs else np.nan
    best = min(out, key=lambda k: out[k])
    return best, out


def estimate_drift(imgs, t, prep_scales=(3.0, 30.0), K=6, max_shift=60, px_per_frame=3.0,
                   conf_min=2.0, huber=2.5, lam=None, extra_pairs=()):
    P = [prep(im, *prep_scales) for im in imgs]
    pairs = pairwise(P, K=K, max_shift=max_shift, px_per_frame=px_per_frame, extra_pairs=extra_pairs)
    n = len(P)
    cv = None
    if lam is None:
        lam, cv = cv_lambda(n, pairs, t, conf_min=conf_min, huber=huber)
    pos, sig, res, rob, support = solve_positions(n, pairs, t=t, conf_min=conf_min, lam=lam, huber=huber)
    chain = np.zeros_like(pos)
    for p in pairs:
        if p["j"] == p["i"] + 1:
            chain[p["j"]] = chain[p["i"]] + [p["dy"], p["dx"]]
    return dict(pos=pos, sig=sig, support=support, pairs=pairs, lam=lam, cv=cv, chain=chain)


def same_bias_links(V, sweep_id, vmin=0.8):
    """Cross-sweep links: frames at the same |V| >= vmin bias in *different* sweeps carry the
    same (strong) contrast, so they can be matched directly although they are far apart in
    time. They close the loop across the featureless mid-gap stretch."""
    out = []
    n = len(V)
    for i in range(n):
        for j in range(i + 1, n):
            if sweep_id[i] != sweep_id[j] and abs(V[i] - V[j]) < 1e-6 and abs(V[i]) >= vmin:
                out.append((i, j))
    return out


def lattice_pairs(imgs, scan_dir, lattice_px=8.1, gaps=(2, 4), band=(1.0, 3.0), conf_min=2.0):
    """Atomic-lattice 'ruler' for atomically resolved frames (10 nm scans, a = 0.316 nm ~ 8 px).

    The lattice is present at every bias, including mid-gap frames where the defect is
    invisible. Between frames with the SAME slow-scan direction (down/up scans have a
    hysteresis offset) drift over 2-4 frames is < a/2, so the lattice correlation peak inside a
    radius of a/2 around zero is unambiguous and sub-pixel precise. These pairs are added to the
    pose graph with a small sigma; the coarse (defect-contrast) pairs fix the lattice-period
    ambiguity between down and up scans.
    """
    P = []
    for im in imgs:
        a = line_level(im)
        a = gaussian_filter(a, band[0]) - gaussian_filter(a, band[1])
        a = line_level(a)
        P.append(a / robust_std(a))
    n = len(P)
    win = _tukey2d(P[0].shape[0])
    R = int(np.floor(lattice_px / 2))
    out = []
    for i in range(n):
        for g in gaps:
            j = i + g
            if j >= n or scan_dir[i] != scan_dir[j]:
                continue
            s, pk, psr, conf = ncc_shift(P[i], P[j], R, win)
            if np.hypot(*s) > lattice_px / 2:
                continue
            out.append(dict(i=i, j=j, dy=s[0], dx=s[1], peak=pk, psr=psr, conf=conf, sigma=0.5, kind="lattice"))
    return out


def estimate_drift_lattice(imgs, t, scan_dir, extra_pairs=(), lam=None, **kw):
    """Coarse pose graph + lattice-ruler pairs, solved jointly."""
    base = estimate_drift(imgs, t, extra_pairs=extra_pairs, lam=lam, **kw)
    lp = lattice_pairs(imgs, scan_dir)
    pairs = base["pairs"] + lp
    n = len(imgs)
    lam2 = base["lam"]
    pos, sig, res, rob, support = solve_positions(n, pairs, t=t, lam=lam2)
    good_lat = [p for p in lp if p["conf"] >= 2.0]
    return dict(base, pos=pos, sig=sig, support=support, pairs=pairs, n_lattice_pairs=len(lp),
                n_lattice_good=len(good_lat),
                lattice_conf_median=float(np.median([p["conf"] for p in lp])) if lp else None)
