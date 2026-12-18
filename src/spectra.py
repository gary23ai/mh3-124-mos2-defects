"""Per-defect I-V / dI/dV extraction with row-matched local background and a
null (random-background-patch) significance test."""
import numpy as np
from scipy.signal import savgol_coeffs


_MASK_CACHE = {}


def disk_masks(shape, y, x, r_in, r_bg0, r_bg1):
    key = (shape, round(float(y), 2), round(float(x), 2), r_in, r_bg0, r_bg1)
    m = _MASK_CACHE.get(key)
    if m is None:
        yy, xx = np.mgrid[:shape[0], :shape[1]]
        d = np.hypot(yy - y, xx - x)
        m = (d <= r_in, (d >= r_bg0) & (d <= r_bg1))
        if len(_MASK_CACHE) < 20000:
            _MASK_CACHE[key] = m
    return m[0].copy(), m[1].copy()


def contrast(img, y, x, r_in, r_bg0, r_bg1, exclude=None, return_rows=False):
    """Return (I_defect, I_background, dI) for one frame.

    Background is *row-matched*: for every scan line crossing the defect disk we
    take the median of the annulus pixels on the same line. This cancels the
    line-to-line current jumps (tip instabilities) that dominate cAFM noise.
    """
    R = int(np.ceil(r_bg1)) + 1
    y0, y1 = max(0, int(y) - R), min(img.shape[0], int(y) + R + 1)
    x0, x1 = max(0, int(x) - R), min(img.shape[1], int(x) + R + 1)
    img = img[y0:y1, x0:x1]
    din, dbg = disk_masks(img.shape, y - y0, x - x0, r_in, r_bg0, r_bg1)
    fin = np.isfinite(img)
    din &= fin
    dbg &= fin
    if exclude is not None:
        dbg &= ~exclude[y0:y1, x0:x1]
    if din.sum() < 5 or dbg.sum() < 10:
        return (np.nan, np.nan, np.nan, None) if return_rows else (np.nan, np.nan, np.nan)
    rows = np.where(din.any(1))[0]
    di, idef, ibg, wts = [], [], [], []
    for r in rows:
        b = img[r, dbg[r]]
        if b.size < 3:
            continue
        a = img[r, din[r]]
        bm = np.median(b)
        di.append(a.mean() - bm)
        idef.append(a.mean())
        ibg.append(bm)
        wts.append(a.size)
    if not wts:
        return (np.nan, np.nan, np.nan, None) if return_rows else (np.nan, np.nan, np.nan)
    w = np.array(wts, float)
    out = (float(np.average(idef, weights=w)), float(np.average(ibg, weights=w)),
           float(np.average(di, weights=w)))
    if return_rows:
        return out + ((np.array(di), w),)
    return out


def null_patches(valid, defects_mask, r_in, r_bg1, n=40, rng=None, min_sep=1.0):
    """Random disk centres whose disk+annulus lies in valid area and avoids defects."""
    rng = np.random.default_rng(0) if rng is None else rng
    H, W = valid.shape
    yy, xx = np.mgrid[:H, :W]
    pts = []
    for _ in range(max(4000, 100 * n)):
        y, x = rng.uniform(0, H), rng.uniform(0, W)
        d = np.hypot(yy - y, xx - x)
        inner = d <= r_in
        if not valid[inner].all() or defects_mask[d <= r_in * 1.5].any():
            continue
        if valid[d <= r_bg1].mean() < 0.6:
            continue
        if all(np.hypot(y - p[0], x - p[1]) > min_sep * r_in for p in pts):
            pts.append((y, x))
        if len(pts) >= n:
            break
    return pts


def sg_derivative(V, I, window=5, order=2):
    """Savitzky-Golay dI/dV on a uniform bias grid, edge-aware: interior points use the centred
    window; the first/last window//2 points use the polynomial fitted to the first/last window
    (scipy mode='interp'), so the bias edges (+-2 V, where e.g. the charging ring lives) are kept.
    NaN gaps are handled per finite run (runs shorter than `window` fall back to np.gradient)."""
    from scipy.signal import savgol_filter
    V = np.asarray(V, float)
    I = np.asarray(I, float)
    out = np.full_like(I, np.nan)
    if len(V) < 2:
        return out
    h = np.median(np.diff(V))
    fin = np.isfinite(I)
    i = 0
    while i < len(I):
        if not fin[i]:
            i += 1
            continue
        j = i
        while j < len(I) and fin[j]:
            j += 1
        seg = I[i:j]
        if len(seg) >= window:
            out[i:j] = savgol_filter(seg, window, order, deriv=1, delta=h, mode="interp")
        elif len(seg) >= 2:
            out[i:j] = np.gradient(seg, h)
        i = j
    return out
