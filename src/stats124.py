"""Round-2 statistics for 1.24 (all inputs are the per-frame forced-photometry rows).

frozen_test      : discovery on descending-sweep scan 1 ONLY -> sign windows W; test on the
                   held-out ascending sweep ("rev") and on descending scan 2 ("rep2").
                   Matched nulls = strongest discovery-evidence maxima away from defects, pushed
                   through the IDENTICAL window selection and test -> empirical p-values.
injection_curve  : decision-level recovery / false-positive rate vs injected contrast.
fit_f_plus_g     : contrast_k = f(V_k) + g(t_k) over both sweeps (F-test for g).
gp_didv          : GP regression of I(V) per sweep, posterior-sample dI/dV with 95 % band.
"""
import numpy as np
from scipy import stats as sst


def _arr(frames, key, j=None):
    if j is None:
        return np.array([f[key] for f in frames], float)
    return np.array([f[key][j] for f in frames], float)


def site_stats(vals, null_sd, V, split, z_disc_thr=3.0, z_rep_thr=3.0):
    """vals: per-frame contrast at one site. Returns windows + held-out test statistics."""
    biases = np.unique(np.round(V, 2))
    W, sgn = [], []
    zt = {"rev": [], "rep2": []}
    for b in biases:
        m = np.abs(V - b) < 1e-6
        d = np.where(m & (split == "disc"))[0]
        if len(d) != 1 or not (np.isfinite(vals[d[0]]) and np.isfinite(null_sd[d[0]]) and null_sd[d[0]] > 0):
            continue
        zd = vals[d[0]] / null_sd[d[0]]
        if abs(zd) < z_disc_thr:
            continue
        W.append(float(b))
        sgn.append(np.sign(zd))
        for sp in ("rev", "rep2"):
            k = np.where(m & (split == sp))[0]
            ok = k[np.isfinite(vals[k]) & np.isfinite(null_sd[k]) & (null_sd[k] > 0)]
            if len(ok) == 0:
                zt[sp].append(np.nan)
                continue
            se = np.sqrt(np.mean(null_sd[ok] ** 2) / len(ok))
            zt[sp].append(float(np.mean(vals[ok]) / se))
    out = dict(W=W, sign=[float(s) for s in sgn], nW=len(W))
    for sp in ("rev", "rep2"):
        z = np.array(zt[sp], float)
        s = np.array(sgn, float)
        okz = np.isfinite(z)
        sz = s[okz] * z[okz]
        out[f"T_{sp}"] = float(np.mean(sz)) if okz.any() else np.nan
        out[f"K_{sp}"] = int((sz >= z_rep_thr).sum())
        out[f"n_tested_{sp}"] = int(okz.sum())
        out[f"z_{sp}"] = [float(v) for v in z]
        out[f"replicated_V_{sp}"] = [W[i] for i in np.where(okz)[0] if s[i] * z[i] >= z_rep_thr]
    return out


def frozen_test(D, n_boot=2000, seed=0):
    fr = D["frames"]
    V = _arr(fr, "bias")
    split = np.array(D["split"])
    sd = _arr(fr, "null_sd")
    res = dict(defect=site_stats(_arr(fr, "dI"), sd, V, split))
    rng = np.random.default_rng(seed)
    fams = {}
    for fam, key, n in (("matched", "match_dI", D.get("n_match", 0)), ("random", "null_dI", D["n_null"])):
        Ts, Ks, nW = {"rev": [], "rep2": []}, {"rev": [], "rep2": []}, []
        for j in range(n):
            st = site_stats(_arr(fr, key, j), sd, V, split)
            nW.append(st["nW"])
            if st["nW"] == 0:
                continue
            for sp in ("rev", "rep2"):
                if np.isfinite(st[f"T_{sp}"]):
                    Ts[sp].append(st[f"T_{sp}"])
                    Ks[sp].append(st[f"K_{sp}"])
        f = dict(n_sites=n, n_eligible=int(np.sum(np.array(nW) > 0)), nW_mean=float(np.mean(nW)) if nW else np.nan)
        d = res["defect"]
        for sp in ("rev", "rep2"):
            T = np.array(Ts[sp])
            K = np.array(Ks[sp])
            f[f"T_{sp}_null_mean"] = float(T.mean()) if T.size else np.nan
            f[f"T_{sp}_null_p95"] = float(np.percentile(T, 95)) if T.size else np.nan
            f[f"K_{sp}_null_mean"] = float(K.mean()) if K.size else np.nan
            if d["nW"] > 0 and T.size and np.isfinite(d[f"T_{sp}"]):
                f[f"p_T_{sp}"] = float((1 + (T >= d[f"T_{sp}"]).sum()) / (1 + T.size))
                f[f"p_K_{sp}"] = float((1 + (K >= d[f"K_{sp}"]).sum()) / (1 + K.size))
                # selection-inclusive: a null site that yields no discovery window makes no claim
                f[f"p_T_{sp}_incl_selection"] = float((1 + (T >= d[f"T_{sp}"]).sum()) / (1 + n))
            else:
                f[f"p_T_{sp}"] = None
                f[f"p_K_{sp}"] = None
                f[f"p_T_{sp}_incl_selection"] = None
            f[f"_T_{sp}"] = T.tolist()
        fams[fam] = f
    res["nulls"] = fams
    d = res["defect"]
    for sp in ("rev", "rep2"):
        z = np.array(d[f"z_{sp}"], float) * np.array(d["sign"], float)
        z = z[np.isfinite(z)]
        if z.size:
            bs = [np.mean(rng.choice(z, z.size)) for _ in range(n_boot)]
            d[f"T_{sp}_CI95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return res


def injection_curve(D, amps=(0, 1, 2, 3, 4, 6, 8), win=5, n_sites=None, seed=1, alpha=0.05):
    """Inject contrast a * null_sd (one sign, `win` consecutive biases, ALL frames) at matched
    null sites, then run the identical frozen test. Recovery = injected window found in
    discovery AND held-out ascending-sweep T exceeds the null 95th percentile."""
    fr = D["frames"]
    V = _arr(fr, "bias")
    split = np.array(D["split"])
    sd = _arr(fr, "null_sd")
    biases = np.unique(np.round(V, 2))
    rng = np.random.default_rng(seed)
    n = D.get("n_match", 0) if n_sites is None else min(n_sites, D.get("n_match", 0))
    base = frozen_test(D, n_boot=10)
    Tn = np.array(base["nulls"]["matched"]["_T_rev"])
    thr = np.percentile(Tn, 100 * (1 - alpha)) if Tn.size else np.inf
    out = []
    for a in amps:
        rec, fp_any, inwin = 0, 0, 0
        for j in range(n):
            vals = _arr(fr, "match_dI", j).copy()
            i0 = rng.integers(0, len(biases) - win)
            wb = biases[i0:i0 + win]
            sg = rng.choice([-1, 1])
            inj = np.isin(np.round(V, 2), np.round(wb, 2))
            vals[inj] += sg * a * sd[inj]
            st = site_stats(vals, sd, V, split)
            found = [w for w in st["W"] if np.any(np.abs(wb - w) < 1e-6)]
            inwin += len(found) > 0
            if len(found) > 0 and np.isfinite(st["T_rev"]) and st["T_rev"] > thr:
                rec += 1
            if st["nW"] > 0 and np.isfinite(st["T_rev"]) and st["T_rev"] > thr:
                fp_any += 1
        out.append(dict(amp_null_sd=float(a), n_sites=int(n), discovery_hit_rate=inwin / max(n, 1),
                        recovery_rate=rec / max(n, 1), any_claim_rate=fp_any / max(n, 1)))
    return dict(threshold_T=float(thr), curve=out, window=win)


def _spline_basis(t, n_knots=6):
    t = (t - t.min()) / (np.ptp(t) + 1e-12)
    cols = [t, t ** 2, t ** 3]
    for k in np.linspace(0, 1, n_knots + 2)[1:-1]:
        cols.append(np.clip(t - k, 0, None) ** 3)
    B = np.stack(cols, 1)
    return B - B.mean(0)


def fit_f_plus_g(V, t, y, n_knots=6):
    """y = f(V) (free value per bias) + g(t) (cubic spline, mean zero). Returns F-test of g."""
    ok = np.isfinite(y)
    V, t, y = V[ok], t[ok], y[ok]
    biases = np.unique(np.round(V, 2))
    X0 = (np.round(V, 2)[:, None] == biases[None]).astype(float)
    G = _spline_basis(t, n_knots)
    X1 = np.hstack([X0, G])
    b0, *_ = np.linalg.lstsq(X0, y, rcond=None)
    b1, *_ = np.linalg.lstsq(X1, y, rcond=None)
    r0 = np.sum((y - X0 @ b0) ** 2)
    r1 = np.sum((y - X1 @ b1) ** 2)
    p0, p1 = np.linalg.matrix_rank(X0), np.linalg.matrix_rank(X1)
    dfn, dfd = p1 - p0, len(y) - p1
    F = ((r0 - r1) / max(dfn, 1)) / (r1 / max(dfd, 1)) if dfd > 0 and r1 > 0 else np.nan
    p = float(sst.f.sf(F, dfn, dfd)) if np.isfinite(F) else np.nan
    g = G @ b1[len(biases):]
    order = np.argsort(t)
    return dict(F=float(F), p=p, dfn=int(dfn), dfd=int(dfd), g_range=float(np.ptp(g)),
                resid_sd=float(np.sqrt(r1 / max(dfd, 1))), R2_g_over_f=float(1 - r1 / r0) if r0 > 0 else np.nan,
                t=t[order].tolist(), g=g[order].tolist(), f_bias=biases.tolist(), f=b1[:len(biases)].tolist())


def gp_didv(V, I, grid=None, n_samp=300, seed=0):
    """GP (RBF + white) on I(V); dI/dV from posterior samples -> mean and 95 % band, edges included."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
    ok = np.isfinite(I)
    X, y = V[ok][:, None], I[ok]
    if grid is None:
        grid = np.round(np.arange(V.min(), V.max() + 1e-9, 0.02), 3)
    sc = np.std(y) + 1e-30
    k = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(0.3, (0.08, 3.0)) + WhiteKernel(1e-2, (1e-6, 1.0))
    gp = GaussianProcessRegressor(k, normalize_y=True, random_state=seed, n_restarts_optimizer=2)
    gp.fit(X, y / sc)
    gp.kernel_ = gp.kernel_.k1  # latent f only: drop white noise from test-point covariance
    S = gp.sample_y(grid[:, None], n_samp, random_state=seed) * sc
    dS = np.gradient(S, grid, axis=0)
    mu, _ = gp.predict(grid[:, None], return_std=True)
    return dict(V=grid.tolist(), I_mean=(mu * sc).tolist(),
                dIdV_mean=dS.mean(1).tolist(), dIdV_lo=np.percentile(dS, 2.5, 1).tolist(),
                dIdV_hi=np.percentile(dS, 97.5, 1).tolist(), kernel=str(gp.kernel_))
