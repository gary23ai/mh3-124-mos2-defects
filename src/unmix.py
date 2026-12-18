"""v2: unsupervised spectral unmixing of the drift-corrected (x, y, V) current cube.

Each pixel carries a local-contrast spectrum c(V) = I(x,y,V) - row-median(V) (row
median removes scan-line current jumps and the laterally uniform surface I-V),
normalised per bias by the frame noise so that every bias weighs equally.
* PCA -> GMM (BIC-selected number of classes) gives class maps without labels.
* NMF on the non-negative raw |I| cube gives additive "spectral endmembers".
Validation: fit on repeat-scan A, predict on repeat-scan B -> adjusted Rand index
(ARI) between the two class maps; control = ARI after spatially permuting B.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import NMF, PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture


def _robust_std(x):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) + 1e-30


def build_cubes(aligned, scans, dataset, smooth=2.0):
    """Return biases, cube_A, cube_B (repeat 1/2) of contrast z-units, raw cube, common mask."""
    V = np.array([s["bias"] for s in scans])
    ds = np.array([s["dataset"] for s in scans])
    biases = np.unique(np.round(V[ds == dataset], 2))
    common = np.all([np.isfinite(aligned[k]) for k in np.where(ds == dataset)[0]], axis=0)
    A, B, RAW = [], [], []
    for b in biases:
        ks = np.where((ds == dataset) & (np.abs(V - b) < 1e-6))[0]
        reps = []
        for k in ks[:2]:
            im = np.where(common, aligned[k], np.nan)
            raw = np.where(common, im, np.nanmedian(im))
            c = im - np.nanmedian(im, axis=1, keepdims=True)
            c = np.where(common, c, 0.0)
            c = gaussian_filter(c, smooth)
            c = c / _robust_std(c[common])
            reps.append((c, gaussian_filter(raw, smooth)))
        if len(reps) == 1:
            reps.append(reps[0])
        A.append(reps[0][0])
        B.append(reps[1][0])
        RAW.append(0.5 * (reps[0][1] + reps[1][1]))
    return biases, np.stack(A), np.stack(B), np.stack(RAW), common


def unmix(biases, A, B, RAW, common, n_pca=6, k_range=(2, 3, 4, 5, 6), n_nmf=3, seed=0, subsample=4):
    m = common.copy()
    sub = np.zeros_like(m)
    sub[::subsample, ::subsample] = True  # neighbouring pixels are correlated (smoothing): fit on a lattice
    XA = A[:, m].T
    XB = B[:, m].T
    fit = (sub & m)[m]
    pca = PCA(n_components=n_pca, random_state=seed).fit(XA[fit])
    SA, SB = pca.transform(XA), pca.transform(XB)
    bics = {}
    models = {}
    for k in k_range:
        g = GaussianMixture(k, covariance_type="full", random_state=seed, n_init=3).fit(SA[fit])
        bics[k] = float(g.bic(SA[fit]))
        models[k] = g
    kbest = min(bics, key=bics.get)
    g = models[kbest]
    lab_A = g.predict(SA)
    lab_B = g.predict(SB)
    ari = float(adjusted_rand_score(lab_A[fit], lab_B[fit]))
    rng = np.random.default_rng(seed)
    ari_ctrl = float(adjusted_rand_score(lab_A[fit], rng.permutation(lab_B[fit])))
    # class mean spectra from each repeat (spread between repeats = uncertainty)
    raw_px = RAW[:, m].T
    classes = []
    for c in range(kbest):
        ia, ib = lab_A == c, lab_B == c
        classes.append(dict(
            cls=int(c), frac=float(ia.mean()),
            contrast_A=XA[ia].mean(0).tolist() if ia.any() else None,
            contrast_B=XB[ib].mean(0).tolist() if ib.any() else None,
            I_mean=raw_px[ia].mean(0).tolist() if ia.any() else None,
            I_sd=raw_px[ia].std(0).tolist() if ia.any() else None))
    # order classes: largest = "matrix" first
    order = np.argsort([-c["frac"] for c in classes])
    remap = {int(o): i for i, o in enumerate(order)}
    classes = [dict(classes[o], cls=i) for i, o in enumerate(order)]
    labmap = np.full(common.shape, -1)
    labmap[m] = [remap[int(v)] for v in lab_A]
    labmap_B = np.full(common.shape, -1)
    labmap_B[m] = [remap[int(v)] for v in lab_B]
    # NMF on non-negative |I - I(0V)| cube
    i0 = int(np.argmin(np.abs(biases)))
    Xn = np.abs(raw_px - raw_px[:, [i0]])
    scale = Xn.max(0) + 1e-30
    nmf = NMF(n_components=n_nmf, init="nndsvda", random_state=seed, max_iter=800)
    W = nmf.fit_transform(Xn[fit] / scale)
    Wall = nmf.transform(Xn / scale)
    nmf_maps = np.zeros((n_nmf,) + common.shape)
    for j in range(n_nmf):
        nmf_maps[j][m] = Wall[:, j]
    return dict(biases=biases.tolist(), k=kbest, bic=bics, ari_repeat=ari, ari_control=ari_ctrl,
                pca_explained=pca.explained_variance_ratio_.tolist(), classes=classes,
                labmap=labmap, labmap_B=labmap_B, nmf_H=(nmf.components_ * scale).tolist(), nmf_maps=nmf_maps,
                nmf_recon_err=float(nmf.reconstruction_err_))
