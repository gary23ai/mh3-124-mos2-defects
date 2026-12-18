"""Retrace-assisted pose graph, reproduced verbatim from the independent challenger
implementation (challengers/1.24-replicate/src/graph.py, commit 4fe6bef) so that it can be
run on our semi-synthetic drift benchmark. Only the print statement was removed."""
import numpy as np
from scipy import ndimage as nd, fft
from scipy.signal.windows import tukey
from concurrent.futures import ThreadPoolExecutor


def level(a):
    return a - np.median(a, axis=1, keepdims=True)


def structure(s, auxiliary=False):
    maps = []
    for name in (('CurrentRetrace',) if auxiliary else ('ZSensorTrace', 'DeflectionTrace', 'HeightTrace')):
        a = level(s['channels'][name])
        a = level(nd.gaussian_filter(a, 1.6) - nd.gaussian_filter(a, 12))
        a = np.clip(a / (np.std(a) + 1e-30), -5, 5)
        w = tukey(len(a), .18)
        maps.append(fft.rfft2((a * w[:, None] * w).astype('f')))
    return np.array(maps)


def graph(scans, auxiliary=False):
    n = len(scans)
    m = n // 2
    with ThreadPoolExecutor(8) as pool:
        F = list(pool.map(lambda s: structure(s, auxiliary), scans))
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)
             if (i // m == j // m and (j - i <= 8 or j - i in (12, 16, 24, 32, 40, 48, 64)))
             or (i < m <= j and abs(i // 2 + (j - m) // 2 - (m // 2 - 1)) <= 2)]

    def match(pair):
        i, j = pair
        cross = F[j] * F[i].conj()
        corr = fft.irfft2(cross / (np.abs(cross) + 1e-18) ** .35)
        corr /= corr.std(axis=(1, 2), keepdims=True) + 1e-20
        c = np.fft.fftshift(corr.mean(0))
        if auxiliary:
            c = abs(c)
        h = len(c) // 2
        r = 32 if j - i <= 8 and i // m == j // m else 95
        r = min(r, h - 1)
        c = c[h - r:h + r + 1, h - r:h + r + 1]
        p = np.array(np.unravel_index(c.argmax(), c.shape))
        peak = c[tuple(p)]
        c[max(0, p[0] - 6):p[0] + 7, max(0, p[1] - 6):p[1] + 7] = -np.inf
        return [*(p - r), peak, peak - c.max()]

    with ThreadPoolExecutor(8) as pool:
        obs = np.array(list(pool.map(match, pairs)))
    i, j = np.array(pairs).T
    D = np.full((n, n, 2), np.nan)
    D[i, j] = obs[:, :2]
    D[j, i] = -obs[:, :2]
    err = np.linalg.norm(D[i] - D[j] - obs[:, None, :2], axis=2)
    votes = (err <= 4).sum(1)
    weight = np.clip((obs[:, 2] - 3) / 6, 0, 1) * np.clip(obs[:, 3] / 2, 0, 1)
    weight *= np.clip((votes - 1) / 4, 0, 1)
    A = np.eye(n)[j] - np.eye(n)[i]
    prior = np.zeros((n, n))
    for block in (np.eye(n)[:m], np.eye(n)[m:]):
        for k, sigma in [(1, 4), (2, 1.6)]:
            B = np.diff(block, n=k, axis=0)
            prior += B.T @ B / sigma ** 2
    prior[0, 0] += 1e6
    prior[m, m] += 1 / 100 ** 2
    w = weight.copy()
    for _ in range(10):
        H = A.T * w
        cov = np.linalg.inv(H @ A + prior)
        x = cov @ H @ obs[:, :2]
        residual = np.linalg.norm(A @ x - obs[:, :2], axis=1)
        w = weight / (1 + (residual / 3) ** 2)
    return x, cov, np.column_stack((i, j, obs, votes, w, residual))
