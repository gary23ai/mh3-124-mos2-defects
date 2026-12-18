"""Two-probe calibration on the release's whole-site out-of-fold probabilities."""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "extension/evidence/sensitivity/oof.csv"


def calibrate(probabilities, observed, outcomes):
    """Solve the 1-D convex penalized log-loss by bisection on its derivative."""
    p = np.clip(probabilities, 0.005, 0.995)
    logits = np.log(p / (1 - p))
    lo, hi = -4.0, 4.0
    for _ in range(45):
        u = (lo + hi) / 2
        fitted = 1 / (1 + np.exp(-logits[observed] - u))
        if (fitted - outcomes).sum() + u / 1.35**2 > 0:
            hi = u
        else:
            lo = u
    return 1 / (1 + np.exp(-logits - (lo + hi)/2))


def run(seed, data):
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(128):
        eligible = np.sort(rng.choice(41, 21, replace=False))
        test = np.setdiff1d(np.arange(41), eligible)
        fold_scores = []
        for site in np.unique(data["site"]):
            fold = data[data["site"] == site]
            assert len(fold) == 41 and np.all(np.diff(fold["bias"]) > 0)
            p, y = fold["single"], fold["target"]
            order = np.argsort(abs(p[eligible] - 0.5), kind="stable")
            probe = eligible[order[:2]]
            assert len(test) == 20 and not set(probe) & set(test)
            adjusted = calibrate(p, probe, y[probe])
            fold_scores.append([np.mean((q[test] - y[test])**2) for q in (p, adjusted)])
        scores.append(fold_scores)
    return np.array(scores)


if __name__ == "__main__":
    data = np.genfromtxt(SOURCE, delimiter=",", names=True)
    with (HERE / "site_scores.csv").open() as stream:
        expected = list(csv.DictReader(stream))
    for seed in [501764, 802247]:
        err = run(seed, data)
        assert err.shape == (128, 5, 2)
        for j, model in enumerate(["none", "global"]):
            target = [float(r["mean_brier"]) for r in expected
                      if int(r["seed"]) == seed and r["model"] == model]
            # Published trial used a bounded optimizer. The independent solve agrees to rounding.
            np.testing.assert_allclose(err[:, :, j].mean(0), target, atol=1e-6, rtol=0)
        print(seed, "before/after", err.mean((0, 1)), "better sites",
              int((np.diff(err.mean(0), axis=-1) < 0).sum()), "better partitions",
              int((np.diff(err.mean(1), axis=-1) < 0).sum()))

