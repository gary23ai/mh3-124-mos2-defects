"""Reading Asylum Research .ibw cAFM scans (igor2) + metadata from the wave note."""
import glob
import os
import re

import numpy as np
from igor2 import binarywave

CHANNELS = ["HeightTrace", "HeightRetrace", "DeflectionTrace", "DeflectionRetrace",
            "ZSensorTrace", "ZSensorRetrace", "CurrentTrace", "CurrentRetrace"]

DATASET_INFO = {
    1: dict(size_nm=85, sweep="+2->-2"),
    2: dict(size_nm=85, sweep="-2->+2"),
    3: dict(size_nm=10, sweep="+2->-2"),
    4: dict(size_nm=10, sweep="-2->+2"),
}


def parse_note(note: str) -> dict:
    out = {}
    for line in note.replace("\r", "\n").split("\n"):
        m = re.match(r"^([^:]+):\s*(.*)$", line)
        if m:
            k, v = m.group(1).strip(), m.group(2).strip()
            if k not in out:
                out[k] = v
    return out


def _f(meta, k, default=np.nan):
    try:
        return float(meta[k])
    except (KeyError, ValueError):
        return default


def load_ibw(path: str) -> dict:
    """Return dict with channels {name: (rows, cols) array}, bias (V), scan size (m), etc.

    Orientation: Asylum stores the wave as (x=fast, y=slow) so wData[i, j] is
    x_i, y_j. We transpose to image convention img[row=y, col=x] with row 0 = y min.
    """
    w = binarywave.load(path)["wave"]
    data = np.asarray(w["wData"], dtype=np.float64)
    labels = [l.decode("latin-1") for l in w["labels"][2] if l]
    meta = parse_note(w["note"].decode("latin-1"))
    if data.ndim != 3:
        raise ValueError(f"{path}: unexpected shape {data.shape}")
    ch = {}
    for i, name in enumerate(labels):
        ch[name] = data[:, :, i].T.copy()
    npx = int(_f(meta, "ScanPoints", data.shape[0]))
    assert npx == data.shape[0], (npx, data.shape)
    t = meta.get("Time", "")
    return dict(
        path=path,
        file=os.path.basename(path),
        number=int(re.findall(r"(\d+)", os.path.basename(path))[-1]),
        channels=ch,
        bias=_f(meta, "SurfaceVoltage"),
        tip_voltage=_f(meta, "TipVoltage", 0.0),
        scan_size=_f(meta, "ScanSize"),
        x_offset=_f(meta, "XOffset"),
        y_offset=_f(meta, "YOffset"),
        scan_down=int(_f(meta, "ScanDown", -1)),
        scan_rate=_f(meta, "ScanRate"),
        date=meta.get("Date", ""),
        time=t,
        npx=npx,
    )


def load_dataset(root: str, n: int) -> list:
    files = sorted(glob.glob(os.path.join(root, f"Dataset {n}", "**", "*.ibw"), recursive=True))
    scans = [load_ibw(f) for f in files]
    scans.sort(key=lambda s: s["number"])
    return scans
