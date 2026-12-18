"""Import FIRST in every entry script: cap threads at 2 and lower process priority
(shared laptop; see REMOTE_JOBS.md for full-size runs)."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")


def lower_priority():
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
        return
    except Exception:  # noqa: BLE001
        pass
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
    else:
        os.nice(10)


if os.environ.get("CPU_LIMITS_NICE", "1") != "0":
    lower_priority()
try:
    import torch
    torch.set_num_threads(2)
except Exception:  # noqa: BLE001
    pass
