import hashlib, sys
import numpy as np
from tests.test_mcstat_kfold import kfold_ustatistic
from tests.mcstat_helpers import DDIF, degenerate_toy_arrays, split_into_folds
def h(a): return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:10]
cfg = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
print(np.__version__, "blas:", cfg.get("name"), cfg.get("version"))
base = degenerate_toy_arrays()
for k in (4, 8, 16):
    rng = np.random.default_rng(100 + k)
    draws, sig, vs = [], [], []
    for _ in range(300):
        sumw = [rng.poisson(n) for n in base["n_true"]]
        folds = [split_into_folds(rng, c, k) for c in sumw]
        draws.append(np.stack(folds))
        Ti = [np.stack([folds[0][i], folds[1][i]], 1).astype(float) for i in range(k)]
        U = kfold_ustatistic(Ti, base["data"])
        v = DDIF @ np.linalg.inv(U) @ DDIF
        vs.append(v)
        if v > 0:
            sig.append(np.sqrt(v))
    sig = np.array(sig); vs = np.array(vs)
    top = np.sort(sig)[-3:]
    print(f"k={k:2d} draws={h(np.stack(draws))} n_pos={len(sig)} median={np.median(sig):.6f} rms={np.std(sig):.6f} "
          f"max3={np.array2string(top, precision=4)} vs_hash={h(vs)} min_v={vs.min():.3e}")
