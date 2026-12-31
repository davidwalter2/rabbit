import hashlib
import numpy as np
from tests.test_mcstat_kfold import kfold_ustatistic
from tests.mcstat_helpers import DDIF, degenerate_toy_arrays, split_into_folds, DEGEN_FLAT, DEGEN_STEP_HI, DEGEN_STEP_LO
def h(a): return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:10]
base = degenerate_toy_arrays()
print(np.__version__, "lam:", DEGEN_FLAT, DEGEN_STEP_HI, DEGEN_STEP_LO)
rng = np.random.default_rng(108); p = [rng.poisson(n) for n in base["n_true"]]
print("  poisson only:", h(np.stack(p)))
rng = np.random.default_rng(108); m = split_into_folds(rng, np.asarray(p[1]), 8)
print("  multinomial only (step counts, k=8):", h(m))
for k in (4, 8, 16):
    rng = np.random.default_rng(100 + k)
    sig = []
    for _ in range(300):
        sumw = [rng.poisson(n) for n in base["n_true"]]
        folds = [split_into_folds(rng, c, k) for c in sumw]
        Ti = [np.stack([folds[0][i], folds[1][i]], 1).astype(float) for i in range(k)]
        v = DDIF @ np.linalg.inv(kfold_ustatistic(Ti, base["data"])) @ DDIF
        if v > 0:
            sig.append(np.sqrt(v))
    q16, q50, q84 = np.quantile(sig, [0.16, 0.5, 0.84])
    mad = 1.4826 * np.median(np.abs(np.array(sig) - q50))
    print(f"  k={k:2d} std={np.std(sig):.5f} halfwidth68={(q84-q16)/2:.5f} mad={mad:.5f}")
