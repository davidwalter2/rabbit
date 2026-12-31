import numpy as np
from tests.test_mcstat_kfold import kfold_ustatistic
from tests.mcstat_helpers import DDIF, degenerate_toy_arrays, split_into_folds
base = degenerate_toy_arrays()
KS = (4, 8, 16)
def ensemble(seed, ntoy=300):
    rng = np.random.default_rng(seed)
    out = {k: [] for k in KS}
    for _ in range(ntoy):
        sumw = [rng.poisson(n) for n in base["n_true"]]
        f16 = [split_into_folds(rng, c, 16) for c in sumw]          # [2][16, nb]
        for k in KS:
            fk = [f.reshape(k, 16 // k, -1).sum(1) for f in f16]   # merge adjacent folds
            Ti = [np.stack([fk[0][i], fk[1][i]], 1).astype(float) for i in range(k)]
            v = DDIF @ np.linalg.inv(kfold_ustatistic(Ti, base["data"])) @ DDIF
            out[k].append(np.sqrt(v) if v > 0 else np.nan)
    return {k: np.array(v) for k, v in out.items()}
print(np.__version__)
for seed in range(100, 106):
    s = ensemble(seed)
    std = [np.nanstd(s[k]) for k in KS]
    hw = [np.subtract(*np.nanquantile(s[k], [0.84, 0.16])) / 2 for k in KS]
    med = [np.nanmedian(s[k]) for k in KS]
    mono = all(a > b for a, b in zip(std, std[1:]))
    print(f"seed {seed}: std {np.round(std, 5)} mono={mono} | hw68 {np.round(hw, 5)} | median {np.round(med, 4)} nan={sum(np.isnan(s[k]).sum() for k in KS)}")
