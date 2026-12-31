"""Fold-assignment (conditional) mean/variance of c_k = u^T A_k u on ONE MC sample vs closed form:
E = c_inf = sum_b [(sum_p n_bp u_p)^2 - sum_p n_bp u_p^2] / V_b
Var = 2/(k-1) * sum_b [(sum_p n_bp u_p^2)^2 - sum_p n_bp u_p^4] / V_b^2"""
import time
import numpy as np
from tests.test_mcstat_kfold import kfold_ustatistic
from tests.mcstat_helpers import DDIF, degenerate_toy_arrays, split_into_folds, sigma, _fisher
base = degenerate_toy_arrays()
n = base["sumw"].T  # [nb, 2] unit-weight counts of the one finite-MC realization
V = base["data"]
print(np.__version__, "sigma_inf =", round(sigma(np.linalg.inv(_fisher(base["n_true"].T, V))), 5))
dirs = {"dif": DDIF, "flat": np.array([1.0, 0.0]), "sum": np.array([1.0, 1.0]) / np.sqrt(2)}
R = 2000
for seed in (1, 2):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for k in (2, 4, 8, 16):
        cs = {d: [] for d in dirs}
        for _ in range(R):
            f = [split_into_folds(rng, base["sumw"][p].astype(np.int64), k) for p in range(2)]
            A = kfold_ustatistic([np.stack([f[0][i], f[1][i]], 1).astype(float) for i in range(k)], V)
            for d, u in dirs.items():
                cs[d].append(u @ A @ u)
        out = []
        for d, u in dirs.items():
            c = np.array(cs[d])
            cinf = np.sum(((n @ u) ** 2 - n @ u**2) / V)
            var = 2.0 / (k - 1) * np.sum(((n @ u**2) ** 2 - n @ u**4) / V**2)
            pull = (c.mean() - cinf) / np.sqrt(var / R)
            out.append(f"{d}: pull(mean)={pull:+.2f} var/closed={c.var(ddof=1)/var:.3f}")
        print(f"seed {seed} k={k:2d}  " + " | ".join(out))
    print(f"  ({time.time()-t0:.1f} s for {R} assignments x 4 k)")
