"""Probe: is the sharded dense Hessian consistent with the sharded HVP?

The HVP path is validated (unpreconditioned sharded fits converge to the
known minimum); the dense Hessian feeds the preconditioner. Compares
H @ v against hessp(v) with the per-shard vgh jit-compiled (current)
and plain (candidate fix)."""

import sys

import numpy as np
import tensorflow as tf

from rabbit import fitter, inputdata
from rabbit.param_models.helpers import load_model
from tests.test_sparse_fit import make_options

W = sys.argv[1]
indata = inputdata.FitInputData(W, host_memory=True)
pm = load_model("Mu", indata)
options = make_options(nDevices=4)
f = fitter.Fitter(indata, pm, options)
f.set_nobs(indata.data_obs)

rng = np.random.default_rng(11)
n = int(f.x.shape[0])

for jit in (True, False):
    f.jit_compile = jit
    f._make_tf_functions()
    _, g, H = f.loss_val_grad_hess()
    H = H.numpy()
    asym = np.max(np.abs(H - H.T)) / max(1.0, np.max(np.abs(H)))
    errs = []
    for _ in range(3):
        v = rng.standard_normal(n)
        _, _, hv = f.loss_val_grad_hessp(tf.constant(v))
        hv = hv.numpy()
        dense = H @ v
        errs.append(
            np.max(np.abs(dense - hv)) / max(1.0, np.max(np.abs(hv)))
        )
    print(
        f"jit={jit}: max rel |Hv - hessp(v)| = {max(errs):.3e}  "
        f"asym = {asym:.3e}  |H|max = {np.max(np.abs(H)):.3e}",
        flush=True,
    )
