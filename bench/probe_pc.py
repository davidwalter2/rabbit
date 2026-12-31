"""Probe the preconditioned-sharded state chain step by step on GPU."""

import sys

import numpy as np
import tensorflow as tf

from rabbit import fitter, inputdata
from rabbit.param_models.helpers import load_model
from tests.test_sparse_fit import make_options

W = sys.argv[1]
blind = len(sys.argv) > 2 and sys.argv[2] == "blind"

indata = inputdata.FitInputData(W, host_memory=True)
pm = load_model("Mu", indata)
options = make_options(nDevices=4, precondition=True, preconditionParams=[".*"])
f = fitter.Fitter(indata, pm, options, do_blinding=blind)
f.defaultassign()
f.set_nobs(indata.data_obs)

print(f"blind={blind}", flush=True)
print("loss prefit               :", float(f.loss_val()), flush=True)

pc = f._build_preconditioner()
print("pc blocks:", pc.n_blocks, flush=True)
print("loss after pc build       :", float(f.loss_val()), flush=True)

x_before = f.x.numpy()
y0 = pc.from_physical(x_before)
print("max|y0| (expect 0)        :", np.max(np.abs(y0)), flush=True)
x_round = pc.to_physical(y0)
print("max|roundtrip - x|        :", np.max(np.abs(x_round - x_before)), flush=True)
f.x.assign(x_round)
print("loss after roundtrip      :", float(f.loss_val()), flush=True)

# a small internal-coordinate step must change the loss finitely and modestly
rng = np.random.default_rng(1)
d = rng.standard_normal(y0.size)
d /= np.linalg.norm(d)
for eps in (1e-3, 1e-1, 1.0):
    f.x.assign(pc.to_physical(y0 + eps * d))
    print(f"loss at |dy|={eps:7.0e}      :", float(f.loss_val()), flush=True)
f.x.assign(x_before)

# consistency of value/grad in internal coordinates at y0
v, g = f.loss_val_grad()
g_int = pc.grad_to_internal(g.numpy())
eps = 1e-6
f.x.assign(pc.to_physical(y0 + eps * d))
v1 = float(f.loss_val())
f.x.assign(x_before)
fd = (v1 - float(v)) / eps
an = float(g_int @ d)
print(f"dir-deriv fd={fd:.8e} analytic={an:.8e} rel={(fd-an)/max(1,abs(an)):.2e}", flush=True)
print("PROBE DONE", flush=True)
