"""Proof of concept v3: bins-sharded NLL across multiple GPUs.

v2 finding: a single GradientTape over the combined multi-device loss
computes correct values but places the backward ops badly -- the big
backward matmuls all land on GPU:0, dragging every shard's logk across
PCIe per call (loss+grad 6.5ms -> 135ms at 4 shards, identical for
inline and nested-jit structures, while forward-only scaled fine).

v3 pattern (the one proposed for rabbit): one tape PER SHARD,
differentiating w.r.t. the device-local copy of x, so each shard's
backward subgraph is anchored to its device by construction; only the
[nparams] partial gradients cross devices. Same for the revrev HVP.
All data host-generated once, so every shard count computes the
identical problem.
"""

import gc
import time

import numpy as np
import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
NGPU = len(gpus)
print(f"GPUs visible: {NGPU}")

NPROC = 4
NSYST = 1500
DTYPE = tf.float64


def host_problem(nbins, seed=7):
    rng = np.random.default_rng(seed)
    logk = rng.standard_normal((nbins * NPROC, NSYST))
    logk *= 0.01  # in place: no second array-sized temp
    norm = np.exp(rng.standard_normal((nbins, NPROC))) * 50.0
    nobs = norm.sum(-1) * np.exp(rng.standard_normal(nbins) * 0.02)
    return logk, norm, nobs


def make_shards(logk, norm, nobs, ngpu):
    nbins = norm.shape[0]
    edges = np.linspace(0, nbins, ngpu + 1).astype(int)
    out = []
    for d in range(ngpu):
        a, b = int(edges[d]), int(edges[d + 1])
        dev = f"/GPU:{d}"
        with tf.device(dev):
            out.append(
                (
                    dev,
                    b - a,
                    tf.constant(logk[a * NPROC : b * NPROC]),
                    tf.constant(norm[a:b]),
                    tf.constant(nobs[a:b]),
                )
            )
    return out


def _partial(x, logk, norm, nobs, nb):
    logsnorm = tf.matmul(logk, x[:, None])
    snormnorm = norm * tf.exp(tf.reshape(logsnorm, [nb, NPROC]))
    nexp = tf.reduce_sum(snormnorm, axis=-1)
    return tf.reduce_sum(nexp - nobs * tf.math.log(nexp))


def make_pershard(shards):
    """Per-shard jit-compiled (val, grad) and hvp functions; local tapes."""
    vg_fns, hvp_fns = [], []
    for dev, nb, logk, norm, nobs in shards:

        def vg(x, logk=logk, norm=norm, nobs=nobs, nb=nb):
            with tf.GradientTape() as t:
                t.watch(x)
                v = _partial(x, logk, norm, nobs, nb)
            return v, t.gradient(v, x)

        def hv(x, p, logk=logk, norm=norm, nobs=nobs, nb=nb):
            with tf.GradientTape() as t2:
                t2.watch(x)
                with tf.GradientTape() as t1:
                    t1.watch(x)
                    v = _partial(x, logk, norm, nobs, nb)
                g = t1.gradient(v, x)
            return t2.gradient(g, x, output_gradients=p)

        vg_fns.append((dev, tf.function(vg, jit_compile=True)))
        hvp_fns.append((dev, tf.function(hv, jit_compile=True)))

    xv = tf.Variable(tf.zeros([NSYST], dtype=DTYPE))

    @tf.function
    def val_grad():
        vs, gs = [], []
        for dev, fn in vg_fns:
            with tf.device(dev):
                v, g = fn(tf.identity(xv))
            vs.append(v)
            gs.append(g)
        v = tf.add_n(vs) + 0.5 * tf.reduce_sum(xv * xv)
        g = tf.add_n(gs) + xv
        return v, g

    @tf.function
    def hvp(p):
        hs = []
        for dev, fn in hvp_fns:
            with tf.device(dev):
                hs.append(fn(tf.identity(xv), tf.identity(p)))
        return tf.add_n(hs) + p  # prior term hessian = identity

    return xv, val_grad, hvp


def make_naive(shards):
    """v2 structure for contrast: single tape over the combined loss."""
    xv = tf.Variable(tf.zeros([NSYST], dtype=DTYPE))

    def loss(x):
        parts = []
        for dev, nb, logk, norm, nobs in shards:
            with tf.device(dev):
                parts.append(_partial(tf.identity(x), logk, norm, nobs, nb))
        return tf.add_n(parts) + 0.5 * tf.reduce_sum(x * x)

    @tf.function
    def val_grad():
        with tf.GradientTape() as t:
            v = loss(xv)
        return v, t.gradient(v, xv)

    @tf.function
    def hvp(p):
        with tf.GradientTape() as t2:
            with tf.GradientTape() as t1:
                v = loss(xv)
            g = t1.gradient(v, xv)
        return t2.gradient(g, xv, output_gradients=p)

    return xv, val_grad, hvp


def bench(shards, label, maker, reps=10):
    xv, val_grad, hvp = maker(shards)
    p = tf.constant(np.random.default_rng(3).standard_normal(NSYST))
    v, g = val_grad()
    h = hvp(p)

    def timeit(fn, *a):
        t0 = time.time()
        for _ in range(reps):
            r = fn(*a)
        (r[1] if isinstance(r, tuple) else r).numpy()
        return (time.time() - t0) / reps * 1e3

    t_vg = timeit(val_grad)
    t_h = timeit(hvp, p)
    print(
        f"{label}: loss+grad={t_vg:.1f}ms hvp={t_h:.1f}ms (f={float(v):.6f})"
    )
    return float(v), float(tf.norm(g)), float(tf.norm(h))


# --- correctness + structure comparison on identical data ---
print("### correctness + structure (0.96 GB problem, identical data)")
data = host_problem(20_000)
ref = bench(make_shards(*data, 1), "  1-shard pershard", make_pershard, reps=5)
for k in range(2, NGPU + 1):
    got = bench(make_shards(*data, k), f"  {k}-shard pershard", make_pershard, reps=5)
    ok = all(abs(a - b) <= 1e-9 * max(1, abs(a)) for a, b in zip(ref, got))
    print(f"    agreement vs 1-shard: {'OK' if ok else 'MISMATCH'}")
bench(make_shards(*data, NGPU), f"  {NGPU}-shard naive   ", make_naive, reps=5)
del data
gc.collect()

# --- strong scaling, ~6 GB problem (fits one 11 GB card) ---
print("### strong scaling (6 GB problem, per-shard tapes)")
nbins_fit = int(6e9 / (NPROC * NSYST * 8))
data = host_problem(nbins_fit)
for k in sorted({1, 2, NGPU}):
    if k <= NGPU:
        sh = make_shards(*data, k)
        bench(sh, f"  ngpu={k}", make_pershard, reps=5)
        del sh
        gc.collect()
del data
gc.collect()

# --- memory case: ~4 GB per available GPU, generated shard-wise so the
# host never holds more than one shard ---
print("### memory case: ~4 GB per available GPU", flush=True)
per_gpu_bins = int(4e9 / (NPROC * NSYST * 8))


def gen_shard_on(dev, nb, seed):
    a = host_problem(nb, seed)
    with tf.device(dev):
        sh = (
            dev,
            nb,
            tf.constant(a[0]),
            tf.constant(a[1]),
            tf.constant(a[2]),
        )
    del a
    gc.collect()
    return sh

try:
    sh = [gen_shard_on("/GPU:0", per_gpu_bins * NGPU, 100)]
    bench(sh, "  big on 1 GPU (expect OOM)", make_pershard, reps=1)
    print("  unexpectedly fit on one GPU", flush=True)
except tf.errors.ResourceExhaustedError:
    print("  1 GPU: OOM as expected", flush=True)
except Exception as ex:
    print(f"  1 GPU: failed ({type(ex).__name__})", flush=True)
if "sh" in dir():
    del sh
gc.collect()

sh = [
    gen_shard_on(f"/GPU:{d}", per_gpu_bins, 200 + d) for d in range(NGPU)
]
bench(sh, f"  big on {NGPU} GPUs ({4*NGPU} GB total)", make_pershard, reps=3)
print("### poc done", flush=True)
