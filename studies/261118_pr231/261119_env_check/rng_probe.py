import hashlib, numpy as np
def h(a): return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:12]
rng = np.random.default_rng(108)
lam = np.concatenate([np.full(100, 300.0), np.full(100, 30.0)])
p = rng.poisson(lam)
rng2 = np.random.default_rng(108)
m = rng2.multinomial(np.full(200, 300), [1/8]*8)
rng3 = np.random.default_rng(108)
b = rng3.binomial(300, 0.125, size=200)
rng4 = np.random.default_rng(108)
u = rng4.random(5)
print(np.__version__, "poisson", h(p), "multinomial", h(m), "binomial", h(b), "random", h(u), p[:3], m[0][:3])
