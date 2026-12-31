"""SparseMatrixMatMul (CSR) vs sparse_dense_matmul on GPU and CPU, with stale 7.0s left in freed GPU memory."""
import numpy as np
import tensorflow as tf
from tensorflow.python.ops.linalg.sparse import sparse_csr_matrix_ops as tf_sparse_csr

gpus = tf.config.list_physical_devices("GPU")
print("TF", tf.__version__, "GPUs:", len(gpus))

def dirty(dev, n, val=7.0):
    with tf.device(dev):
        t = tf.fill([n], tf.constant(val, tf.float64))
        _ = t.numpy()
    del t

def case(name, nrows, ncols, entries, B, dev):
    idx = np.array(entries, dtype=np.int64).reshape(-1, 2)
    vals = np.arange(1, len(idx) + 1, dtype=np.float64)
    with tf.device(dev):
        sp = tf.sparse.SparseTensor(idx, vals, [nrows, ncols])
        csr = tf_sparse_csr.CSRSparseMatrix(sp)
        b = tf.ones([ncols, B], tf.float64)
        for _ in range(3):
            dirty(dev, nrows * B)
            out = tf_sparse_csr.matmul(csr, b).numpy()
        ref = tf.sparse.sparse_dense_matmul(sp, b).numpy()
    bad = int(np.sum(out != ref))
    print(f"  {name:38s} {dev:7s} out {out.shape}: {bad:4d} wrong entries, first values {out.ravel()[:3]}")

rng = np.random.default_rng(0)
normal = [(r, c) for r in range(120) for c in range(5) if rng.random() < 0.5]
cases = [
    ("inner dim 0 ([120,0] x [0,1])", 120, 0, [], 1),
    ("inner dim 0 ([120,0] x [0,4])", 120, 0, [], 4),
    ("nnz 0, inner dim 3", 120, 3, [], 1),
    ("mostly empty rows (3 entries)", 120, 3, [(0, 0), (5, 1), (7, 2)], 1),
    ("normal ([120,5], ~50% filled)", 120, 5, normal, 2),
]
for dev in (["/GPU:0"] if gpus else []) + ["/CPU:0"]:
    for c in cases:
        case(*c, dev)
