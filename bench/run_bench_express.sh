#!/bin/bash
# Express (1h, GTX 1080) variant: synthetic benchmark + the key fit
# head-to-head only. NB fp64 on a 1080 runs at 1/32 rate, so absolute GPU
# numbers here undervalue the native paths; this run is for plumbing and
# overhead structure, the V100 job gives the real timings.
export LD_LIBRARY_PATH=/.singularity.d/libs:$LD_LIBRARY_PATH
export TF_GPU_ALLOCATOR=cuda_malloc_async
export TF_CPP_MIN_LOG_LEVEL=1
cd /work/submit/david_w/rabbit_260826_tfMinimizer
source setup.sh
source /work/submit/david_w/WRemnants/wums/setup.sh

echo "### node: $(hostname)  $(date)"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader

echo "### === synthetic minimizer benchmark ==="
timeout 900 python bench/synthetic_bench.py
echo "### synthetic rc=$?"

W=/ceph/submit/data/user/d/david_w/AlphaS/rabbit_results/260820_inSituBound/Combination_ZMassDilepton/Combination.hdf5
COMMON="-o /tmp/ -t 0 --noHessian --noEDM -v 4 --precondition --earlyStopping 10"

for m in tf-trust-krylov trust-krylov; do
  echo "### === fit method=$m start $(date) ==="
  t0=$SECONDS
  timeout 1500 rabbit_fit.py $W $COMMON --postfix bench_$m --minimizerMethod $m
  echo "### method=$m rc=$? wall=$(( SECONDS - t0 ))s"
done
echo "### all done $(date)"
