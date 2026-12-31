#!/bin/bash
#SBATCH -J tfshardpc
#SBATCH -p submit-gpu-express
#SBATCH --gres=gpu:4
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o /work/submit/david_w/rabbit_260826_tfMinimizer/bench/slurm-%j.out
export APPTAINER_BIND="/tmp,/run,/home/,/work/,/scratch,/ceph,/cvmfs"
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/bendavid/cmswmassdocker/wmassdevrolling:latest
singularity exec --nv "$IMG" bash -c '
export LD_LIBRARY_PATH=/.singularity.d/libs:$LD_LIBRARY_PATH
export TF_GPU_ALLOCATOR=cuda_malloc_async
export TF_CPP_MIN_LOG_LEVEL=1
cd /work/submit/david_w/rabbit_260826_tfMinimizer
source setup.sh
source /work/submit/david_w/WRemnants/wums/setup.sh
W=/ceph/submit/data/user/d/david_w/AlphaS/rabbit_results/260820_inSituBound/Combination_ZMassDilepton/Combination.hdf5
COMMON="-o /tmp/ -t 0 --noHessian --noEDM -v 4 --earlyStopping 10 --nDevices 4 --precondition"
for m in trust-krylov tf-trust-ncg; do
  echo "### === fit pc method=$m start $(date) ==="
  t0=$SECONDS
  timeout 1500 rabbit_fit.py $W $COMMON --minimizerMethod $m --postfix pc_$m
  echo "### pc method=$m rc=$? wall=$(( SECONDS - t0 ))s"
done
echo "### all done"
'
