#!/bin/bash
#SBATCH -J tfcpushard
#SBATCH -p submit
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o /work/submit/david_w/rabbit_260826_tfMinimizer/bench/slurm-%j.out
export APPTAINER_BIND="/tmp,/run,/home/,/work/,/scratch,/ceph,/cvmfs"
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/bendavid/cmswmassdocker/wmassdevrolling:latest
singularity exec "$IMG" bash -c '
export TF_CPP_MIN_LOG_LEVEL=1
cd /work/submit/david_w/rabbit_260826_tfMinimizer
source setup.sh
source /work/submit/david_w/WRemnants/wums/setup.sh
W=/ceph/submit/data/user/d/david_w/AlphaS/rabbit_results/260820_inSituBound/Combination_ZMassDilepton/Combination.hdf5
echo "### === CPU sharded pc trust-krylov start $(date) ==="
t0=$SECONDS
timeout 9000 rabbit_fit.py $W -o /tmp/ -t 0 --noHessian --noEDM -v 4 --earlyStopping 10 --precondition --nDevices 4 --minimizerMethod trust-krylov --postfix cpushardpc
echo "### cpu sharded pc rc=$? wall=$(( SECONDS - t0 ))s"
echo "### all done"
'
