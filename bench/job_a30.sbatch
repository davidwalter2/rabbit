#!/bin/bash
#SBATCH -J tfa30pc
#SBATCH -p submit-gpu
#SBATCH --constraint=nvidia_a30
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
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
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
W=/ceph/submit/data/user/d/david_w/AlphaS/rabbit_results/260820_inSituBound/Combination_ZMassDilepton/Combination.hdf5
echo "### === A30 single-device pc trust-krylov start $(date) ==="
t0=$SECONDS
timeout 4800 rabbit_fit.py $W -o /tmp/ -t 0 --noHessian --noEDM -v 4 --earlyStopping 10 --precondition --minimizerMethod trust-krylov --postfix a30pc
echo "### a30 pc rc=$? wall=$(( SECONDS - t0 ))s"
echo "### all done"
'
