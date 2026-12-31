#!/bin/bash
#SBATCH -J tfsynth
#SBATCH -p submit-gpu-express
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:40:00
#SBATCH -o /work/submit/david_w/rabbit_260826_tfMinimizer/bench/slurm-%j.out
export APPTAINER_BIND="/tmp,/run,/home/,/work/,/scratch,/ceph,/cvmfs"
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/bendavid/cmswmassdocker/wmassdevrolling:latest
singularity exec --nv "$IMG" bash -c '
export LD_LIBRARY_PATH=/.singularity.d/libs:$LD_LIBRARY_PATH
export TF_CPP_MIN_LOG_LEVEL=1
cd /work/submit/david_w/rabbit_260826_tfMinimizer
source setup.sh
source /work/submit/david_w/WRemnants/wums/setup.sh
nvidia-smi --query-gpu=name --format=csv,noheader | head -1
echo "### === synthetic (post-fix) ==="
timeout 1800 python bench/synthetic_bench.py
echo "### synthetic rc=$?"
echo "### all done"
'
