#!/bin/bash
#SBATCH -J tfprobe
#SBATCH -p submit-gpu-express
#SBATCH --gres=gpu:4
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:30:00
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
timeout 1500 python -u bench/probe_pc.py /ceph/submit/data/user/d/david_w/AlphaS/rabbit_results/260820_inSituBound/Combination_ZMassDilepton/Combination.hdf5 blind
timeout 1500 python -u bench/probe_pc.py /ceph/submit/data/user/d/david_w/AlphaS/rabbit_results/260820_inSituBound/Combination_ZMassDilepton/Combination.hdf5 noblind
echo "### rc=$?"
'
