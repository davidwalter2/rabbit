#!/bin/bash
#SBATCH -J tfvis
#SBATCH -p submit-gpu-express
#SBATCH --gres=gpu:4
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:20:00
#SBATCH -o /work/submit/david_w/rabbit_260826_tfMinimizer/bench/slurm-%j.out
export APPTAINER_BIND="/tmp,/run,/home/,/work/,/scratch,/ceph,/cvmfs"
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/bendavid/cmswmassdocker/wmassdevrolling:latest
singularity exec --nv "$IMG" bash -c '
export LD_LIBRARY_PATH=/.singularity.d/libs:$LD_LIBRARY_PATH
export TF_CPP_MIN_LOG_LEVEL=3
cd /work/submit/david_w/rabbit_260826_tfMinimizer
source setup.sh
source /work/submit/david_w/WRemnants/wums/setup.sh
python tests/make_tensor.py -o /tmp/ >/dev/null 2>&1
for nd in 1 2; do
  ( rabbit_fit.py /tmp/test_tensor.hdf5 -o /tmp/ -t 0 --noHessian --noEDM --nDevices $nd --postfix vis$nd >/dev/null 2>&1 & PID=$!
    sleep 45
    echo "### nDevices=$nd gpu memory:"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
    wait $PID; echo "### nDevices=$nd rc=$?" )
done
echo "### all done"
'
