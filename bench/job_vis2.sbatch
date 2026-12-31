#!/bin/bash
#SBATCH -J tfvis2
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
# squatter: hold ~2GB on physical GPU 0
CUDA_VISIBLE_DEVICES=0 python - <<PY >/dev/null 2>&1 &
import tensorflow as tf, time
x = tf.ones([256, 1024, 1024], dtype=tf.float64)  # ~2 GB
time.sleep(240)
PY
SQUAT=$!
sleep 30
echo "### with squatter on GPU0, before rabbit:"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
rabbit_fit.py /tmp/test_tensor.hdf5 -o /tmp/ -t 0 --noHessian --noEDM --nDevices 1 -v 4 --postfix occ > /tmp/rabbit_occ.log 2>&1 & RPID=$!
sleep 30
echo "### during rabbit nDevices=1:"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
wait $RPID; echo "### rabbit rc=$?"
echo "### rabbit log (selection + errors):"
grep -E "Selecting GPU|Could not query|Traceback|Error|error" /tmp/rabbit_occ.log | head -12
kill $SQUAT 2>/dev/null
echo "### all done"
'
