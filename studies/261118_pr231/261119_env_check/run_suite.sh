#!/bin/bash
# Whole rabbit suite, one process per collected file (as CI), 12 files at a time, 4 threads each.
# usage: run_suite.sh <rabbit checkout> <log dir> [extra PYTHONPATH prefix]
W=$1; L=$2; X=$3
cd "$W" || exit 1
rm -rf /tmp/dw_suite_261119 && mkdir -p /tmp/dw_suite_261119
export PYTHONPATH=${X:+$X:}$W:$W/tests:/work/submit/david_w/WRemnants/wums PATH=$W/bin:$PATH
export TF_CPP_MIN_LOG_LEVEL=2 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2
python -c "import sys, numpy, scipy, tensorflow as tf; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'tf', tf.__version__)" > $L/versions.txt 2>/dev/null
python -m pytest tests/ --collect-only -qq --continue-on-collection-errors -p no:cacheprovider > $L/collected.txt 2>&1
grep -o '^tests/[^:]*\.py' $L/collected.txt | sort -u > $L/files.txt
run_one() {
  f=$1; L=$2; b=$(basename $f .py); t0=$(date +%s)
  timeout 3600 python -m pytest "$f" -q --capture=sys -p no:cacheprovider --basetemp=/tmp/dw_suite_261119/$b > $L/$b.log 2>&1
  rc=$?; echo "$b rc=$rc $(( $(date +%s) - t0 ))s $(grep -E '[0-9]+ (passed|failed)|[0-9]+ error' $L/$b.log | tail -1)" >> $L/summary.txt
}
export -f run_one
xargs -P 12 -I{} bash -c 'run_one {} '"$L" < $L/files.txt
echo "DONE $(wc -l < $L/files.txt) files" >> $L/summary.txt
