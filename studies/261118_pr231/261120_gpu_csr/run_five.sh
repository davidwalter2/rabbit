#!/bin/bash
# usage: run_five.sh <rabbit checkout> <label>
W=$1; cd $W
for mode in gpu cpu; do
  if [ $mode = cpu ]; then export CUDA_VISIBLE_DEVICES=""; else unset CUDA_VISIBLE_DEVICES; fi
  echo "== $2 [$mode] $(git -C $W log --oneline -1 | cut -c1-60)"
  python -m pytest tests/test_mcstat_kfold.py -q -p no:cacheprovider -k "sparse and (any_k or split_meat)" -rf 2>&1 | grep -E "^FAILED|passed|failed" | cut -c1-150
done
