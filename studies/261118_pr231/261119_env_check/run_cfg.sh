#!/bin/bash
# usage: run_cfg.sh <label> <extra PYTHONPATH (may be empty)> <rabbit checkout> [pytest -k expr]
label=$1; extra=$2; repo=$3; kexpr=${4:-"test_any_k_matches_numpy or test_split_meat_matches_the_closed_form"}
cd "$repo"
export PYTHONPATH=${extra:+$extra:}$repo:$repo/tests:/work/submit/david_w/WRemnants/wums
export TF_CPP_MIN_LOG_LEVEL=2
python -c "import numpy, scipy, tensorflow as tf; print('[$label] numpy', numpy.__version__, numpy.__file__, '| scipy', scipy.__version__, '| tf', tf.__version__)"
python -m pytest tests/test_mcstat_kfold.py -q -p no:cacheprovider -k "$kexpr" -rf 2>&1 | tail -40
