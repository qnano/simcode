#!/bin/bash
# usage: run_ctrl.sh LOGNAME [args]   (GPU 1)
source ~/decode-fast/simcode_side/env.sh 1
export PYTHONPATH=$HOME/decode2:$PYTHONPATH
cd /mnt/data/dmdsf/simcode2_out/decode_replay_match_6582261/check_diag
n=$1; shift
python -u paper_ctrl.py "$@" > $n.log 2>&1
