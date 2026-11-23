#!/bin/bash
# usage: go.sh ARM ARGS_JSON [extra run_arm args]  (GPU 1 only)
cd /mnt/data/dmdsf/simcode2_out/decode_replay_match_6582261; source check2k/env.sh
arm=$1; aj=$2; shift 2; mkdir -p check_ab/$arm
/home/jc/miniconda3/envs/simcode-py311/bin/python -u check_ab/run_arm.py $aj check_ab/$arm "$@" > check_ab/$arm/run.log 2>&1
