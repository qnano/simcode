#!/bin/bash
# GPU=<n> chain_L.sh <ckpt file name e.g. ckpt_60000.pt|final.pt> <tag> : sim eval + real run of a checkpoint of emitter_U2C_long
cd /mnt/data/dmdsf/simcode2_out/plain_smlm/dense; D=$PWD; export GPU; C=$D/emitter_U2C_long/$1; N=$2
while [ ! -f $C ]; do sleep 60; done; sleep 20
./eval_L.sh $N $D/../train/detector_v2/final.pt $C > eval_$N.log 2>&1
./real_L.sh $N $D/../train/detector_v2/final.pt $C > real_$N.out 2>&1
