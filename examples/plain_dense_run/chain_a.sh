#!/bin/bash
cd /mnt/data/dmdsf/simcode2_out/plain_smlm/dense; D=$PWD
while [ ! -f emitter_dense/final.pt ]; do sleep 60; done
GPU=1 ./eval_dense.sh dense $D/../train/detector_v2/final.pt $D/emitter_dense/final.pt > eval_dense.log 2>&1
GPU=1 ./real_dense.sh dense $D/../train/detector_v2/final.pt $D/emitter_dense/final.pt > real_dense.out 2>&1
