#!/bin/bash
# GPU=<n> chain_cu.sh C|U2C : train, sim eval, real run
cd /mnt/data/dmdsf/simcode2_out/plain_smlm/dense; D=$PWD; A=$1; export GPU
./train_cu.sh $A > $A.log 2>&1
GPU=$GPU ./eval_cu.sh $A $D/../train/detector_v2/final.pt $D/emitter_$A/final.pt > eval_$A.log 2>&1
GPU=$GPU ./real_cu.sh $A $D/../train/detector_v2/final.pt $D/emitter_$A/final.pt > real_$A.out 2>&1
