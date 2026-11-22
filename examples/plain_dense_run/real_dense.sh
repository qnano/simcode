#!/bin/bash
# real movie (frames all, field cropped later by gap_compare) with a model: GPU=<n> real_dense.sh <name> <detector.pt> <emitter.pt>
# one raw run p_min 0.4, no dedupe -> derive default (p >= 0.5) / pp tables (dense_derive.py)
. /mnt/data/dmdsf/simcode2_out/plain_smlm/dense/env.sh
export CUDA_VISIBLE_DEVICES=${GPU:-1}
P=/mnt/data/dmdsf/simcode2_out/plain_smlm; D=$P/dense; N=$1; M=$2,$3; R=$D/real_$N; mkdir -p $R/raw $R/default $R/pp
S=/mnt/data/SMLM_challenge/Tubulin-A647-3D; cd ~/simcode2-plaindense
$PY -m simcode.plain.run --config $D/cfg_raw04.yaml --model $M --movie $S/Tubulin-A647-3D-stacks_{1,2,3,4}.tif --read_caches /mnt/data/SMLM_challenge/_offsets --out $R/raw > $R/run.log 2>&1
rc=$?
if [ $rc = 0 ]; then $PY analysis/plain_smlm/dense_derive.py $R/raw/locs_plain.hdf5 --default $R/default/locs_plain.hdf5 --pp $R/pp/locs_plain.hdf5 > $R/derive.log 2>&1; echo REAL_DONE $N $(date); else echo REAL_FAILED rc=$rc $N; fi
