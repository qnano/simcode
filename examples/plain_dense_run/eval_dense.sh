#!/bin/bash
# sim evals of a plain model: GPU=<n> eval_dense.sh <name> <detector.pt> <emitter.pt>   (out: dense/eval_<name>/)
# raw runs at p_min 0.2 without dedupe, then derive default (p >= 0.5) / pp (p >= 0.4 + dedupe 1 px) tables (dense_derive.py)
. /mnt/data/dmdsf/simcode2_out/plain_smlm/dense/env.sh
export CUDA_VISIBLE_DEVICES=${GPU:-1}
P=/mnt/data/dmdsf/simcode2_out/plain_smlm; G=$P/gap; D=$P/dense; N=$1; M=$2,$3; E=$D/eval_$N; mkdir -p $E; cd ~/simcode2-plaindense
for mv in d1_p2500 d3_p2500 d8_p2500 d3_p800 d3_p6000 iso1 iso3 pairs; do
  if [ -f $P/bench_v2/$mv.npz ]; then S=$P/bench_v2/$mv.npz; else S=$G/$mv.npz; fi
  mkdir -p $E/raw/$mv; $PY -m simcode.plain.run --config $D/cfg_raw02.yaml --model $M --sim $S --out $E/raw/$mv > $E/raw/$mv.log 2>&1
  for v in default pp; do mkdir -p $E/$v/$mv; done
  $PY analysis/plain_smlm/dense_derive.py $E/raw/$mv/locs_plain.hdf5 --default $E/default/$mv/locs_plain.hdf5 --pp $E/pp/$mv/locs_plain.hdf5 > $E/derive_$mv.log
  case $mv in d*) $PY analysis/plain_smlm/bench.py eval --movie $S --locs $E/default/$mv/locs_plain.hdf5 --p_min 0.5 --out $E/default/${mv}_eval.json > /dev/null 2>&1
                  $PY analysis/plain_smlm/bench.py eval --movie $S --locs $E/pp/$mv/locs_plain.hdf5 --p_min 0 --out $E/pp/${mv}_eval.json > /dev/null 2>&1 ;; esac
done
for v in default pp; do for k in iso1 iso3; do
  $PY analysis/plain_smlm/gap_diag.py iso --movie $G/$k.npz --tables $N=$E/$v/$k/locs_plain.hdf5 --out $E/${k}_${v}_eval.json > $E/${k}_${v}_eval.log 2>&1
done; done
echo EVAL_SIM_DONE $N
