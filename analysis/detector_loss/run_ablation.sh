#!/bin/bash
# Detector loss ablation: pass-1 detectors with one loss part changed each (40k steps, the recipe otherwise), two at a
# time on one GPU, then the held-out evaluation (eval_ablation.py) of all of them and of the shipped m1809 detector.
# usage: GPU=0 bash analysis/detector_loss/run_ablation.sh <out dir> <psf calib json> [<shipped detector ckpt>]
set -u
OUT=$1; C=$2; PROD=${3:-}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
mkdir -p "$OUT"
RUNS="base_s0|
base_s1|--seed 1
gamma0|--gamma 0
alpha05|--alpha 0.5
nnw0|--nnw 0
dimneg|--dim neg
dimpos|--dim pos
normvalid|--norm valid
plain|--gamma 0 --alpha 0.5 --nnw 0 --norm valid"
echo "$RUNS" | while IFS='|' read -r name flags; do echo "$name|$flags"; done | \
  xargs -P 2 -I{} bash -c 'name=${1%%|*}; flags=${1#*|}; d='"$OUT"'/$name;
    if [ -f $d/final.pt ]; then echo "skip $name"; exit 0; fi; mkdir -p $d;
    echo "$(date +%T) start $name $flags";
    python -m simcode.detector.train --out $d --calib '"$C"' --steps 40000 $flags > $d/train.log 2>&1;
    echo "$(date +%T) done $name rc=$?"' _ {}
ARGS=""
for d in "$OUT"/*/; do n=$(basename "$d"); [ -f "$d/final.pt" ] && ARGS="$ARGS $n=$d/final.pt"; done
[ -n "$PROD" ] && ARGS="$ARGS shipped=$PROD"
python analysis/detector_loss/eval_ablation.py --calib "$C" --hold "$OUT/hold.pt" --out "$OUT/eval.json" $ARGS
echo "$(date +%T) all done"
