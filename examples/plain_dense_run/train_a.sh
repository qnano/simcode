#!/bin/bash
. /mnt/data/dmdsf/simcode2_out/plain_smlm/dense/env.sh
export CUDA_VISIBLE_DEVICES=${GPU:-1}
P=/mnt/data/dmdsf/simcode2_out/plain_smlm; T=$P/train; D=$P/dense; cd ~/simcode2-plaindense
B=(--config $T/tub3d_v2.yaml --opt adamw --size 32 --halo 16)
case $1 in
a) $PY -m simcode.plain.train emitter "${B[@]}" --steps 60000 --emitter_arch dense --ch 96 --detector $T/detector_v2/final.pt --out $D/emitter_dense ;;
b) $PY -m simcode.plain.train detector "${B[@]}" --steps 40000 --norm pixel --out $D/detector_pixel ;;
c) $PY -m simcode.plain.train emitter "${B[@]}" --steps 60000 --emitter_arch dense_det --ch 16 --detector $D/detector_pixel/final.pt --out $D/emitter_dense_det ;;
esac
