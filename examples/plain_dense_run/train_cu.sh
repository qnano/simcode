#!/bin/bash
# arms C / U2C of the plain-SMLM DECODE comparison (recipe of run a, head capacity / U-Net trunk): GPU=<n> train_cu.sh C|U2C
. /mnt/data/dmdsf/simcode2_out/plain_smlm/dense/envC.sh
export CUDA_VISIBLE_DEVICES=${GPU:?}
P=/mnt/data/dmdsf/simcode2_out/plain_smlm; T=$P/train; D=$P/dense; cd ~/simcode2-plainC
B=(--config $T/tub3d_v2.yaml --opt adamw --size 32 --halo 16 --steps 60000 --emitter_arch dense --ch 96 --detector $T/detector_v2/final.pt --head_ch 64 --head_blocks 3)
case $1 in
C) $PY -m simcode.plain.train emitter "${B[@]}" --out $D/emitter_C ;;
U2C) $PY -m simcode.plain.train emitter "${B[@]}" --trunk unet2 --out $D/emitter_U2C ;;
esac
