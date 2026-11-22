#!/bin/bash
# long U2C run (step schedule, Lion): GPU=<n> train_long.sh ; code ~/simcode2-plainL (branch plainL = sched bundle a3c72f3 + scripts)
. /mnt/data/dmdsf/simcode2_out/plain_smlm/dense/envL.sh
export CUDA_VISIBLE_DEVICES=${GPU:?}
P=/mnt/data/dmdsf/simcode2_out/plain_smlm; T=$P/train; D=$P/dense; cd ~/simcode2-plainL
$PY -m simcode.plain.train emitter --config $T/tub3d_v2_long.yaml --size 64 --halo 16 --emitter_arch dense --ch 96 --detector $T/detector_v2/final.pt \
  --trunk unet2 --head_ch 64 --head_blocks 3 --opt lion --lr 5e-5 --wd 0.01 --sched step --step_every 30000 --gamma 0.5 --steps 240000 --out $D/emitter_U2C_long
