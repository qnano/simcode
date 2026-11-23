#!/bin/bash
cd /mnt/data/dmdsf/simcode2_out/decode_replay_match_6582261/check_diag
./run_swap.sh b_tub /mnt/data/dmdsf/simcode2_out/tubulin_92218ac/localization/train/detector/args.json --mode replay --seconds 215 --batch 16 --log-every 50 --size 40 --halo 0 --out sc_b_tub
./run_swap.sh b_m1809 /mnt/data/dmdsf/simcode2_out/auto/1809_2_retrain/train/full/emitter/args.json --mode replay --seconds 215 --batch 16 --log-every 50 --size 40 --halo 0 --out sc_b_m
./run_swap.sh a_tub /mnt/data/dmdsf/simcode2_out/tubulin_92218ac/localization/train/detector/args.json --mode replay --seconds 215 --batch 16 --log-every 50 --init-custom 0 --out sc_a_tub
./run_swap.sh a_m1809 /mnt/data/dmdsf/simcode2_out/auto/1809_2_retrain/train/full/emitter/args.json --mode replay --seconds 215 --batch 16 --log-every 50 --init-custom 0 --out sc_a_m
