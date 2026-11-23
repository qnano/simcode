#!/bin/bash
cd /mnt/data/dmdsf/simcode2_out/decode_replay_match_6582261/check_diag
./run_swap.sh fix_tub /mnt/data/dmdsf/simcode2_out/tubulin_92218ac/localization/train/detector/args.json --mode replay --seconds 215 --batch 16 --log-every 50
./run_swap.sh fix_m1809 /mnt/data/dmdsf/simcode2_out/auto/1809_2_retrain/train/full/emitter/args.json --mode replay --seconds 215 --batch 16 --log-every 50
