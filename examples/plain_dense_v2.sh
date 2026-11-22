#!/usr/bin/env bash
# Run in the simcode2 environment on the challenge server.
set -eu
cd "${SIMCODE_ROOT:-/home/jc/simcode2}"
export PYTHONPATH="$PWD${TORCH_PSF_ROOT:+:$TORCH_PSF_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
ps="$PWD/out/plain_smlm"
train="$ps/train"
cfg="$train/tub3d_v2.yaml"
baseline="$train/detector_v2/final.pt"
pixel="$train/detector_dense_det/final.pt"
budget=(--config "$cfg" --steps 60000 --opt adamw --size 32 --halo 16)

case "${1:-}" in
train)
    python -m simcode.plain.train emitter "${budget[@]}" --emitter_arch dense --ch 96 \
        --detector "$baseline" --out "$train/emitter_dense"
    python -m simcode.plain.train detector "${budget[@]}" --norm pixel --out "$train/detector_dense_det"
    python -m simcode.plain.train emitter "${budget[@]}" --emitter_arch dense_det --ch 16 \
        --detector "$pixel" --out "$train/emitter_dense_det"
    ;;
eval)
    data=/mnt/data/SMLM_challenge/Tubulin-A647-3D
    stacks=("$data"/Tubulin-A647-3D-stacks_{1..4}.tif)
    frames=$(python -c 'import json, sys; print("{}:{}".format(*json.load(open(sys.argv[1]))["frames"]))' \
        "$ps/real_v2/locs_plain_info.json")
    for arch in dense dense_det; do
        detector="$baseline"
        if [[ $arch == dense_det ]]; then detector="$pixel"; fi
        model="$detector,$train/emitter_$arch/final.pt"
        python -m simcode.plain.run --config "$cfg" --model "$model" --movie "${stacks[@]}" \
            --frames "$frames" --read_caches /mnt/data/SMLM_challenge/_offsets --out "$ps/real_$arch"
        for mv in d1_p2500 d3_p2500 d8_p2500 d3_p800 d3_p6000; do
            movie="$ps/bench_v2/$mv.npz"
            dest="$ps/bench_$arch"
            python -m simcode.plain.run --config "$cfg" --model "$model" --sim "$movie" --out "$dest/$mv"
            python analysis/plain_smlm/bench.py eval --movie "$movie" --locs "$dest/$mv/locs_plain.hdf5" \
                --p_min 0.5 --out "$dest/${mv}_eval.json"
        done
    done
    python analysis/plain_smlm/gap_compare.py real --out "$ps/gap_dense" --ref v2 --models \
        "v2=$ps/real_v2/locs_plain.hdf5@0.5" "dense=$ps/real_dense/locs_plain.hdf5@0.5" \
        "dense_det=$ps/real_dense_det/locs_plain.hdf5@0.5"
    ;;
*) echo "Usage: bash examples/plain_dense_v2.sh train|eval" >&2; exit 2 ;;
esac
