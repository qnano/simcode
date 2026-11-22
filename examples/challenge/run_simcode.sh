#!/usr/bin/env bash
# The whole SIMCODE side of the challenge from one commit: inputs, frozen test movies, detector and emitter, all from scratch.
#   SPY=<simcode python> DPY=<decode python> TORCH_PSF=<checkout> GPU=<index> bash examples/challenge/run_simcode.sh <new dir> [trainer options]
# Nothing is read from another run. The same commit, seed, environment and GPU model give bit-identical weights.
set -euo pipefail
: "${SPY:?}" "${DPY:?}" "${TORCH_PSF:?}" "${GPU:?}"
SRC="$(cd "$(dirname "$0")/../.." && pwd)"
if [ -n "$(git -C "$SRC" status --porcelain --untracked-files=all)" ]; then
    echo "refusing to train from uncommitted code: $SRC" >&2; exit 1
fi
export R="${1:?new run directory}"
[ ! -e "$R" ] || { echo "refusing to reuse $R" >&2; exit 1; }
mkdir -p "$R/tmp"
export TMPDIR="$R/tmp" XDG_CACHE_HOME="$R/tmp/cache" MPLCONFIGDIR="$R/tmp/mpl" CUDA_CACHE_PATH="$R/tmp/cuda"
export TRITON_CACHE_DIR="$R/tmp/triton" TORCH_HOME="$R/tmp/torch" NUMBA_CACHE_DIR="$R/tmp/numba"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$SRC:$TORCH_PSF"
cd "$R"
{
    echo "simcode $(git -C "$SRC" rev-parse HEAD)"
    echo "torch-psf python tree $(cd "$TORCH_PSF" && find . -name '*.py' -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)"
    sha256sum /mnt/data/decode-smlm/param_lsnr_3d_as.yaml /mnt/data/decode-smlm/spline_calibration_3d_as_3dcal.mat
    "$SPY" -c 'import sys, numpy, torch; print("simcode env", sys.version.split()[0], torch.__version__, numpy.__version__, torch.cuda.get_device_name())'
    "$DPY" -c 'import sys, numpy, torch, decode; print("decode env", sys.version.split()[0], torch.__version__, numpy.__version__, getattr(decode, "__version__", "?"))'
} > provenance.txt
"$DPY" -u "$SRC/examples/challenge/data.py" > data.log 2>&1
"$DPY" -u "$SRC/examples/challenge/bounds.py" > bounds.log 2>&1
sha256sum protocol64/{validation,test,low}/*.npz > protocol64/sha256
touch protocol64/frozen
exec "$SPY" -u "$SRC/examples/challenge/simcode_train.py" "${@:2}"
