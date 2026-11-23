# source env_bg.sh <gpu>: simcode-py311 + this clone (bgmatch_6582261) + torch-psf cc0ce45 + DECODE (~/decode2, read-only)
source ~/miniconda3/bin/activate simcode-py311
export TPSF=/home/jc/simcode2/out/train_v5/tpsf_cc0ce45 CLONE=/mnt/data/dmdsf/simcode2_out/bgmatch_6582261
export PYTHONPATH=$CLONE:$TPSF:$HOME/decode2 TORCH_DISABLE_NATIVE_JIT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1 TQDM_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
