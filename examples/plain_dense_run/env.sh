# plain-dense runs: worktree ~/simcode2-plaindense (2439b66 + scripts) + torch-psf cc0ce45 export
export PYTHONPATH=/home/jc/simcode2-plaindense:/home/jc/tpsf_cc0ce45
PY=/home/jc/miniconda3/envs/simcode-py311/bin/python
export TORCH_DISABLE_NATIVE_JIT=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
