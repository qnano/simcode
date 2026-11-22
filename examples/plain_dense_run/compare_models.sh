#!/bin/bash
# compare_models.sh <outdir> <marker> <extra model tags...> : GAP_REAL protocol of v2, run a (dense) and the given extra runs (real_<tag>, default @0.5 and pp @0.4), DL_TABLE.md block
. /mnt/data/dmdsf/simcode2_out/plain_smlm/dense/envL.sh
D=/mnt/data/dmdsf/simcode2_out/plain_smlm/dense; O=$1; MK=$2; shift 2; TAGS="v2 dense $*"
M=(); B=(); T=()
# memory: default rows of every run, pp rows only of the last tag (6 tables at once were killed)
for t in $TAGS; do M+=("$t=$D/real_$t/default/locs_plain.hdf5@0.5"); B+=("$t=$D/eval_$t/default"); done
t=${TAGS##* }; M+=("${t}pp=$D/real_$t/pp/locs_plain.hdf5@0.4"); B+=("${t}pp=$D/eval_$t/pp")
cd ~/simcode2-plainL; export CUDA_VISIBLE_DEVICES=${GPU:-2}
$PY analysis/plain_smlm/gap_compare.py real --out $O --models "${M[@]}" --ref v2 > $O.log 2>&1
$PY analysis/plain_smlm/gap_compare.py dlrows --out $O --marker "$MK" --bench "${B[@]}" > $O.dlrows.log 2>&1
mkdir -p $D/compare; cp $O/GAP_REAL.md $D/compare/GAP_REAL_$(basename $O).md
