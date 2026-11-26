"""Single-process training is unchanged by the data-parallel option (simcode.v1net.ddp): python -m <trainer> (train6, train_pint,
train_jlearn, train) on a tiny config gives bit-identical weights and logged losses with the code before the DDP commits (git
archive of the parent of the commit that added simcode/v1net/ddp.py), same config / seeds, on one GPU (CUDA_VISIBLE_DEVICES), deterministic CUDA kernels (both runs).
Skipped without CUDA, the m1809 files, or before ddp.py is committed."""
import json
import os
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_v1net_ddp_run as T

pytestmark = T.pytestmark


def _old_tree(tmp):
    """the code before the DDP commits: git archive of the parent of the commit that added simcode/v1net/ddp.py."""
    try:
        add = subprocess.run(['git', '-C', str(T.ROOT), 'log', '--format=%H', '--diff-filter=A', '-n1', '--', 'simcode/v1net/ddp.py'],
                             capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        add = ''
    if not add:
        pytest.skip('the commit that added simcode/v1net/ddp.py is not in the history (uncommitted work tree)')
    old = tmp/'old'; old.mkdir()
    subprocess.run(f'git -C {T.ROOT} archive {add}^ | tar -x -C {old}', shell=True, check=True)
    return old


@pytest.mark.parametrize('trainer', T.TRAINERS)
def test_single_process_bit_identical(tmp_path, trainer):
    old = _old_tree(tmp_path)
    T._train(trainer, tmp_path/'a', 3, ddp=False, root=old, deterministic=True)
    T._train(trainer, tmp_path/'b', 3, ddp=False, root=T.ROOT, deterministic=True)
    a = torch.load(tmp_path/'a'/T.WEIGHTS[trainer], map_location='cpu'); b = torch.load(tmp_path/'b'/T.WEIGHTS[trainer], map_location='cpu')
    assert set(a) == set(b)
    diff = [k for k in a if not torch.equal(a[k], b[k])]
    assert not diff, diff[:5]
    la = [json.loads(l) for l in (tmp_path/'a'/'train.log').read_text().splitlines()]
    lb = [json.loads(l) for l in (tmp_path/'b'/'train.log').read_text().splitlines()]
    for x, y in zip(la, lb):
        for k in ('train_loss', 'validation_loss', 'val_nll'):
            assert x.get(k) == y.get(k), (k, x.get(k), y.get(k))
