"""Bitwise pass-1/pass-2 checkpoint replay against the pre-review detector and emitter."""
from pathlib import Path
import subprocess
import types

import pytest
import torch

from simcode.detector import model as detector
from simcode.emitter import model as emitter


def baseline(module):
    root = Path(__file__).resolve().parents[1]
    name = module.__name__.replace('.', '/') + '.py'
    try:
        src = subprocess.check_output(['git', 'show', '650d9c3:' + name], cwd=root)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip('pre-review git revision unavailable')
    reference = types.ModuleType(module.__name__)
    exec(compile(src, name, 'exec'), reference.__dict__)
    return reference


@pytest.mark.parametrize('pass2', [False, True])
@torch.no_grad()
def test_legacy_checkpoint_outputs_bitwise(pass2):
    torch.manual_seed(275)
    det_args = dict(ch=(8, 16, 24), stem_ch=4)
    old_det = baseline(detector).build(det_args, illum=pass2).eval()
    old_head = baseline(emitter).EmitterNet(ch=16, bf16=False, illum=pass2).eval()
    det = detector.build(det_args, illum=pass2).eval()
    head = emitter.EmitterNet(ch=16, bf16=False, illum=pass2).eval()
    det.load_state_dict(old_det.state_dict())
    head.load_state_dict(old_head.state_dict())
    frame = torch.rand(2, 6, 21, 21) * 80
    il = torch.rand(2, 12, 21, 21) if pass2 else None
    off = torch.rand(2, 2) - .5
    nbr = frame[:, :2] / 80
    for before, after in ((old_det(frame, il), det(frame, il)),
                          (old_head(frame, None, off, None, nbr, il), head(frame, None, off, None, nbr, il))):
        assert before.keys() == after.keys()
        for k in before:
            assert torch.equal(before[k], after[k]), k
