"""A run's training config can live outside the repository, next to the run (user decision 2026-11-23): the shipped configs,
copied to another folder, resolve to the same settings as in place."""
import shutil

from simcode.config import REPO
from simcode.pipeline import acquisition_config as C

CFG = REPO/'simcode'/'pipeline'/'configs'


def _strip(c):
    return {k: v for k, v in c.items() if k != '_file'}


def test_copied_configs_resolve_the_same(tmp_path):
    for name, params in (('1809_2_retrain.py', None), ('1809_2.py', None), ('tubulin_a647_3d.py', dict(data='d', work='w'))):
        copy = tmp_path/name
        shutil.copy(CFG/name, copy)
        assert _strip(C.load(str(copy), params)) == _strip(C.load(str(CFG/name), params)), name
