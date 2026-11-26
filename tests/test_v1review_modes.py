import torch
from test_diff_solve import rows
from simcode.solve import diff_solve as ds


def test_invalid_modes_do_not_poison_posterior():
    I, L, r, sp, C, pt = rows(n=2)
    _, sig, *_ = ds.make_inputs(I, L, r, sp, C)
    modes = ds.find_modes(I, sig, r, sp, pt, C)
    modes['dup'][0] = True
    modes['P'][0, :, 0] = float('nan')
    L.requires_grad_()
    o = ds.solve_layer(I, L, r, sp, pt, C, modes)
    assert torch.equal(o['w'][0], torch.zeros_like(o['w'][0]))
    assert o['valid'].tolist() == [False, True]
    assert torch.isfinite(o['r']).all()
    o['r'][1].sum().backward()
    assert torch.isfinite(L.grad).all()
