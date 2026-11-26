import torch
from test_diff_solve import rows
from simcode.solve import diff_solve as ds


def test_exact_step_improves_feasible_modes():
    I, L, r, sp, C, pt = rows(n=80, seed=3)
    _, sig, *_ = ds.make_inputs(I, L, r, sp, C)
    md = ds.find_modes(I, sig, r, sp, pt, C, cmult=.1)
    def solve(**kw):
        return ds.solve_layer(I, L, r, sp, pt, C, md, c=.1, **kw)
    old = solve()
    new = solve(exact_step=True)
    assert (new['Q'] <= old['Q'] + 1e-4).all()
    assert (new['Q'] < old['Q'] - .01).any()
    for o in [new, solve(value='refined', newton=3)]:
        q = o['q']
        assert ((q[..., :2] - md['st']).abs() <= md['box'] + 1e-5).all()
        assert (q[..., 4] <= 7).all() and (q[..., 4] >= q[..., 3] + .25 - 1e-5).all()


def test_opt_in_leaves_coupled_production_rows_bit_identical():
    I, L, r, sp, C, pt = rows(n=4, seed=5, coupling=True)
    _, sig, *_ = ds.make_inputs(I, L, r, sp, C)
    def production_modes():
        return ds.find_modes(I, sig, r, sp, pt, C, cmult=.04)
    before = production_modes()
    ds.solve_layer(I, L, r, sp, pt, C, before, c=.04, exact_step=True)
    after = production_modes()
    for k in ('r_pm', 's_pm', 'spread_pm', 's_cal'):
        assert torch.equal(before['ref'][k], after['ref'][k])
