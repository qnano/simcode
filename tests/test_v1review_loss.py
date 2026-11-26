import torch
from simcode.v1net.train_solvetrain import pos_loss


def test_excluded_rows_have_zero_finite_gradient():
    r = torch.tensor([[.1, .2], [float('nan'), 1.], [7., 7.]], requires_grad=True)
    s = torch.ones_like(r, requires_grad=True)
    rt = torch.zeros_like(r)
    loss, info = pos_loss(dict(r=r, s_cal=s), rt, .75)
    loss.backward()
    assert info['keep'].tolist() == [True, False, False]
    for grad in (r.grad, s.grad):
        assert torch.equal(grad[1:], torch.zeros_like(grad[1:]))
    empty, _ = pos_loss(dict(r=r, s_cal=s), rt, 0)
    assert empty.item() == 0
