"""Train the orientation output of a 4Pi emitter checkpoint on polarized six-frame windows."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from simcode.emitter.fourpi import FourPiEmitterNet, load
from simcode.emitter.orientation import OrientationHead, moments, orientation_nll
from simcode.psf import FOURPI_TABLE_KEYS, fourpi_psf
from simcode.simulate.fourpi_patches import FourPiPatchSim
from simcode.util.checkpoint import save


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', required=True, help='trained six-frame FourPiEmitterNet checkpoint')
    p.add_argument('--psf', type=Path, required=True, help='polarized calibration JSON, e.g. NPC_pol.json')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    args = p.parse_args(argv)
    if min(args.steps, args.batch) < 1 or args.lr <= 0:
        p.error('steps, batch and learning rate must be positive')
    torch.manual_seed(args.seed)
    net, ck = load(str(Path(args.init).resolve()), dev=args.device)
    if not isinstance(net, FourPiEmitterNet) or net.T != 6:
        p.error('the initial checkpoint must be a six-frame 4Pi emitter')
    state = json.loads(args.psf.read_text())
    state = state.get('psf', state)
    if 'polarization' not in state and 'simcode.fourpi_polarization' not in str(state.get('extensions', ())):
        p.error('expected a calibrated 4Pi polarization model')
    vector_state = {k: v for k, v in state.items() if k not in FOURPI_TABLE_KEYS}
    optics = fourpi_psf(vector_state, device=args.device, roisize=net.P, zmode='emitter').eval()
    if state.get('reg') is not None:
        with torch.no_grad():
            optics.channel_offsets.copy_(optics.channel_offsets.new_tensor(state['reg']).reshape_as(optics.channel_offsets))
    if net.orientation is None:
        net.orientation = OrientationHead(net.T).to(args.device)
    head = net.orientation.train()
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr)
    sim = FourPiPatchSim(net.lut, P=net.P, dev=args.device, seed=args.seed)
    validation = FourPiPatchSim(net.lut, P=net.P, dev=args.device, seed=args.seed+1)

    @torch.no_grad()
    def draw(generator):
        batch = generator.sample(args.batch, orientation_psf=optics, eps_range=math.pi, phase_slope=state.get('beta') or 0.)
        # The training target is the central emitter; discard windows where it is dark.
        keep = batch['T'].sum((1,2)) >= 60
        return batch['img'][keep], batch['doff'][keep], moments(batch['g'][keep], batch['axis'][keep])

    held = draw(validation)
    args.out.mkdir(parents=True, exist_ok=True)
    def checkpoint(name, step):
        payload = dict(ck, state=net.state_dict(), args=dict(ck['args'], orientation=True),
                       orientation_training=dict(step=step, seed=args.seed, batch=args.batch, lr=args.lr,
                                                 polarization_psf=state))
        if not save(payload, str(args.out/name)):
            raise OSError(f'Could not write {args.out/name}')

    with SummaryWriter(str(args.out)) as writer:
        for step in range(1, args.steps+1):
            img, offsets, target = draw(sim)
            while not len(target):
                img, offsets, target = draw(sim)
            pred = head(img, offsets)
            loss = orientation_nll(pred, target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'nonfinite orientation objective at update {step}')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
            opt.step()
            if step == 1 or step % 100 == 0 or step == args.steps:
                writer.add_scalar('train/loss', loss.item(), step)
                with torch.no_grad():
                    if len(held[2]):
                        score = orientation_nll(head(held[0], held[1]), held[2])
                        writer.add_scalar('validation/loss', score.item(), step)
            if step % 2000 == 0:
                checkpoint(f'ckpt_{step}.pt', step)
    checkpoint('final.pt', args.steps)


if __name__ == '__main__':
    main()
