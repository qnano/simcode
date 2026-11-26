"""Show matched XY and XZ sections of true and fitted point PSFs for the dense gels."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch_psf import VectorialPSF

@torch.no_grad()
def render(pupil):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=VectorialPSF(33,pixel_um=.10833,NA=1.2,n_imm=1.33,n_med=1.33,wavelength_um=.7,
                       zernike_indices=tuple(range(5,12)),npupil=96,oversample=2,device=device)
    model.set_zernike({int(j):v for j,v in pupil.items()})
    pos=torch.zeros((23,3),device=device);pos[:,2]=5.
    return model(pos,torch.linspace(4.45,5.55,23,device=device)).cpu().numpy()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--movies',type=Path,required=True)
    p.add_argument('--fits',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    fig,axes=plt.subplots(4,3,figsize=(7,7.5),layout='constrained')
    for i,seed in enumerate([19,42]):
        base=json.loads((args.movies/f'blind-gel-1600-{seed}'/'modulation.json').read_text())
        updated=json.loads((args.fits/f'joint-{seed}'/'result.json').read_text())
        stacks=[render(c) for c in [base['truth']['pupil_waves'],base['blind']['pupil_waves'],updated['pupil']]]
        hi=max(np.max(stack) for stack in stacks)
        for j,stack in enumerate(stacks):
            for row,plane in enumerate([stack[11,8:25,8:25],stack[:,16,8:25]]):
                ax=axes[2*i+row,j]
                ax.imshow(plane,origin='lower',vmin=0,vmax=hi,cmap='magma',aspect='auto',
                          extent=[-.9208,.9208]+([-.9208,.9208] if row==0 else [-.575,.575]))
                if i==0 and row==0:ax.set_title(['True pupil','Separate fit','Joint fit'][j])
                if j==0:ax.set_ylabel(f"Seed {seed}\n"+('y (µm)' if row==0 else 'Defocus (µm)'))
                if i==1 and row==1:ax.set_xlabel('x (µm)')
    fig.savefig(args.output,dpi=150)
