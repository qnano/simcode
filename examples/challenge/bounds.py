"""Poisson bound without EMCCD excess noise, evaluated on the same native GPU forward images as training."""
import os
from pathlib import Path

import numpy as np
import torch

from simcode.plain.decode_source import acquisition,parameters


def bounds(psf,targets,step=(.002,.002,.25)):
    xyz=torch.stack((targets[:,2]/100,targets[:,1]/100,targets[:,3]),1).float()
    photons=targets[:,4].float()
    frames=torch.arange(len(xyz))
    def render(pos):
        return psf.forward(pos,photons,frames,0,len(frames)-1).double()
    signal=render(xyz)
    # Background and brightness are nuisance parameters. Use the calibrated ROI clipped to the actual image.
    corner=psf.frame2roi_coord(xyz)[1].long()
    grid=torch.arange(signal.shape[-1])
    dx=grid[None,:,None]-corner[:,0,None,None]
    dy=grid[None,None,:]-corner[:,1,None,None]
    roi=(dx>=0)&(dy>=0)&(dx<psf.roi_size_px[0])&(dy<psf.roi_size_px[1])
    deriv=[]
    for axis,delta in enumerate(step):
        h=torch.zeros_like(xyz);h[:,axis]=delta
        left,right=xyz-h,xyz+h
        # At a lateral ROI-placement boundary, differentiate inside the emitter's current ROI.
        if axis<2:
            for point in (left,right):
                different=(psf.frame2roi_coord(point)[1].long()!=corner).any(1)
                point[different]=xyz[different]
        denom=(right[:,axis]-left[:,axis]).double()
        deriv.append((render(right)-render(left))/denom[:,None,None])
    deriv.extend((signal/photons[:,None,None],roi.double()))
    a=(torch.stack(deriv,1)*roi[:,None]).flatten(2)
    mu=(signal+9).flatten(1)
    assert (mu>0).all()
    fisher=(a/mu[:,None])@a.transpose(1,2)
    var=torch.linalg.inv(fisher).diagonal(dim1=1,dim2=2)
    std=var[:,[1,0,2]].sqrt()*torch.tensor([100.,100.,1.])
    assert torch.isfinite(std).all() and (std>0).all()
    return std


def main():
    folder=Path(os.environ['R'])/'protocol64'
    psf=acquisition(parameters('/mnt/data/decode-smlm',64),48).psf
    for split in ('validation','test','low'):
        out=folder/'bounds'/split
        out.mkdir(parents=True,exist_ok=True)
        for i,path in enumerate(sorted((folder/split).glob('*.npz'))):
            with np.load(path) as archive:
                t=torch.from_numpy(archive['truth'][:,:5])
            result=torch.cat([bounds(psf,b) for b in t.split(96)])
            if i==0:
                fine=bounds(psf,t[:64],step=(.001,.001,.125))
                print(split,'relative change at half difference step (median/p95)',np.percentile(abs(fine/result[:len(fine)]-1),[50,95]),flush=True)
            dest=out/(path.stem+'.npy')
            with dest.with_suffix('.tmp').open('wb') as f:np.save(f,result.numpy())
            dest.with_suffix('.tmp').replace(dest)
        print(split,'done',flush=True)
    (folder/'bounds.ready').touch()


if __name__=='__main__':
    main()

