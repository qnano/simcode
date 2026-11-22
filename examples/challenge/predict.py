"""Infer each method on byte-identical frozen photon movies (using its own Python interpreter)."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
import yaml
from score import RAW_GRID, THRESHOLDS, truth, validation_grid

ROOT = Path(os.environ['R'])


def decode_predict(path):
    from decode.neuralfitter import coord_transform, models, post_processing, scale_transform
    from decode.utils import param_io
    saved,=path.parent.glob('*/param_run.yaml')
    p=param_io.ParamHandling().load_params(saved)
    stored=yaml.safe_load(saved.read_text())['Scaling']
    net = models.SigmaMUNet.parse(p).cuda().eval()
    net.load_state_dict(torch.load(path,map_location='cuda:0'))
    preprocess = scale_transform.AmplitudeRescale.parse(p)
    inv = scale_transform.InverseParamListRescale(phot_max=p.Scaling.phot_max,z_max=p.Scaling.z_max,bg_max=p.Scaling.bg_max)
    assert list((preprocess.scale,preprocess.offset,inv.phot_max,inv.z_max,inv.bg_max))==[
        stored[k] for k in ('input_scale','input_offset','phot_max','z_max','bg_max')]
    coords = coord_transform.Offset2Coordinate((-.5,63.5),(-.5,63.5),(64,64))
    def features(win):return coords.forward(inv.forward(net(preprocess.forward(win))))
    def infer(features,raw):
        post=post_processing.SpatialIntegration(raw_th=raw,xy_unit='px',px_size=p.Camera.px_size)
        # SpatialIntegration normally reuses raw_th as the final confidence threshold.
        # Keep even low integrated scores until the independent final cut is applied.
        post._filter=lambda detection:detection>=.025
        em = post.forward(features.clone())
        xyz, sig = em.xyz_px, em.xyz_sig
        return torch.stack((em.frame_ix,xyz[:,1]*100,xyz[:,0]*100,xyz[:,2],em.phot,
                            sig[:,1]*100,sig[:,0]*100,sig[:,2],em.phot_sig,em.prob),1).numpy()
    return features,infer


def plain_predict(path, det_path):
    from simcode.plain.run import localize,dedupe_rows
    from simcode.detector import model
    from simcode.emitter import model as emitter
    from simcode.detector.select import select_subpixel
    det,_ = model.load(str(det_path))
    head = emitter.load(str(path)).eval() if path else None
    def infer(win,raw):
        if head is None:
            dd=emitter.detector_maps(det,win)
            cc=select_subpixel(dd['logit'].float(),dd['dxy'].float(),1024,p_min=.05,radius=.7)
            m=torch.isfinite(cc['logit'])
            m[m.clone()]=dedupe_rows(cc['b'][m],cc['x'][m],cc['y'][m],cc['logit'][m].sigmoid(),1.)
            result=np.full((int(m.sum()),10),np.nan)
            for col,k,factor in [(0,'b',1),(1,'x',100),(2,'y',100)]:
                result[:,col]=cc[k][m].cpu().numpy()*factor
            result[:,9]=cc['logit'][m].sigmoid().cpu().numpy()
            return result
        o=localize(det,head,None,win,torch.arange(len(win),device=win.device),.05,dedupe_px=1.,proposal_floor=.05)
        if o is None:return np.empty((0,10))
        return np.column_stack([o[k]*scale for k,scale in (
            ('frame',1),('x',100),('y',100),('z',100),('photons',1),('sx',100),
            ('sy',100),('sz',100),('sphot',1),('p',1))])
    return lambda x:x,infer


@torch.no_grad()
def main():
    a=argparse.ArgumentParser()
    a.add_argument('method',choices=['decode','simcode'])
    a.add_argument('output',type=Path)
    a.add_argument('--model',type=Path)
    a.add_argument('--detector',type=Path)
    args=a.parse_args()
    features,infer=decode_predict(args.model) if args.method=='decode' else plain_predict(args.model,args.detector)
    arrays={}
    grid=RAW_GRID if args.method=='decode' else [.05]
    cuts=THRESHOLDS if args.method=='decode' else THRESHOLDS[THRESHOLDS>=.05]
    for split in ('validation','test','low'):
        rows={raw:[] for raw in grid}
        for i,path in enumerate(sorted((ROOT/'protocol64'/split).glob('*.npz'))):
            with np.load(path) as archive:
                win=torch.from_numpy(archive['frames'].reshape(-1,3,64,64)).cuda()
            maps=features(win)
            for raw in grid:
                pred=infer(maps,raw)
                pred[:,0]+=i*16
                rows[raw].append(pred)
        rows={k:np.concatenate(v) for k,v in rows.items()}
        if split=='validation':
            t,n=truth(split)
            scores=np.stack([validation_grid(t,rows[k],n,cuts,args.model is None) for k in grid])
            i,j=np.unravel_index(scores.argmax(),scores.shape)
            arrays.update(raw=grid[i],cut=cuts[j],val_J=scores[i,j],raw_grid=np.array(grid),cut_grid=cuts,val_grid=scores)
            grid=[grid[i]]
        arrays[split]=rows[grid[0]]
    tmp=args.output.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez(f,**arrays)
    tmp.replace(args.output)


if __name__=='__main__':
    main()

