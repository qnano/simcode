"""Fixed supervised-pixel budget, and a smoke audit against independently saved official PhotonFilter rows."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')    # before CUDA starts: needed for repeatable training
import numpy as np
import torch

from simcode.detector import model as detector
from simcode.emitter import model as emitter
from simcode.plain import train, config, challenge

ROOT = Path(os.environ['R'])


def configuration():
    scale=json.loads((ROOT/'protocol/label-scale.json').read_text())
    # nm to the z unit of the network: px of 100 nm
    z_sigma_max,z_sigma_start=emitter.z_sigma_scaling([z/100. for z in scale['z_range']],scale['z_max']/100.)
    d=dict(nnw=False,steps=40000,checkpoint_steps=[15259,30518],min_on=0.,min_phot=100.,ckpt_every=40000,eval_every=40000)
    e=dict(nnw=False,dxy_range=1.5,steps=204141,arch='dense',trunk='unet2',readout='free',unet_norm='batch',head_ch=64,head_blocks=3,
           size=64,halo=16,batch=16,opt='lion',lr=1e-5,wd=.01,sched='step',hold_steps=102071,step_every=20414,
           gamma=.5,free_photon_limit=scale['limit'],free_photon_start=scale['quantiles'][2],
           checkpoint_steps=[3000,6000,21035,82070,102071,204141],ckpt_every=10000,eval_every=10000,
           frame_ch=48,unet_ch=[48,96,192],z_sigma_max=z_sigma_max,z_sigma_start=z_sigma_start,
           profile_steps=1000,w_mr=0.,w_slope=0.)
    return config.merge(config.DEFAULTS,dict(detector=d,emitter=e,pixel_nm=100.,camera=dict(adu_per_e=300/45,offset=100.,rn_adu=74.4/45),
        decode_challenge=dict(data='/mnt/data/decode-smlm',python=os.environ['DPY'])))


def audit(c, det_path, head_path):
    det,_=detector.load(str(det_path)); head=emitter.load(str(head_path)).eval()
    truth=[]; used=[]; positives=0
    for path in sorted((ROOT/'protocol/audit').glob('*.npz')):
        with np.load(path) as a:
            fr,bg,g=challenge.windows(*(a[k] for k in ('frames','bg','frame','id','xyz','phot')))
            assert np.array_equal(fr.reshape(a['frames'].shape),a['frames'])
            gt={k:torch.from_numpy(v).cuda() for k,v in g.items()}
            batch=dict(frames=torch.from_numpy(fr).cuda(),bg=torch.from_numpy(bg).cuda(),gt=gt,nb=len(fr))
            # Independent oracle from DECODE coordinates, original row and PhotonFilter outputs.
            ref=(a['frame']%3==1)&(a['phot']>=100)&((np.rint(a['xyz'][:,:2])>=16)&(np.rint(a['xyz'][:,:2])<80)).all(1)
            ids=set(zip(a['label_frame'],a['label_id']))
            assert all((f,i) in ids for f,i in zip(a['frame'][ref],a['id'][ref]))
            photon=a['phot'][ref]
            q=train.emitter_inputs(batch,challenge.DecodeSim,det,None,3,head,16,all_labels=True,nnw=c['emitter']['nnw'])
            pred=train.run_head(head,q)
            loss,_=train.loss_terms(pred,q['Ig'],q['tx'],q['ty'],q['tz'],q['bgt'],q['m']['nn'],q['wt'],0,0)
            grad,=torch.autograd.grad(loss,pred['I'])
            active=grad.isfinite().all(1)&(grad.abs().sum(1)>0)
            ix=q['m']['g'][active].cpu().numpy()
            key=list(zip(g['fov'][ix]*3+1,g['id'][ix]))
            assert len(set(key))==len(key) and set(key)==set(zip(a['frame'][ref],a['id'][ref]))
            # The detector trains on a native 64-square without halo.
            crop=dict(batch,frames=batch['frames'][:,:,16:-16,16:-16],
                      gt=dict(gt,x=gt['x']-16,y=gt['y']-16))
            count=train.det_targets(crop,c,3)[0].sum()
            assert int(count)==len(photon)
            positives+=int(count)
            truth.extend(photon);used.extend(q['Ig'][active,1].cpu().tolist())
    edges=[100,250,500,1000,1500,2000,np.inf]
    hist=[np.histogram(v,edges)[0].tolist() for v in [truth,used]]
    quants=[np.percentile(v,[5,25,50,75,95]).tolist() for v in [truth,used]]
    assert hist[0]==hist[1] and np.array_equal(quants[0],quants[1])
    result=dict(count=len(truth),detector_positives=positives,counts=hist,percentiles=quants)
    (ROOT/'smoke/equality.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--smoke-steps',type=int,default=4)
    options=parser.parse_args()
    # One commit and one seed give one network: refuse every operation without a deterministic implementation.
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    smoke=options.smoke
    c=configuration()
    folder=ROOT/('smoke/simcode' if smoke else 'simcode')
    folder.mkdir(parents=True,exist_ok=False)    # always from scratch
    if smoke:
        for section in ['detector','emitter']:
            n=options.smoke_steps
            c[section].update(steps=n,eval_every=max(n//2,1),ckpt_every=max(n//2,1))
    det_path=folder/'detector/final.pt'
    train.train_detector(c,str(folder/'detector'))
    (folder/'config.json').write_text(json.dumps(c,indent=2))
    train.train_emitter(c,str(folder/'emitter'),str(det_path))
    if smoke:
        audit(c,det_path,folder/'emitter/final.pt')


if __name__=='__main__':
    main()

