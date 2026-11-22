"""Frozen challenge metrics. The sampling unit for intervals is an independent source movie."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('R','.'))
BINS = [(100,250),(250,500),(500,1000),(1000,1500),(1500,np.inf)]
THRESHOLDS = np.r_[np.arange(1,40)*.025,.99]
RAW_GRID = np.arange(1,21)*.025
BOUND = 'Poisson bound without EMCCD excess noise'
REPLICATES = 499


def truth(split):
    rows=[]
    for i,path in enumerate(sorted((ROOT/'protocol64'/split).glob('*.npz'))):
        with np.load(path) as a:
            t=a['truth'][:,:5]
        bounds=np.load(ROOT/'protocol64/bounds'/split/(path.stem+'.npy'))
        if bounds.shape!=(len(t),3) or not np.isfinite(bounds).all() or not (bounds>0).all():
            raise ValueError(f'Invalid {BOUND} for {path}')
        t=np.column_stack((t,bounds))
        t[:,0]+=16*i
        rows.append(t)
    return np.concatenate(rows),len(rows)


def indexed(x,frames):
    order=np.argsort(x[:,0],kind='stable')
    edges=np.searchsorted(x[order,0],np.arange(frames+1))
    return [order[a:b] for a,b in zip(edges,edges[1:])]


def match(t,p,n,threshold,xy_only):
    """Official gated greedy nearest-first pairing, with shared row IDs across methods."""
    ts=indexed(t,16*n); ps=indexed(p,16*n)
    lookup=np.full(len(t),-1)
    counts=np.zeros((n,3))
    for f,(gi,pi) in enumerate(zip(ts,ps)):
        pi=pi[p[pi,9]>=threshold]
        delta=t[gi,None,1:4]-p[pi,1:4]
        lat=np.square(delta[:,:,:2]).sum(2)
        ok=lat<=250**2
        dist=lat
        if not xy_only:
            ok &= abs(delta[:,:,2])<=500
            dist=lat+delta[:,:,2]**2
        ii,jj=np.where(ok)
        used=set()
        for k in np.argsort(dist[ii,jj],kind='stable'):
            i,j=gi[ii[k]],pi[jj[k]]
            if lookup[i]<0 and j not in used:
                lookup[i]=j;used.add(j)
        hits=len(used)
        counts[f//16]+=[hits,len(pi)-hits,len(gi)-hits]
    return lookup,counts


def detection(counts):
    tp,fp,fn=counts.sum(0)
    return np.array([tp/max(tp+fp+fn,1),tp/max(tp+fn,1),tp/max(tp+fp,1)])


def evaluate(method,path,split,threshold,early,interior=False):
    t,n=truth(split)
    with np.load(path) as a:p=a[split]
    if interior:
        # Pixel centres 0..63, physical edges -0.5 and 63.5 (100 nm per pixel).
        def inside(x):return ((x[:,1:3]>750)&(x[:,1:3]<5550)).all(1)
        t,p=t[inside(t)],p[inside(p)]
    ix,count=match(t,p,n,threshold,early)
    hit=ix>=0
    errors=p[ix[hit],1:4]-t[hit,1:4]
    jac,rec,prec=detection(count)
    lat=float(np.sqrt(np.square(errors[:,:2]).sum(1).mean())) if hit.any() else None
    ax=float(np.sqrt(np.square(errors[:,2]).mean())) if hit.any() and not early else None
    def eff(r,a):return 100-np.hypot(100*(1-jac),a*r) if r is not None else None
    el,ea=eff(lat,1),eff(ax,.5)
    rng=np.random.default_rng(1703)
    ci=np.percentile([detection(count[rng.integers(0,n,n)]) for _ in range(REPLICATES)],[2.5,97.5],axis=0).T
    result=dict(method=method,threshold=float(threshold),xy_only=early,J=jac,recall=rec,precision=prec,
                detection_CI=ci.tolist(),TP=int(hit.sum()),rmse_lat=lat,rmse_ax=ax,eff_lat=el,eff_ax=ea,
                eff_3d=(el+ea)/2 if ea is not None else None)
    return result,(t,p,ix,count)


def validation_grid(t,p,n,cuts,xy_only=False):
    """Evaluate all final cuts, sorting the official gated distances only once per frame."""
    hits=np.zeros(len(cuts),int)
    for gi,pi in zip(indexed(t,16*n),indexed(p,16*n)):
        delta=t[gi,None,1:4]-p[pi,1:4]
        lat=np.square(delta[:,:,:2]).sum(2)
        ok=lat<=250**2
        dist=lat
        if not xy_only:
            ok &= abs(delta[:,:,2])<=500
            dist=lat+delta[:,:,2]**2
        a,b=np.where(ok)
        order=np.argsort(dist[a,b],kind='stable')
        gt_used=np.zeros((len(gi),len(cuts)),bool)
        pred_used=np.zeros((len(pi),len(cuts)),bool)
        eligible=p[pi,9,None]>=cuts
        for i,j in zip(a[order],b[order]):
            take=eligible[j]&~gt_used[i]&~pred_used[j]
            gt_used[i]|=take
            pred_used[j]|=take
        hits+=gt_used.sum(0)
    total=np.array([(p[:,9]>=cut).sum() for cut in cuts])
    return hits/np.maximum(len(t)+total-hits,1)


def precision(t,p,full):
    dims=[1,2,3] if full else [1,2]
    e=p[:,dims]-t[:,dims]
    rmse=np.sqrt(np.mean(e**2,axis=0))
    robust=(np.percentile(e,84.1345,axis=0)-np.percentile(e,15.8655,axis=0))/2
    bound=np.sqrt(np.mean(t[:,np.array(dims)+4]**2,axis=0))
    result=dict(zip(['rmse_'+i for i in 'xyz'],rmse))
    result.update(zip(['width_'+i for i in 'xyz'],robust))
    result.update(zip([f'RMSE / {BOUND} ({i})' for i in 'xyz'],rmse/bound))
    if full:
        sigma=p[:,5:8]
        result.update(zip(['zscore_'+i for i in 'xyz'],np.sqrt(((e/sigma)**2).mean(0))))
        error=p[:,4]-t[:,4]
        result.update(photon_rmse=float(np.sqrt((error**2).mean())),photon_bias=float(np.median(error)),
                      median_abs_rel=float(np.median(abs(error)/t[:,4])),photon_zscore=float(np.sqrt(((error/p[:,8])**2).mean())))
    return result


def paired(a,b,early):
    t,p,ia,ca=a
    _,q,ib,cb=b
    n=len(ca)
    rng=np.random.default_rng(4471)
    draws=rng.integers(0,n,(REPLICATES,n))
    def ci(values):return np.percentile(values,[2.5,97.5],axis=0).tolist()
    res={'jaccard_delta_simcode_minus_decode':float(detection(cb)[0]-detection(ca)[0]),
         'jaccard_delta_CI':ci([detection(cb[i])[0]-detection(ca[i])[0] for i in draws]),'common':{}}
    for label,(lo,hi) in [('all',(100,np.inf))]+[(f'{l}-{h}',(l,h)) for l,h in BINS]:
        keep=(ia>=0)&(ib>=0)&(t[:,4]>=lo)&(t[:,4]<hi)
        if not keep.any():continue
        target=t[keep];pa=p[ia[keep]];pb=q[ib[keep]]
        point=[precision(target,x,not early) for x in [pa,pb]]
        block=(target[:,0]//16).astype(int)
        by=[np.flatnonzero(block==i) for i in range(n)]
        sample=[[],[]]
        for draw in draws:
            ix=np.concatenate([by[i] for i in draw])
            if not len(ix):continue
            for j,x in enumerate((pa,pb)):
                sample[j].append(list(precision(target[ix],x[ix],not early).values()))
        va,vb=map(np.array,sample)
        row={'n':len(target)}
        for j,k in enumerate(point[0]):
            row[k]={name:[float(value),*ci(values)] for name,value,values in [
                ('DECODE',point[0][k],va[:,j]),('SIMCODE',point[1][k],vb[:,j]),
                ('delta',point[1][k]-point[0][k],vb[:,j]-va[:,j])]}
        res['common'][label]=row
    return res


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--detector-only',action='store_true')
    parser.add_argument('--final',action='store_true')
    a=parser.parse_args()
    paths={m:a.folder/(m+'.npz') for m in ('decode','decode-hold','simcode')}
    available={m:p for m,p in paths.items() if p.is_file()}
    settings={}
    for m,p in available.items():
        with np.load(p) as archive:settings[m]=dict(raw=float(archive['raw']),final=float(archive['cut']),validation_J=float(archive['val_J']))
    cuts={m:v['final'] for m,v in settings.items()}
    candidates=[m for m in ('decode','decode-hold') if m in settings]
    best=max(candidates,key=lambda m:settings[m]['validation_J']) if candidates else None
    result={'settings':settings,'selected_decode':best,'CRLB':BOUND}
    for split in ('test','low'):
        outputs={m:evaluate(m,p,split,cuts[m],a.detector_only and m=='simcode') for m,p in available.items()}
        row={m:out[0] for m,out in outputs.items()}
        row['interior']={m:evaluate(m,p,split,cuts[m],a.detector_only and m=='simcode',True)[0] for m,p in available.items()}
        if best and 'simcode' in outputs:
            dec=outputs[best][1]
            if a.detector_only:
                # Early common-emitter metrics use lateral matching for both, separately from DECODE's official 3D row.
                dec=evaluate(best,paths[best],split,cuts[best],True)[1]
            row['paired']=paired(dec,outputs['simcode'][1],a.detector_only)
            di=evaluate(best,paths[best],split,cuts[best],a.detector_only,True)[1]
            si=evaluate('simcode',paths['simcode'],split,cuts['simcode'],a.detector_only,True)[1]
            row['interior']['paired']=paired(di,si,a.detector_only)
        result[split]=row
    if a.final and len(available)==3 and all('paired' in result[s] for s in ('test','low')):
        def passes(row):
            z=row['paired']
            return z['jaccard_delta_CI'][1]>=0 and 'all' in z['common'] and all(
                z['common']['all']['rmse_'+axis]['delta'][1]<=0 and z['common']['all']['width_'+axis]['delta'][1]<=0 for axis in 'xyz')
        result['verdict']='at least as good under the agreed interval rule' if all(passes(result[s]) for s in ('test','low')) else 'criterion not met'
    temp=a.folder/'metrics.tmp'
    temp.write_text(json.dumps(result,indent=1,allow_nan=False));temp.replace(a.folder/'metrics.json')


if __name__=='__main__':
    main()

