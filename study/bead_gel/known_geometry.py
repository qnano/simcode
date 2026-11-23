"""Diagnostic only: use known bead coordinates/drift/background to isolate pupil-dependent photometry."""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from benchmark import DIAMETER, PIXEL, load_scan
from pattern import estimate


def run(out,gel):
    report=json.loads((out/'modulation.json').read_text())
    n=report['blind']['modulation']['bursts']
    truth=np.load(out/'truth.npz')
    xyz=truth['xyz']; drift=truth['drift_um'][:n]
    raw=tifffile.memmap(out/'movie.tif').reshape(-1,6,gel.SIZE,gel.SIZE)[:n]
    stage=np.loadtxt(out/'scan.csv',delimiter=',',skiprows=1)[::6,1][:n]
    expected=truth['flux'][:n].reshape(6*n,-1)
    result={}
    for mode in ['blind','oracle']:
        pupil={int(j):v for j,v in report[mode]['pupil_waves'].items()}
        bank=gel.optical_bank(.1,pupil)
        flux,visible=gel.photometry(bank,raw,stage,xyz,np.full(len(xyz),6000.),drift,[24.,5.,3.])
        data=dict(xyz=xyz,drift_um=drift,flux=flux.reshape(6*n,-1),usable=np.repeat(visible,6,axis=0))
        error=(data['flux']-expected)/expected.mean(0)
        result[mode]=dict(photon_rms=float(np.sqrt(np.mean(error[data['usable']]**2))),
                          modulation=estimate(data,PIXEL,DIAMETER,report['sample']))
    (out/'known_geometry.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--torch-psf',type=Path,required=True)
    p.add_argument('run',type=Path)
    a=p.parse_args();run(a.run,load_scan(a.torch_psf))
