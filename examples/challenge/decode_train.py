"""Run the official acquisition trainer; keep milestone copies of the last epoch weights."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from decode.neuralfitter.train import live_engine
from decode.utils.checkpoint import CheckPoint

ROOT = Path(os.environ['R'])
DATA = Path('/mnt/data/decode-smlm')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--hold',action='store_true')
    options = parser.parse_args()
    smoke = options.smoke
    name = 'decode-hold' if options.hold else 'decode'
    out = ROOT/('smoke' if smoke else '.')/name
    out.mkdir(exist_ok=False)
    p = yaml.safe_load((DATA/'param_lsnr_3d_as.yaml').read_text())
    p['InOut'].update(calibration_file=str(DATA/'spline_calibration_3d_as_3dcal.mat'), experiment_out=str(out))
    hp=p['HyperParameter']
    hp['epochs']=2 if smoke else 1001  # 1000 training epochs plus validation-only epoch zero
    if smoke:
        hp['pseudo_ds_size']=130
        p['TestSet']={'test_size':35}
    path=out/'input.yaml'
    path.write_text(yaml.safe_dump(p))
    torch.manual_seed(721); np.random.seed(721)
    setup=live_engine.setup_trainer
    def trainer(*args):
        param=args[-1]
        components = setup(*args)
        optimizer = components[4]
        if options.hold:
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s: 1. if s<500 else .5**(1+(s-500)//100))
            components = (*components[:6],scheduler,*components[7:])
        else:
            scheduler = components[6]
            assert type(scheduler) is torch.optim.lr_scheduler.StepLR and (scheduler.step_size,scheduler.gamma)==(10,.9)
        saved, = out.glob('*/param_run.yaml')
        cfg=yaml.safe_load(saved.read_text())
        if options.hold:
            cfg['HyperParameter'].update(learning_rate_scheduler='LambdaLR',
                learning_rate_scheduler_param=dict(hold_epochs=500,step_every=100,gamma=.5))
            saved.write_text(yaml.safe_dump(cfg))
        saved_hp=yaml.safe_load(saved.read_text())['HyperParameter']
        assert saved_hp['learning_rate_scheduler']==type(scheduler).__name__
        assert optimizer.param_groups[0]['lr']==saved_hp['opt_param']['lr']==.0006
        print('Effective scheduler:',type(scheduler).__name__,scheduler.state_dict(),
              'param_run:',saved_hp['learning_rate_scheduler'],saved_hp['learning_rate_scheduler_param'],flush=True)
        grid = components[5]._offset2coord
        grid._bin_ctr_x = grid._bin_ctr_x.to(param.Hardware.device)
        grid._bin_ctr_y = grid._bin_ctr_y.to(param.Hardware.device)
        return components
    live_engine.setup_trainer=trainer
    original=CheckPoint.dump
    def capture(self,model,optim,lr_sched,*args,step,**kw):
        original(self,model,optim,lr_sched,*args,step=step,**kw)
        with (out/'progress.jsonl').open('a') as f:
            f.write(json.dumps(dict(epoch=step,lr=optim['param_groups'][0]['lr'],time=time.time()))+'\n')
        if step in (63,125,250,500,1000) or (smoke and step==1):
            target=out/f'epoch-{step}.pt'
            torch.save(model,target.with_suffix('.tmp'));target.with_suffix('.tmp').replace(target)
    CheckPoint.dump=capture
    live_engine.live_engine_setup(str(path),no_log=False,num_worker_override=2,log_folder=str(out/'tb'))


if __name__=='__main__':
    main()

