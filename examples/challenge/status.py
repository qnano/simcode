"""Score stable checkpoints on their assigned GPU; publish interim metrics and progress atomically."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

R=Path(os.environ['R'])
HERE=Path(__file__).parent
BUDGETS=[1,2,4,8,16]
EPOCHS=[63,125,250,500,1000]
STEPS=[15259,30518,21035,82070,204141]


def infer(method,i,dest,emitter_step=None):
    det=R/'simcode/detector'
    if method=='simcode' and (det/'final.pt').exists() and last(R/'simcode/emitter/log.jsonl').get('step',0)<1000:
        return False
    if method.startswith('decode'):
        ck=R/method/f'epoch-{EPOCHS[i]}.pt'
        cmd=[os.environ['DPY'],str(HERE/'predict.py'),'decode',str(dest),'--model',str(ck)]
    else:
        ck=(det if i<2 else R/'simcode/emitter')/f'ckpt_{emitter_step or STEPS[i]}.pt'
        cmd=[sys.executable,str(HERE/'predict.py'),method,str(dest),'--detector',str(ck if i<2 else det/'final.pt')]
        if i>=2:cmd+=['--model',str(ck)]
    if not ck.exists():return False
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='1' if method.startswith('decode') else '2')
    subprocess.run(cmd,env=env,check=True)
    return True


def last(path):
    if not path.exists():return {}
    for line in reversed(path.read_text().splitlines()):
        try:return json.loads(line)
        except ValueError:continue
    return {}


def render():
    lines=['# Challenge comparison','',time.strftime('%Y-%m-%d %H:%M %Z'),'']
    for name in ('decode-queue','decode','decode-hold','simcode-launch','emitter','status'):
        pid=R/(name+'.pid')
        if pid.exists():lines.append(f'- {name} PID {pid.read_text().strip()}')
    state=R/'simcode-launch.state'
    if state.exists():lines+=['- '+state.read_text().strip()]
    for name,path in [('DECODE StepLR','decode/progress.jsonl'),('DECODE hold','decode-hold/progress.jsonl'),('Detector','simcode/detector/log.jsonl'),('Emitter','simcode/emitter/log.jsonl')]:
        row=last(R/path)
        state='step '+str(row['step']) if 'step' in row else 'epoch '+str(row['epoch']) if 'epoch' in row else 'pending'
        lines.append(f'- {name} — {state}')
    lines+=['','DECODE StepLR multiplies 6e-4 by 0.9 every 10 epochs. DECODE hold uses 6e-4 for 500 epochs, then halves every 100. The emitter holds 1e-5 for 102,071 updates, then halves every 20,414.']
    emitter_log=R/'simcode/emitter/log.jsonl'
    if emitter_log.exists():
        with emitter_log.open() as f:
            for line in f:
                if not line.endswith('\n'):break
                entry=json.loads(line)
                if entry['step']>1000:break
                if entry['step']!=1000 or 'profile_seconds' not in entry:continue
                lines+=['',f"First 1,000 emitter updates took {entry['elapsed_seconds']/1000:.4f} s/step. Simulator / detector and matching / forward, backward and optimizer seconds per step: "+' / '.join(f'{v/1000:.4f}' for v in entry['profile_seconds'])+'.',
                        '','| Centre photons | Second-pass matches | Seeded | All labels | Seeded share |','|---|---:|---:|---:|---:|']
                for band,m,s,n in zip(('100–249','250–499','500–999','1000–1499','1500–1999','≥2000'),entry.get('second_pass_counts',['—']*6),entry['seeded_counts'],entry['label_counts']):
                    share = f'{s/n:.2%}' if n else '—'
                    lines.append(f'| {band} | {m} | {s} | {n} | {share} |')
    lines+=['','Training budgets count supervised pixels. DECODE uses 9,984 samples per full epoch after drop-last (15.9744 Gpx at epoch 1,000). SIMCODE uses 40,000 detector and 204,141 emitter updates (16.000024576 Gpx).']
    lines+=['','Frozen 64×64 validation movies select both DECODE cuts, the SIMCODE cutoff, and the DECODE schedule by whole-frame Jaccard. The same settings apply to both test densities. At 1 and 2 Gpx SIMCODE has only a detector and uses lateral-only matching. The precision reference is the Poisson bound without EMCCD excess noise. Each metrics.json contains whole-frame and >8 px interior results and paired movie-bootstrap intervals.','',
            '| Nominal Gpx | Set | Method | Proposal / final cut | Jaccard | Recall | Precision | Lateral / axial RMSE nm | Lateral / axial / 3D efficiency % |',
            '|---:|---|---|---:|---:|---:|---:|---|---|']
    def fmt(v):return '—' if v is None else f'{v:.3f}'
    for budget in BUDGETS:
        path=R/'results'/f'{budget}G'/'metrics.json'
        if not path.exists():continue
        metrics=json.loads(path.read_text())
        for split in ('test','low'):
            for method in ('decode','decode-hold','simcode'):
                v=metrics[split].get(method)
                if v:
                    lines.append('| '+' | '.join([str(budget),split,method,fmt(metrics['settings'][method]['raw'])+' / '+fmt(v['threshold']),*[fmt(v[k]) for k in ('J','recall','precision')],
                                        ' / '.join(fmt(v[k]) for k in ('rmse_lat','rmse_ax')),
                                        ' / '.join(fmt(v[k]) for k in ('eff_lat','eff_ax','eff_3d'))])+' |')
        if 'verdict' in metrics:lines+=['','16 Gpx verdict — '+metrics['verdict']]
    for budget in BUDGETS:
        path=R/'results'/f'{budget}G'/'metrics.json'
        if path.exists():lines+=['',f'[{budget} Gpx per-bin metrics and paired intervals](results/{budget}G/metrics.json)']
    for p in sorted((R/'results').glob('emitter-*/metrics.json')):
        lines+=['',f'[{p.parent.name} metrics]({p.relative_to(R).as_posix()})']
    tmp=R/'status.tmp';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(R/'status.md')


def main():
    while True:
        render()
        if not (R/'protocol64/frozen').exists() or not (R/'protocol64/bounds.ready').exists():
            time.sleep(30);continue
        for i,budget in enumerate(BUDGETS):
            d=R/'results'/f'{budget}G';d.mkdir(parents=True,exist_ok=True)
            for method in ('decode','decode-hold','simcode'):
                dest=d/(method+'.npz')
                if not dest.exists():infer(method,i,dest)
            files=list(d.glob('*.npz'));out=d/'metrics.json'
            if files and (not out.exists() or max(p.stat().st_mtime_ns for p in files)>out.stat().st_mtime_ns):
                cmd=[sys.executable,str(HERE/'score.py'),str(d)]
                if i<2:cmd+=['--detector-only']
                if budget==16:cmd+=['--final']
                subprocess.run(cmd,check=True);render()
        for ck in sorted((R/'simcode/emitter').glob('ckpt_*.pt')):
            step=int(ck.stem.split('_')[1])
            if step in STEPS[2:]:continue
            folder=R/'results'/f'emitter-{step:06}';folder.mkdir(exist_ok=True)
            if (folder/'metrics.json').exists():continue
            dest=folder/'simcode.npz'
            if not dest.exists():infer('simcode',2,dest,emitter_step=step)
            subprocess.run([sys.executable,str(HERE/'score.py'),str(folder)],check=True);render()
        if (R/'results/16G/metrics.json').exists() and 'verdict' in json.loads((R/'results/16G/metrics.json').read_text()):break
        time.sleep(45)


if __name__=='__main__':main()

