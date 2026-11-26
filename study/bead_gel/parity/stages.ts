import {TiffMovie} from 'torch-web/io/tiff';
function scanSchedule(text: string, frames: number) {
    const [header, ...lines] = text.trim().split(/\r?\n/);
    const names = header.trim().split(',').map(s => s.trim());
    const cols = ['frame', 'nominal_focus_um', 'condition', 'scan_index'].map(s => names.indexOf(s));
    if (cols.some(i => i < 0) || lines.length !== frames || frames % 6)
        throw Error('Supply a scan.csv with one row per TIFF exposure and the columns frame, nominal_focus_um, condition, scan_index.');
    const stage: number[] = [], scanIndex: number[] = [];
    for (let t = 0; t < frames; t++) {
        const fields = lines[t].split(',');
        const [frame, z, c, i] = cols.map(k => fields[k]?.trim() ? Number(fields[k]) : NaN);
        if (frame !== t || c !== t % 6 || !Number.isFinite(z) || !Number.isInteger(i))
            throw Error('Invalid six-exposure schedule at frame ' + t + '.');
        if (c === 0) {
            stage.push(z);
            scanIndex.push(i);
        }
        else if (z !== stage.at(-1) || i !== scanIndex.at(-1))
            throw Error('Focus must be fixed during each six-exposure burst.');
    }
    // Python benchmarks fit the first sweep, including interleaved reference bursts.
    let last: number | undefined, sign = 0, end = stage.length, lastOrdinary = -1;
    for (let t = 0; t < stage.length; t++)
        if (scanIndex[t] >= 0) {
            const direction = last === undefined ? 0 : Math.sign(stage[t] - last);
            if (sign && direction !== sign) {
                end = lastOrdinary + 1;
                break;
            }
            if (direction)
                sign = direction;
            last = stage[t];
            lastOrdinary = t;
        }
    if (scanIndex.slice(0, end).filter(i => i >= 0).length < 5)
        throw Error('A gel fit needs at least five distinct focus planes.');
    return { stage: stage.slice(0, end), scanIndex: scanIndex.slice(0, end) };
}
import {illuminationSeeds} from 'sim-web/gel-seeds';
import {getDevice} from 'torch-web/gpu/device';
import {detect, isolatedPeaks, referenceDrift, initialPupil, wideModel, gelPhotometry} from 'torch-dense/gel';
import {gelPattern} from 'sim-web/gel-pattern';
import {gelImageDepth} from 'sim-web/gel-depth';

async function read(name:string) {
  const res=await fetch('/'+name+'.bin');
  if(!res.ok) throw Error(name);
  return new Float32Array(await res.arrayBuffer());
}
async function write(name:string,values:Float32Array) {
  const response=await fetch('/web-'+name+'.bin',{method:'POST',body:values});
  if(!response.ok) throw Error(name);
}
window.runParity=async()=>{
  const {device,info}=await getDevice();
  if(info.isFallback) throw Error('A hardware WebGPU adapter is required.');
  const f=await (await fetch('/fixture.json')).json();
  const frames=await read('frames'), scan={width:64,height:64,stage:f.stage,scanIndex:f.stage.map((_,i)=>i),frames};
  const tif=await TiffMovie.open([await (await fetch('/movie.tif')).blob()]);
  const schedule=scanSchedule(await (await fetch('/scan.csv')).text(),tif.n);
  const raw=await tif.read(0,schedule.stage.length*6), full={...scan,...schedule,frames:raw};
  const means=new Float32Array(raw.length/6),n=64*64;
  for(let t=0;t<schedule.stage.length;t++)for(let c=0;c<6;c++)for(let p=0;p<n;p++)
    means[t*n+p]+=raw[(6*t+c)*n+p]/6;
  await write('raw',raw);
  await write('means',means);
  const seeds=detect(full,means), prominent=isolatedPeaks(full,means);
  const settings={optics:f.optics,diameterUm:.1};
  const init=await initialPupil(device,full,means,seeds,settings);
  const point=await wideModel.opticalBank(device,{...settings,diameterUm:0},f.coeff);
  await write('point',point);
  const finite=await wideModel.opticalBank(device,settings,f.coeff);
  await write('sphere',finite);
  // Pass the CUDA table byte-for-byte to isolate the compute shaders from optics.
  const bank=await read('bank'), render=wideModel.gpuScene(device,scan);
  const observed=await read('observed');
  const packed=await render(bank,f.beads,f.driftPx,Float64Array.from(f.bg),true,observed);
  await write('scene',packed);
  // Reproduce the pupil block's actual one-sided .002-wave optical perturbations.
  const columns=[];
  for(let i=0;i<f.coeff.length;i++){
    const pert=f.coeff.slice();pert[i]+=.002;
    const shifted=await wideModel.opticalBank(device,settings,pert);
    const derivative=shifted.map((v,j)=>(v-finite[j])/.002);
    columns.push(await render(derivative,f.beads,f.driftPx,Float64Array.from(f.bg),false));
  }
  await write('pupil-jacobian',Float32Array.from(columns.flatMap(c=>Array.from(c))));
  const flux=await gelPhotometry(device,scan,bank,f.beads,f.driftPx,packed.subarray(0,observed.length));
  await write('flux',Float32Array.from(flux.flatMap(row=>Array.from(row))));
  const nativeMu=await render(finite,f.beads,f.driftPx,Float64Array.from(f.bg),true);
  const nativeFlux=await gelPhotometry(device,scan,finite,f.beads,f.driftPx,nativeMu);
  await write('native-scene',nativeMu);
  await write('native-flux',Float32Array.from(nativeFlux.flatMap(row=>Array.from(row))));
  const edgeZ=[-13,-12.85,-12.8,0,12.7,12.75,12.85];
  const edgeScene=wideModel.gpuScene(device,{...scan,stage:edgeZ});
  const edgeBeads=[{x:-.7,y:-.7,z:0,photons:1200},{x:63.8,y:63.8,z:0,photons:1900}];
  await write('edge',await edgeScene(bank,edgeBeads,edgeZ.map(()=>[0,0,0]),new Float64Array(edgeZ.length),false));
  const patternFlux=await read('trace');
  const sideband=illuminationSeeds(full,settings,f.beads,f.fullDrift.map(d=>[d[0]/f.optics.pixel_um,d[1]/f.optics.pixel_um,d[2]]),finite);
  const model=gelPattern({beads:f.beads,drift:f.fullDrift,flux:Array.from({length:f.fullStage.length*6},
    (_,i)=>patternFlux.subarray(i*f.beads.length,(i+1)*f.beads.length))},full,settings,false);
  const power=[0,1].map(axis=>gelImageDepth(scan,settings,axis,f.k[axis],f.transfer[axis]));
  return {info,schedule,sidebandCount:sideband?.length??0,detected:seeds.map(b=>[b.x,b.y,b.z]),prominent:prominent.length,
          referenceDrift:referenceDrift(full,means),initialPupil:init,pattern:model,power};
};

