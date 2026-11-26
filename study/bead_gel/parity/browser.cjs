/* Run the actual modules on a loopback-only origin. Internal stage exports exist only
 * in this in-memory test bundle; production entry points stay unchanged. */
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { chromium } = require('playwright');
const [root, directory, caseDirectory] = process.argv.slice(2,5).map(p => path.resolve(p));
const torchWeb = path.join(root, 'web');
const esbuild = require(path.join(torchWeb, 'node_modules/esbuild'));
const web = path.resolve(__dirname, '../../../web');
async function main() {
  const bundle = await esbuild.build({
    entryPoints: [path.join(__dirname, 'stages.ts')], bundle: true, write: false, loader: {'.wgsl':'text'},
    alias: {'torch-web': path.join(torchWeb, 'src'), 'torch-dense': path.join(torchWeb, 'src/dense'),
            'sim-web': web},
    plugins: [{name: 'stage-access', setup(build) {
      build.onLoad({filter: /[/\\]dense[/\\]gel\.ts$/}, async args => ({
        contents: fs.readFileSync(args.path, 'utf8') +
          '\nexport {wideModel, detect, isolatedPeaks, referenceDrift, initialPupil, gelPhotometry};',
        loader: 'ts', resolveDir: path.dirname(args.path)
      }));
    }}]
  });
  const server = http.createServer(async (req, res) => {
    if(req.url === '/') return res.end('<script src="/bundle.js"></script>');
    if(req.url === '/bundle.js') {res.setHeader('Content-Type','text/javascript');return res.end(bundle.outputFiles[0].contents);}
    if(req.method==='GET' && ['/movie.tif','/scan.csv'].includes(req.url))
      return fs.createReadStream(path.join(caseDirectory,req.url.slice(1))).pipe(res);
    if(!/^\/[a-z0-9_-]+\.(bin|json)$/.test(req.url)) return res.writeHead(404).end();
    const file=path.join(directory,req.url.slice(1));
    if(req.method==='POST' && req.url.startsWith('/web-')) {
      const chunks=[];for await (const chunk of req)chunks.push(chunk);
      fs.writeFileSync(file,Buffer.concat(chunks));return res.end();
    }
    if(!fs.existsSync(file))return res.writeHead(404).end();
    fs.createReadStream(file).pipe(res);
  });
  await new Promise(r => server.listen(0,'127.0.0.1',r));
  let browser;
  try {
    const flags=['--enable-unsafe-webgpu'];
    const luid=process.argv[5];
    if(luid) flags.push('--use-angle=d3d11','--use-adapter-luid='+luid);
    browser=await chromium.launch({channel:process.env.BROWSER_CHANNEL || 'msedge',args:flags});
    const page=await browser.newPage();
    await page.goto('http://127.0.0.1:'+server.address().port);
    const vendor=await page.evaluate(async()=>{
      const adapter=await navigator.gpu.requestAdapter({powerPreference:'high-performance'});
      return adapter?.info.vendor;
    });
    if(vendor!=='nvidia')throw Error('CUDA comparison requires NVIDIA WebGPU; selected vendor: '+vendor);
    const result=await page.evaluate(()=>window.runParity());
    fs.writeFileSync(path.join(directory,'web-result.json'),JSON.stringify(result));
  } finally {await browser?.close();server.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1});

