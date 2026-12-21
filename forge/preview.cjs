const puppeteer=require('puppeteer-core'),http=require('node:http'),fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve('../pulsehud_work/www');
const server=http.createServer((req,res)=>{
 let file=path.resolve(root,'.'+new URL(req.url,'http://localhost').pathname);
 if(file===root)file+='/index.html';
 if(!file.startsWith(root+'/')||!fs.existsSync(file)||!fs.statSync(file).isFile()){res.writeHead(404);res.end();return}
 res.setHeader('content-type',({js:'application/javascript',css:'text/css',html:'text/html',svg:'image/svg+xml'})[file.split('.').pop()]||'application/octet-stream');
 fs.createReadStream(file).pipe(res);
});
(async()=>{
 server.listen(0,'127.0.0.1');
 const browser=await puppeteer.launch({executablePath:'/usr/bin/google-chrome',args:['--no-sandbox','--enable-unsafe-swiftshader','--use-angle=swiftshader']});
 try{
 const errors=[];
 for(const width of [360,412,320,768]){
 const p=await browser.newPage();
 p.on('pageerror',e=>{errors.push(e.message);console.error(e.stack)});
 await p.setViewport({width,height:width===360?780:860});
 if(width===360)await p.evaluateOnNewDocument(()=>{
   const permissions={onboardingComplete:true,telemetryConsentGranted:true,sensorConsentGranted:true};
   const profile={supported:true,manufacturer:'Test',model:'Fixture',androidRelease:'17',apiLevel:37,supportedAbis:['arm64-v8a'],displayWidthPx:1080,displayHeightPx:2340,refreshRateHz:120};
   const t=new Proxy({getDeviceTelemetry:async()=>({profile,batteryLevel:53,memoryAvailableBytes:1800000000,memoryTotalBytes:8000000000}),getPermissionState:async()=>permissions,getSensorSnapshot:async()=>({streaming:true,sensors:[{name:'Live',type:1,values:[1,2,3]},...Array.from({length:50},(_,i)=>({name:'Aux '+i,type:100+i}))]}),setSensorStreaming:async v=>({streaming:v.enabled})},{get:(obj,key)=>obj[key]|| (async()=>({}))});
   window.Capacitor={Plugins:{PulseTelemetry:t},isNativePlatform:()=>true,getPlatform:()=>'android'};
 });
 await p.goto('http://127.0.0.1:'+server.address().port+'/');
 const wait=ms=>new Promise(r=>setTimeout(r,ms));
 await wait(850);
 const capture=async k=>{
 await wait(510);
 const dims=await p.evaluate(()=>[document.documentElement.scrollWidth,innerWidth,document.querySelector('.page.active')?.id,document.querySelector('#appStatus')?.textContent]);
 console.log(k,dims);
 if(width===360||k==='overview')await p.screenshot({path:k+width+'.png'});
 if(dims[0]>width+1)errors.push('overflow '+k+width);
 };
 for(const k of ['overview','modes','overlay','device','studio']){
 await p.click('#dock [data-go="'+k+'"]');await capture(k);
 if(k==='device'&&width===360){
 const info=await p.evaluate(()=>[document.querySelector('#platformInfo').textContent,document.querySelector('#sensorList').childElementCount]);
 console.log(info);if(!info[0].includes('Fixture')||info[1]!==1)errors.push('profile or sensors');
 }
 }
 if(width===360){
 await p.click('#launch');
 await wait(1400);
 const frame=await p.waitForFrame(f=>f.url().includes('hephaestus/index'),{timeout:8000});
 console.log(await frame.evaluate(()=>[document.querySelector('#note').textContent,document.querySelector('#size').textContent]));
 await frame.click('label:has(#compare)');
 await wait(600);await p.screenshot({path:'compare.png'});
 await p.waitForFunction(()=>document.querySelector('[data-last-run]').textContent.includes('FPS'),{timeout:18000});
 await frame.click('#exit');await p.waitForSelector('#stage',{hidden:true});
 await p.click('#pulseGraphicsOpen');await capture('graphics');
 assert.equal(await p.evaluate(()=>document.querySelector('[data-feature]').closest('section').hidden),true);
 assert.equal(await p.evaluate(()=>document.querySelector('#pulseGraphicsModelLoad').hidden),true);
 await p.click('.pulse-graphics-close');
 await p.select('#policy','black_hole_max');
 await p.click('#launch');
 const fast=await p.waitForFrame(f=>f.url().includes('policy=black_hole_max'),{timeout:8000});
 await fast.waitForFunction(()=>document.querySelector('#actual')?.textContent.includes('Линейный'),{timeout:15000});
 assert.equal(await fast.evaluate(()=>document.querySelector('#rays').checked),false);
 await fast.click('#exit');await p.waitForSelector('#stage',{hidden:true});
 await p.click('#pulseAiLabOpen');await capture('ai');await p.click('.pai-close');
 await p.evaluate(()=>document.querySelector('.app-shell').scrollTop=0);await p.click('.topbar [data-go="tuning"]');await capture('settings');
 await p.click('.topbar [data-go="news"]');await capture('news');
 }
 await p.close();
 }
 const offline=await browser.newPage();
 offline.on('pageerror',e=>{errors.push(e.message);console.error(e.stack)});
 await offline.goto(require('node:url').pathToFileURL(path.resolve('../Hephaestus-Preview.html')).href);
 await offline.waitForSelector('#dock',{timeout:6000});
 await offline.click('#dock [data-go=studio]');
 await offline.waitForSelector('#launch',{visible:true,timeout:6000});
 await offline.click('#launch');
 const demo=await offline.waitForFrame(f=>f.url()==='about:srcdoc',{timeout:8000});
 await demo.waitForFunction(()=>document.querySelector('#size')?.textContent.includes('640'),{timeout:8000});
 await demo.click('#exit');await offline.waitForSelector('#stage',{hidden:true,timeout:8000});
 assert.deepEqual(errors,[]);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>server.close());
