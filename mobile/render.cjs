const puppeteer = require('puppeteer-core');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
(async()=>{
  const browser=await puppeteer.launch({executablePath:process.env.CHROME || '/usr/bin/google-chrome',
    args:['--enable-unsafe-swiftshader','--use-angle=swiftshader','--no-sandbox']});
  try {
    const page=await browser.newPage();
    await page.setViewport({width:412,height:915});
    const errors=[];
    page.on('pageerror', e=>errors.push(String(e)));
    page.on('console', m=>console.log(m.text().slice(0,350)));
    await page.goto(pathToFileURL(__dirname+'/android/index.html').href);
    for(const mode of ['sr','linear','native','sr']){
      await page.evaluate(m=>document.querySelector('[data-mode="'+m+'"]').click(), mode);
      const result=await page.evaluate(async()=>{
        const el=id=>document.getElementById(id);
        const gl=el('screen').getContext('webgl2');
        for(let i=0;i<5;i++) await new Promise(requestAnimationFrame);
        const pixels=new Uint8Array(4*640);
        gl.readPixels(0,180,640,1,gl.RGBA,gl.UNSIGNED_BYTE,pixels);
        return {mode:document.querySelector('[aria-pressed=true][data-mode]').dataset.mode,
          note:el('note').textContent, colors:new Set(pixels.filter((v,i)=>i%4===0)).size,
          size:el('size').textContent,error:gl.getError()};
      });
      console.log(result);
      await page.screenshot({path:mode+'.png',fullPage:true});
      assert.equal(result.note,'');
      assert.equal(result.mode,mode);
      assert.equal(result.error,0);
      assert.ok(result.colors>8);
      assert.ok(result.size.startsWith(mode==='native'?'640':'320'));
    }
    await page.click('#rays');
    await page.click('#history');
    await page.select('#height','540');
    await page.waitForFunction(()=>/FPS/.test(document.querySelector('#fps').textContent) &&
      /[0-9]/.test(document.querySelector('#fps').textContent));
    assert.deepEqual(errors,[]);
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
