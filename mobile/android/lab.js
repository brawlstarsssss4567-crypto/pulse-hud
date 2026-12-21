(() => {
  const $=id=>document.getElementById(id);
  const canvas=$('screen'), note=$('note');
  let gl,scene,present,low,sr,mode='sr',paused=false,seed=1,t=0,last=0,raf=0,intervals=[],summary;
  function reset(){
    last=0; intervals=[]; summary=null;
    sr?.reset();
    $('fps').textContent='— FPS'; $('p95').textContent='p95 — мс';
  }
  function stop(){
    cancelAnimationFrame(raf);
    reset();
  }
  function fail(e){
    stop();
    note.textContent='Обработка остановлена. '+e.message;
  }
  function frame(now){
    if(paused||document.hidden||!gl||gl.isContextLost())return;
    try{
      const prior=t;
      if(last && now>last){
        const dt=now-last;
        t+=Math.min(dt,100)*.001;
        intervals.push(dt);
        if(intervals.length>120) intervals.shift();
        if(intervals.length>=20 && (!summary||now-summary.at>=500)){
          const sorted=[...intervals].sort((a,b)=>a-b);
          const fps=1000*sorted.length/sorted.reduce((a,b)=>a+b,0);
          const p95=sorted[Math.ceil(.95*sorted.length)-1];
          summary={at:now,mode,seed,fps,p95_ms:p95,intervals_ms:[...intervals],
            input:[low.w,low.h],output:[canvas.width,canvas.height],rays:$('rays').checked,
            history:mode==='sr'&&$('history').checked,source:'WebView requestAnimationFrame'};
          $('fps').textContent=fps.toFixed(1)+' FPS';
          $('p95').textContent='p95 '+p95.toFixed(1)+' мс';
        }
      }
      last=now;
      PulseGPU.draw(gl,scene,low,{time:t,prior,seed,size:[low.w,low.h],
        jitter:sr?sr.jitter:[0,0],rays:$('rays').checked});
      const image=sr?sr.resolve(low.tex[0],low.tex[1],now,$('history').checked):low.tex[0];
      PulseGPU.draw(gl,present,null,{displaySize:[canvas.width,canvas.height]}, {image});
      raf=requestAnimationFrame(frame);
    }catch(e){fail(e)}
  }
  function resume(){
    stop();
    if(!paused&&!document.hidden) raf=requestAnimationFrame(frame);
  }
  function configure(){
    stop();
    note.textContent='';
    if(!gl||!scene||!present)return;
    try{
      sr?.dispose();sr=null;
      low?.dispose();low=null;
      const h=Number($('height').value),w=h*16/9,k=mode==='native'?1:2;
      canvas.width=w;canvas.height=h;
      low=PulseGPU.target(gl,w/k,h/k,2);
      if(mode==='sr') sr=new PulseMobileSR(gl,w/2,h/2);
      $('size').textContent=low.w+'×'+low.h+' → '+w+'×'+h;
      $('tag').textContent={sr:'Mobile SR ×2',linear:'Linear ×2',native:'Native'}[mode];
      $('history').disabled=!sr;
      document.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===mode)));
      paused=false;
      $('pause').textContent='Пауза';
      resume();
    }catch(e){
      if(mode==='sr'){mode='linear';configure();note.textContent='Pulse ×2 недоступен. '+e.message}
      else fail(e);
    }
  }
  function init(){
    try{
      gl=canvas.getContext('webgl2',{alpha:false,antialias:false,depth:false});
      if(!gl)throw Error('Для сцены нужен WebGL 2.');
      gl.disable(gl.DITHER);
      scene=PulseGPU.program(gl,pulseScene);
      present=PulseGPU.program(gl,`#version 300 es
precision highp float;
uniform highp sampler2D image;
uniform vec2 displaySize;
out vec4 color;
void main(){

  color=vec4(texture(image,gl_FragCoord.xy/displaySize).rgb,1.);
}`);
      configure();
    }catch(e){fail(e)}
  }
  $('exit').onclick=()=>{if(parent!==window)parent.postMessage('pulse-close',location.origin);else history.back()};
  document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{mode=b.dataset.mode;configure()});
  $('next').onclick=()=>{seed++;t=0;configure()};
  for(const key of ['height','history','rays']) $(key).onchange=configure;
  $('pause').onclick=()=>{
    paused=!paused;
    $('pause').textContent=paused?'Продолжить':'Пауза';
    if(paused)cancelAnimationFrame(raf);else resume();
  };
  $('save').onclick=async()=>{
    if(!summary){note.textContent='Сначала дождитесь 20 кадров.';return}
    const data=JSON.stringify(summary,null,2);
    try{await navigator.clipboard.writeText(data);note.textContent='Отчёт скопирован.'}
    catch{note.textContent=data;note.style.overflowWrap='anywhere'}
  };
  canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();stop();low=sr=scene=present=null});
  canvas.addEventListener('webglcontextrestored',init);
  document.addEventListener('visibilitychange',resume);
  window.addEventListener('pagehide',stop);
  init();
})();
