(() => {
  const $=id=>document.getElementById(id);
  const canvas=$('screen'), note=$('note');
  let gl,scene,present,low,sr,mode='sr',paused=false,seed=1,t=0,last=0,raf=0,intervals=[],summary;
  const opts=new URLSearchParams(location.search);
  if(opts.get('sr')==='0')mode='native';
  if(opts.get('engine')==='linear')mode='linear';
  let policy=opts.get('policy')||'custom',slow=0;
  let cap=policy==='battery_saver'?24:policy==='thermal_shield'?30:0;
  for(const key of ['rays','soft','history','compare'])if(opts.has(key))$(key).checked=opts.get(key)==='1';
  if(['360','540','720','1080'].includes(opts.get('h')))$('height').value=opts.get('h');
  let paint=null,eligible=[],sent=0;
  function reset(){
    slow=0;last=0; intervals=[];eligible=[]; sent=0; summary=null;
    sr?.reset();
    $('actual').textContent=''; $('fps').textContent='— FPS'; $('p95').textContent='p95 — мс';
  }
  function stop(){
    cancelAnimationFrame(raf);
    reset();
  }
  function fail(e){
    stop();paint=null;paused=true;
    note.textContent='Обработка остановлена. '+e.message;
  }
  function frame(now){
    if(paused||document.hidden||!gl||gl.isContextLost())return;
    if(cap&&last&&now-last<1000/cap-.6){raf=requestAnimationFrame(frame);return}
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
          summary={at:now,policy,mode,seed,fps,p95_ms:p95,intervals_ms:[...intervals],
            input:[low.w,low.h],output:[canvas.width,canvas.height],softLight:$('rays').checked&&$('soft').checked,rays:$('rays').checked,
            history:mode==='sr'&&$('history').checked,source:'WebView requestAnimationFrame'};
          $('fps').textContent=fps.toFixed(1)+' FPS';
          $('p95').textContent='p95 '+p95.toFixed(1)+' мс';
        }
      }
      last=now;
      PulseGPU.draw(gl,scene,low,{time:t,prior,seed,size:[low.w,low.h],
        jitter:sr?sr.jitter:[0,0],softLight:$('rays').checked&&$('soft').checked,rays:$('rays').checked});
      const offset=sr?sr.jitter:[0,0];
      const image=sr?sr.resolve(low.tex[0],low.tex[1],now,$('history').checked):low.tex[0];
      paint=()=>PulseGPU.draw(gl,present,null,{displaySize:[canvas.width,canvas.height],offset,split:sr&&$('compare').checked?Number($('split').value)/100:-1}, {image,raw:low.tex[0]});
      paint();
      if(intervals.length){
        eligible.push(sr?.historyEligible?1:0);
        if(eligible.length>120)eligible.shift();
      }
      if(summary && sent!==summary.at){
        if(gl.isContextLost()||gl.getError()!==gl.NO_ERROR)throw Error('Ошибка WebGL. Смените режим или уменьшите разрешение.');
        sent=summary.at;
        summary.reused=eligible.reduce((a,b)=>a+b,0);
        const sample={v:1,mode,height:canvas.height,at:Date.now(),fps:summary.fps,p95:summary.p95_ms,
          frames:intervals.length,reused:summary.reused,rays:summary.rays,soft:summary.softLight};
        if(parent!==window)parent.postMessage({type:'pulse-sample',sample},location.protocol==='file:'||location.origin==='null'?'*':location.origin);
        $('actual').textContent=(sr?'Pulse ×2':mode==='native'?'Нативный':'Линейный')+' · '+(sample.soft?'мягкие тени':sample.rays?'жёсткие тени':'без лучей')+(sr?' · история доступна '+sample.reused+'/'+sample.frames:'');
        if(policy==='ai_adaptive'&&intervals.length>=45){
          slow=sample.fps<52?slow+1:0;
          if(slow>=2){
            const h=Number($('height').value);
            if(h>360||$('rays').checked){
              if(h>360)$('height').value=h>540?'540':'360';else $('rays').checked=false;
              configure();note.textContent='Адаптация к нагрузке · '+$('size').textContent;return;
            }
          }
        }
      }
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
      $('history').disabled=$('compare').disabled=!sr;
      $('soft').disabled=!$('rays').checked;
      $('splitter').hidden=!sr||!$('compare').checked;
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
uniform vec2 displaySize,offset;
uniform float split;
uniform highp sampler2D raw;
out vec4 color;
void main(){

  vec2 uv=gl_FragCoord.xy/displaySize;
  vec3 c=uv.x<split?texture(raw,uv-offset*2./displaySize).rgb:texture(image,uv).rgb;
  color=vec4(abs(uv.x-split)*displaySize.x<1.6?vec3(1.,.55,.25):c,1.);
}`);
      configure();
    }catch(e){fail(e)}
  }
  $('exit').onclick=()=>{if(parent!==window)parent.postMessage('pulse-close',location.origin);else history.back()};
  document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{policy='custom';cap=0;mode=b.dataset.mode;configure()});
  $('next').onclick=()=>{seed++;t=0;configure()};
  for(const key of ['height','history','rays','soft']) $(key).onchange=()=>{policy='custom';cap=0;configure()};
  $('split').oninput=()=>{if(paused&&paint&&!gl.isContextLost())paint()};
  $('compare').onchange=()=>{
    $('splitter').hidden=!sr||!$('compare').checked;
    $('split').oninput();
  };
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
  canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();stop();paint=null;note.textContent='Графический контекст потерян. Ожидание восстановления…';low=sr=scene=present=null});
  canvas.addEventListener('webglcontextrestored',init);
  document.addEventListener('visibilitychange',resume);
  window.addEventListener('pagehide',stop);
  init();
})();
