// Shared by the dashboard and iframe. Only accept observations from the open studio.
(() => {
 const key='forge.lastRun.v1';
 let last;
 const valid=r=>r&&r.v===1&&['sr','linear','native'].includes(r.mode)&&[360,540,720,1080].includes(r.height)&&Number.isFinite(r.at)&&r.at>0&&r.at<=Date.now()+10000&&Number.isFinite(r.fps)&&r.fps>0&&Number.isFinite(r.p95)&&r.p95>0&&Number.isInteger(r.frames)&&r.frames>=20&&Number.isInteger(r.reused)&&r.reused>=0&&r.reused<=r.frames&&typeof r.soft==='boolean'&&typeof r.rays==='boolean';
 try {const saved=JSON.parse(localStorage.getItem(key));if(valid(saved))last=saved}catch{}
 const describe=r=>{
  if(!r)return 'Пока нет замеров. Запустите сцену и дождитесь появления FPS.';
  const h=r.height,w=h*16/9;
  return [new Date(r.at).toLocaleString('ru-RU'),{sr:'Pulse ×2',linear:'Линейный',native:'Нативный'}[r.mode]+' · '+(r.mode==='native'?'':w/2+'×'+h/2+' → ')+w+'×'+h,
   r.rays?(r.soft?'Лучи и мягкие тени':'Лучи и жёсткие тени'):'Лучи выключены',
   r.fps.toFixed(1)+' FPS · p95 '+r.p95.toFixed(1)+' мс',
   'История доступна для '+r.reused+' из '+r.frames+' кадров'].join('\n');
 };
 function paint(){
  document.querySelectorAll('[data-last-run]').forEach(node=>node.textContent=describe(last));
 }
 window.addEventListener('message',e=>{
   const f=document.querySelector('#stage iframe');
   if(!f||e.source!==f.contentWindow||!(e.origin===location.origin||(location.protocol==='file:'&&e.origin==='null')))return;
   if(e.data?.type!=='pulse-sample'||!valid(e.data.sample))return;
   last=e.data.sample;
   try{localStorage.setItem(key,JSON.stringify(last))}catch{}
   paint();
 });
 window.PulseSession=Object.freeze({paint,describe:()=>describe(last),clear(){last=null;try{localStorage.removeItem(key)}catch{}paint()}});
})();
