(() => {
 const $=s=>document.querySelector(s), id=s=>document.getElementById(s);
 const paths={
 home:'M3 11 12 3 21 11V21H15V14H9V21H3Z',
 modes:'M2 12H7L10 4L14 20L17 12H22',
 studio:'M12 2 22 7.5 12 13 2 7.5Z M2 12 12 17.5 22 12 M2 16.5 12 22 22 16.5',
 overlay:'M4 3H9M4 3V8M20 3H15M20 3V8M4 21H9M4 21V16M20 21V16M20 21H15M8 12H16M12 8V16',
 device:'M7 2H17Q19 2 19 4V20Q19 22 17 22H7Q5 22 5 20V4Q5 2 7 2M10 18H14',
 tuning:'M3 6H7M11 6H21M3 17H13M17 17H21M11 6A2 2 0 1 1 7 6A2 2 0 1 1 11 6M17 17A2 2 0 1 1 13 17A2 2 0 1 1 17 17',
 charts:'M3 20V13M9 20V4M15 20V9M21 20V2',
 arrow:'M4 12H20M13 5L20 12 13 19',
 news:'M12 2Q12 12 2 12Q12 12 12 22Q12 12 22 12Q12 12 12 2',
 close:'M6 6 18 18M6 18 18 6',
 back:'M20 12H4M11 5 4 12 11 19'
 };
 const icon=k=>'<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+paths[k]+'"/></svg>';
 const btn=(k,label)=>'<button data-go="'+k+'" aria-label="'+label+'">'+icon(k==='overview'?'home':k)+'<span>'+label+'</span></button>';
 const navigate=k=>$('[data-tab="'+k+'"]')?.click();
 function load(k,def){try{return JSON.parse(localStorage.getItem('forge.'+k))??def}catch{return def}}
 function save(k,v){try{localStorage.setItem('forge.'+k,JSON.stringify(v))}catch{}}
 function init(){
 document.body.classList.add('forge');
 $('.brand').innerHTML='<svg width="36" height="36" viewBox="0 0 36 36" aria-hidden="true"><path fill="currentColor" d="M1 22 12 3H21L10 22ZM11 33 23 12H32L20 33Z"/><path fill="#fff" d="M21 9 25 3H34L30 9Z"/></svg><strong>PULSE</strong>';
 $('.brand').onclick=e=>{e.preventDefault();navigate('overview')};
 $('.topbar-right').insertAdjacentHTML('beforeend',btn('news','Что нового')+btn('tuning','Настройки'));
 document.body.insertAdjacentHTML('beforeend','<nav id="dock" aria-label="Разделы">'+[['overview','Обзор'],['modes','Режимы'],['studio','Студия'],['overlay','HUD'],['device','Система']].map(([k,l])=>btn(k,l)).join('')+'</nav>');
 const overview=id('page-overview'), metrics=id('metricsGrid');
 const hero='<div class="eclipse"><div class="orbit"><canvas aria-hidden="true"></canvas></div><div class="ember"></div><div class="hero-copy"><small>ПУЛЬС СИСТЕМЫ</small><h1>Hephaestus</h1><div id="session"></div><button class="ignite" data-go="studio">Открыть студию '+icon('arrow')+'</button></div></div>';
 overview.insertAdjacentHTML('afterbegin',hero+'<div class="section-title"><h2>Мониторинг</h2>'+btn('charts','Графики')+'</div>');
 paintCorona($('.orbit canvas'));
 if($('.pwn-art')){const copy=document.createElement('canvas');copy.width=900;copy.height=720;copy.getContext('2d').drawImage($('.orbit canvas'),0,0);$('.pwn-art').append(copy)}
 id('session').append($('.session-pill'));
 const tiles=['WebView','Кадр','Заряд','Свободно'];
 metrics.querySelectorAll('.metric-card').forEach((el,i)=>{
 el.querySelector('.metric-top > span').textContent=tiles[i];
 el.style.setProperty('--delay',i*44+'ms');
 });
 metrics.insertAdjacentHTML('afterend','<button class="current" data-go="modes">'+icon('modes')+'<span><small>Профиль Astra</small><b id="activeMode"></b></span>'+icon('arrow')+'</button>');
 const sync=()=>id('activeMode').textContent=id('astraActiveName').textContent;
 sync();new MutationObserver(sync).observe(id('astraActiveName'),{childList:true,subtree:true,characterData:true});
 overview.append($('.scene-panel'));
 const studio=id('page-studio');
 studio.innerHTML=`<div class="page-heading"><div><p class="eyebrow">HEPHAESTUS / GPU</p><h1>Студия графики</h1></div></div>
 <div class="studio-art"><div class="glass"></div><div class="glass second"></div><div class="stage-copy"><small>WEBGL 2</small><h2>Свет и детали</h2><p>Интерактивная сцена</p></div></div>
 <section class="panel controls">
 <label class="quality">Режим<select id="policy"><option value="custom">Вручную</option><option value="black_hole_max">Максимум FPS</option><option value="competitive">Соревнование</option><option value="balanced">Баланс</option><option value="ai_adaptive">Адаптивный</option><option value="thermal_shield">Защита от нагрева</option><option value="battery_saver">Экономия</option></select></label>
 <p class="fine-print" id="cost"></p>
 <label class="switch-row"><span><strong>Pulse ×2 · Mobile SR</strong><small>Mobile SR восстанавливает кадр из четверти пикселей</small></span><input id="sr" type="checkbox" checked><i></i></label>
 <label class="switch-row"><span><strong>Pulse RTX</strong><small>Программная трассировка теней и отражений</small></span><input id="rays" type="checkbox" checked><i></i></label>
 <label class="switch-row"><span><strong>Мягкие тени</strong><small>Сеть оценивает перекрытие света</small></span><input id="soft" type="checkbox" checked><i></i></label>
 <label class="switch-row"><span><strong>Сравнение</strong><small>Два способа масштабирования в одном кадре</small></span><input id="compare" type="checkbox"><i></i></label>
 <label class="quality">Вывод<select id="h"><option value="360">640 × 360</option><option value="540">960 × 540</option><option value="720">1280 × 720</option><option value="1080">1920 × 1080</option></select></label>
 <button class="ignite" id="launch">Запустить сцену ${icon('arrow')}</button>
 <p class="fine-print">Настройки действуют внутри Pulse. Сторонние игры используют свой рендерер.</p></section>
 <section class="panel sessionReport"><h2>Последний замер</h2><p data-last-run></p><button class="quiet-btn" id="forgetRun">Очистить замер</button></section>
 <div class="section-title"><h2>Лаборатории</h2></div><div id="labs"></div>`;
 for(const [k,text] of [['pulseGraphicsOpen','Диагностика графики'],['pulseAiLabOpen','AI Lab · диагностика ONNX']]){
 const el=id(k);if(el){el.textContent=text;id('labs').append(el)}
 }
 PulseSession.paint();
 id('forgetRun').onclick=()=>PulseSession.clear();
 const keys=['sr','rays','soft','compare','h'];
 const plans={
 black_hole_max:['360',false,false,'linear','Линейное ×2, 320×180 на входе. Минимум вычислений.'],
 competitive:['540',false,false,'linear','Линейное ×2, 480×270 на входе.'],
 balanced:['540',true,false,'sr','Pulse ×2, отражения и прямые тени.'],
 ai_adaptive:['720',true,true,'sr','Цель 60 FPS. При длительной просадке снижаем разрешение до 360p, затем отключаем лучи.'],
 thermal_shield:['360',false,false,'linear','Без лучей. Ограничение до 30 FPS.'],
 battery_saver:['360',false,false,'linear','Без лучей. Ограничение до 24 FPS.']
 };
 function applyPlan(k){
  const plan=plans[k];if(!plan)return;
  id('policy').value=k;id('h').value=plan[0];id('rays').checked=plan[1];id('soft').checked=plan[2];id('sr').checked=plan[3]==='sr';id('compare').checked=false;update();
 }
 id('policy').onchange=()=>{if(id('policy').value==='custom')update();else applyPlan(id('policy').value)};
 const testMode=id('testMode');
 if(testMode)testMode.onclick=()=>{navigate('studio');applyPlan(id('pulseGamingMode').value)};
 
 const opts=load('studio',{});
 function update(){
 id('soft').disabled=!id('rays').checked;id('compare').disabled=!id('sr').checked;
 for(const k of keys)opts[k]=k==='h'?id(k).value:Number(id(k).checked);
 opts.policy=id('policy').value;
 const plan=plans[opts.policy];
 opts.engine=plan?plan[3]:(opts.sr?'sr':'native');
 id('cost').textContent=plan?plan[4]:'Выберите эффекты и разрешение.';
 save('studio',opts);
 }
 for(const k of keys){
 if(k==='h'){if(['360','540','720','1080'].includes(opts.h))id(k).value=opts.h}
 else if(k in opts)id(k).checked=!!opts[k];
 id(k).onchange=()=>{id('policy').value='custom';update()};
 }
 if(Object.hasOwn(plans,opts.policy))applyPlan(opts.policy);else update();
 id('launch').onclick=()=>{
 if(id('stage'))return;
 const box=document.createElement('dialog');box.id='stage';
 box.innerHTML='<iframe title="Студия света"></iframe>';
 const f=box.firstChild;
 f.src='hephaestus/index.html?'+new URLSearchParams(opts);
 const exit=e=>{if(e.source===f.contentWindow&&e.origin===location.origin&&e.data==='pulse-close')box.close()};
 window.addEventListener('message',exit);
 box.onclose=()=>{window.removeEventListener('message',exit);box.remove();id('launch').focus()};
 document.body.append(box);box.showModal();
 };
 const tuning=id('page-tuning');
 tuning.querySelector('.page-heading').insertAdjacentHTML('afterend','<section class="panel motion"><label class="switch-row"><span><strong>Анимации</strong><small>Переходы и движение короны</small></span><input id="fx" type="checkbox"><i></i></label><div id="newsSlot"></div></section>');
 const trigger=$('.pwn-trigger');if(trigger)id('newsSlot').append(trigger);
 id('fx').checked=load('motion',true);
 const motion=()=>document.body.classList.toggle('still',!id('fx').checked);
 id('fx').onchange=()=>{motion();save('motion',id('fx').checked)};motion();
 if(id('managePermissions'))for(const k of ['device','tuning']){
 id('page-'+k).querySelector('.page-heading').insertAdjacentHTML('afterend','<button class="permissionLink" data-go="access">Управление доступами '+icon('arrow')+'</button>');
 }
 $('#page-overlay .page-heading').insertAdjacentHTML('afterend','<p class="hudhint">Системный HUD скрыт внутри Pulse. После запуска сверните приложение, чтобы увидеть его поверх других окон.</p>');
 const move=id('pulseHephaestusPanel');if(move)id('platformInfo').closest('section').after(move);
 $('#page-modes .astra-active-panel').after($('.astra-profiles-panel'));
 $('#page-overlay .overlay-layout').prepend($('.control-panel'));
 for(const k of ['charts','tuning'])id('page-'+k).insertAdjacentHTML('afterbegin','<button class="back" data-go="overview">'+icon('back')+' Обзор</button>');
 const visited=k=>{
   document.body.dataset.view=k;
   document.querySelectorAll('#dock button').forEach(b=>b.setAttribute('aria-current',b.dataset.go===k?'page':'false'));
 };
 visited('overview');window.addEventListener('pulse-page',e=>visited(e.detail));
 document.addEventListener('click',e=>{
   const k=e.target.closest('[data-go]')?.dataset.go;
   if(k==='news')trigger?.click();else if(k==='access')id('managePermissions')?.click();else if(k)navigate(k);
 });
 }
 if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init,{once:true});else window.addEventListener('DOMContentLoaded',init,{once:true});
})();
