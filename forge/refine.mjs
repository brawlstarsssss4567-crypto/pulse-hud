import fs from 'node:fs';
const root='pulsehud_work/www/';
function edit(path,changes){
 let s=fs.readFileSync(root+path,'utf8');
 for(const [a,b] of changes){const t=s.replace(a,b);if(t===s)throw Error(path+' '+a);s=t}
 fs.writeFileSync(root+path,s);
}
fs.copyFileSync('forge/runtime.js',root+'runtime.js');
edit('index.html',[
 ['<script defer src="forge.js">','<script defer src="runtime.js"></script><script defer src="forge.js">'],
 ['Открыть разрешение Android','Доступ к статистике приложений'],
 [/<section class="panel astra-explainer">.*<\/section>/,'<details class="panel astra-explainer"><summary>Как работают режимы</summary><p>Astra меняет частоту обновления HUD и опроса датчиков. Android управляет частотами процессора и графики. Для игровых настроек на Samsung откройте Game Booster.</p></details>']
]);
edit('js/native-controls.js',[
 ["const packageName = state.foregroundPackage || '';","const packageName = state.serviceRunning && state.usageConsentGranted && state.usageAccessGranted ? state.foregroundPackage || '' : '';"],
 ["state.foregroundLabel || 'Пока не определено'","packageName ? state.foregroundLabel || packageName : 'Приложение не выбрано'"],
 [/packageName \|\| 'Запустите целевое приложение[^']*'/,"packageName || (!state.serviceRunning ? 'Сначала запустите HUD на вкладке «HUD».' : !state.usageConsentGranted || !state.usageAccessGranted ? 'Разрешите распознавание приложений и доступ к статистике.' : 'Откройте нужное приложение с запущенным HUD.')"],
 [/ADPF отправляет workload hints[^']*/,"Android учитывает время работы HUD при распределении ресурсов."]
]);
edit('js/ai/pulse-ai-lab.js',[
 ["c.modelPackage || c.modelWeights || 'Не найден'","String(c.modelPackage||'').startsWith('SIGNED_PACKAGE_PRESENT') ? 'Есть, требуется проверка' : c.modelPackage==='MODEL_WEIGHTS_NOT_BUNDLED' ? 'Не входит в сборку' : 'Наличие не подтверждено'"],
 ["'Нейросетевой runtime'","'Обработка ONNX'"],
 [/\['Загружена', m.loaded.*\n/,''],
 ["'Состояние', m.state === 'NOT_LOADED' || !m.state ? 'Не загружена' : m.state","'Состояние', m.loaded ? 'Загружена' : /REJECTED|FAILED/.test(m.state||'') ? 'Ошибка проверки или загрузки' : 'Не загружена'"],
 ["'Встроено в Студию', [","'Встроено в Студию', ["+"\n        ['Источник', 'Веса в приложении'],"],
 ["'NNAPI provider'","'NNAPI'"],["'CPU provider'","'Процессор'"],["'XNNPACK provider'","'XNNPACK'"],
 ["c.inferenceProviderOrder || 'NONE'","c.inferenceProviderOrder || 'Нет данных'"],
 ["modal.classList.add('pai-open');","modal.classList.add('pai-open'); modal.querySelector('.pai-panel').scrollTop=0;"]
]);
edit('js/graphics/pulse-graphics-lab.js',[
 [/'Собственный графический SDK:[^']*'/,"'Замеры относятся только к сцене Pulse.'"],
 ["'PULSE Graphics Lab'","'Диагностика графики'"],
 [/const demo = el\('button',[\s\S]*?actions.append\(demo\);/,`const demo = el('button',{type:'button',id:'pulse-mobile-demo',className:'ignite'},'Запустить Студию');
    demo.addEventListener('click',()=>{closeModal();document.getElementById('launch').click()});
    const report=el('section',{className:'pulse-graphics-card'});
    report.append(el('h3',{},'Последний замер'),el('p',{'data-last-run':'1'},window.PulseSession.describe()),demo);
    const advanced=el('details',{id:'sdkTools'});
    advanced.append(el('summary',{},'Диагностика SDK'),device,contract,features,actions);
    panel.insertBefore(report,grid);
    grid.prepend(integration);
    panel.append(advanced);`],
 ['panel.appendChild(actions);','actions.hidden=true; features.hidden=true; select.hidden=true; device.querySelector("label").hidden=true;'],
 ["'PULSE Neural Model Runtime'","'Внешняя модель ONNX ×2'"],
 [/'Обученных весов пока нет[^']*'/,"'Пакет ONNX не добавлен. В Студии используется встроенная сеть Mobile SR.'"],
 [/'Подписанные RTX веса пока не добавлены[^']*'/,"'Внешний шумоподавитель не добавлен. Тени и отражения Студии работают отдельно.'"],
 [/unload.disabled = !Boolean\((modelState|state).loaded\);/g,"$&\n    load.hidden=load.disabled; unload.hidden=unload.disabled;"],
 ["'Статус интеграции'","'Сторонние игры'"],
 [/const connected = Boolean\(capability.rendererIntegrated\);[\s\S]*?\n  }\n\n  function runContractTest/,`const connected=capability.rendererIntegrated===true;
    document.getElementById('pulseGraphicsPipeline').textContent=connected?'Движок подключён. Профиль задаёт предпочтения.':'Игровой движок не подключён. Интерполяция кадров и аппаратная трассировка не запущены.';
    const tools=document.getElementById('sdkTools');
    for(const node of tools.querySelectorAll('label,select,.pulse-graphics-actions'))node.hidden=!connected;
    const group=tools.querySelector('[data-feature]').closest('section');
    group.hidden=!connected;
    setStatus(webgl2?'WebGL 2 доступен. Для замера запустите сцену.':'Не удалось создать контекст WebGL 2.',!webgl2);
  }

  function runContractTest`],
 ["modal.classList.add('pulse-open');","modal.classList.add('pulse-open'); modal.querySelector('.pulse-graphics-panel').scrollTop=0; window.PulseSession.paint();"],
 ["return Boolean(document.createElement('canvas').getContext('webgl2'));","const gl=document.createElement('canvas').getContext('webgl2'); gl?.getExtension('WEBGL_lose_context')?.loseContext(); return Boolean(gl);"]
]);
