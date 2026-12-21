import {readFileSync as read, writeFileSync as write, cpSync} from 'node:fs';
const root='pulsehud_work/', web='www/', native='native/android/';
function patch(file,...pairs){
 let s=read(root+file,'utf8');
 for(const [a,b] of pairs){
  const next=s.replace(a,b);
  if(s===next) throw Error(file+' missing '+String(a).slice(0,100));
  s=next;
 }
 write(root+file,s);
}
cpSync('mobile/android',root+'www/hephaestus',{recursive:true});
for(const f of ['forge.css','forge.js','sun.js'])cpSync('forge/'+f,root+web+f);
patch('capacitor.config.json',['PULSE: Black Hole','Pulse: Hephaestus']);
patch(native+'MainActivity.java',[/\s*}\s*$/, `
    @Override public void onResume() {
        super.onResume();
        PulseOverlayService.setDashboardVisible(true);
    }
    @Override public void onPause() {
        PulseOverlayService.setDashboardVisible(false);
        super.onPause();
    }
}
`]);
patch(native+'PulseOverlayService.java',
 ['extends Service {',`extends Service {
    // All accesses are on the main looper. Keep the service alive when configuring it.
    private static boolean dashboardVisible;
    private static java.lang.ref.WeakReference<View> overlayRef = new java.lang.ref.WeakReference<>(null);
    static void setDashboardVisible(boolean visible) {
        dashboardVisible = visible;
        View hud = overlayRef.get();
        if (hud != null) hud.setVisibility(visible ? View.INVISIBLE : View.VISIBLE);
    }`],
 ['windowManager.addView(root, params);',`overlayRef = new java.lang.ref.WeakReference<View>(root);
            setDashboardVisible(dashboardVisible);
            windowManager.addView(root, params);`],
 ['handler.removeCallbacks(ticker);','if (overlayRef.get() == root) overlayRef.clear();\n        handler.removeCallbacks(ticker);'],
 [/Black Hole/gi,'Hephaestus'],['PULSE HUD  /  ASTRA','PULSE  /  HEPHAESTUS'],['0xF20A1422','0xF2151418'],['0xB32BD7E7','0xBDFF8F56'],['0xFF1A2B3D','0xFF353036'],['0xB8112030','0xD42C282C'],['0xFFBDEFF4','0xFFFFEEE1'],['0xFF4ED5E2','0xFFFF995D'],['0xFF68869A','0xFFBCAFA7'],['"APP: " + label','label'],
 ['collapseButton.setOnClickListener',`collapseButton.setContentDescription("Свернуть HUD");
        closeButton.setContentDescription("Остановить HUD");
        collapseButton.setOnClickListener`],
 ['body.setVisibility(expanded',`collapseButton.setContentDescription(expanded ? "Свернуть HUD" : "Развернуть HUD");
            dragHandle.setText(expanded ? "●  PULSE  /  HEPHAESTUS" : "●  PULSE");
            params.width = dp(expanded ? 272 : 184);
            body.setVisibility(expanded`]);
patch(native+'PulseGamingEngine.java',['"BLACK HOLE MAX"','"HEPHAESTUS MAX"']);
patch(native+'PulseTelemetryPlugin.java',
 ['JSObject result = new JSObject();\n        result.put("supported", true);\n        result.put("sampledAt", System.currentTimeMillis());',`call.resolve(readProfile(context));
    }

    private JSObject readProfile(Context context) {
        JSObject result = new JSObject();
        result.put("supported", true);
        result.put("sampledAt", System.currentTimeMillis());`],
 [/call.resolve\(result\);\s*}\s*@PluginMethod public void getDeviceTelemetry/,`return result;
    }

    @PluginMethod public void getDeviceTelemetry`],
 ['result.put("telemetryConsentGranted", true);','result.put("telemetryConsentGranted", true);\n        if (call.getBoolean("includeProfile", false)) result.put("profile", readProfile(getContext()));'],
 ['Map<Integer, float[]> latestSensors','Map<Sensor, float[]> latestSensors'],
 ['latestSensors.put(event.sensor.getType(),','if (sensorStreaming) latestSensors.put(event.sensor,'],
 ['latestSensors.get(sensor.getType())','latestSensors.get(sensor)'],
 ['private boolean sensorStreaming','private volatile boolean sensorStreaming']);
patch(web+'js/device/telemetry.js',
 ['const native = await this.#native.getDeviceTelemetry();','const native = await this.#native.getDeviceTelemetry({includeProfile:true});'],
 ['if (consent && this.#native?.getDeviceProfile)',`if (consent && snapshot.native?.profile?.supported === true) {
      this.#deviceProfile = normalizeDeviceProfile(snapshot.native.profile);
    } else if (consent && this.#native?.getDeviceProfile)`],
 ['return await this.#native.getSensorSnapshot();',`const reading = await this.#native.getSensorSnapshot();
      if (!reading?.streaming) this.#sensorStreaming = false;
      return reading;`]);
patch(web+'js/native-controls.js',[/BLACK HOLE MAX/g,'HEPHAESTUS MAX'],
 [/function renderSensorRows\(sensorData\)[\s\S]*?\n}\n/,''],
 [/async function syncSensorStreaming\(\)[\s\S]*?\n}\n/,''],
 [/^.*(?:let sensorStreaming = false;|const streaming = await syncSensorStreaming|renderSensorRows\(|const sensorData = streaming).*$/gm,''],
 [/    if \(document.hidden && sensorStreaming\).*\n    else /,'    if (!document.hidden) '],
 ['    addNativeUi(); bindPermissionUi(); bindProfileUi();\n    refreshPermissionState(); refreshProfileState(); refreshNativeData();','    if (document.hidden) return;\n    addNativeUi(); bindPermissionUi(); bindProfileUi();\n    refreshPermissionState(); refreshProfileState(); refreshNativeData();']);
patch(web+'js/app.js',
 ["if (tab === 'charts') drawAllCharts();",`document.querySelector(".app-shell").scrollTo({top:0,behavior:'instant'});
  window.dispatchEvent(new CustomEvent('pulse-page',{detail:tab}));
  if (tab === 'charts') drawAllCharts();`],
 ['if (sensorSnapshot) renderSensors(sensorSnapshot);',`if (sensorSnapshot && !document.hidden && $('page-device').classList.contains('active')) renderSensors(sensorSnapshot);
    else if (sensorSnapshot) await telemetry.stopSensorStreaming();`],
 [/  const sensors = Array.isArray\(snapshot\?\.sensors\)[\s\S]*?container.replaceChildren\(\.\.\.sensors.map/,`  const all=Array.isArray(snapshot?.sensors)?snapshot.sensors:[];
  const sensors=all.filter(s=>Array.isArray(s.values)&&s.values.length);
  $('sensorCount').textContent=sensors.length+' / '+all.length;
  const catalog=$('sensorInventory');
  catalog.hidden=!all.length;
  catalog.querySelector('summary').textContent='Все датчики · '+all.length;
  catalog.querySelector('ul').replaceChildren(...all.map(s=>{
    const li=document.createElement('li');
    li.textContent=s.name||names[s.type]||String(s.type);
    return li;
  }));
  if(!sensors.length){
    container.textContent=snapshot?.consentRequired?'Для показаний включите телеметрию и датчики в доступах.':snapshot?.streaming?'Поток включён. Получаем первый замер…':'Нет активного потока датчиков';
    return;
  }
  container.replaceChildren(...sensors.map`],
 ["const profileAvailable = profile.status === 'real';",`const profileAvailable = profile.status === 'real';
    $('profileFeedback').textContent=profileAvailable?'':device.telemetryConsentGranted?'Android не передал профиль. Повторите запрос.':'Телеметрия отключена в настройках доступов.';
    window.dispatchEvent(new CustomEvent('pulse-profile',{detail:profileAvailable?profile:null}));`],
 ["addInfoRows($('platformInfo'), [","addInfoRows($('platformInfo'), (profileAvailable ? ["],
 [/\['User Agent', ua.length[^\n]*\n    \]\);/,`].filter(r=>r[1]!=='Недоступно') : [['Экран WebView',pxScreen],['Язык',navigator.language]]));`]);
patch(web+'index.html',
 [/<meta name="description".*\n.*<title>.*<\/title>/,'<meta name="description" content="Системный HUD, профили и графика Pulse"><title>Pulse: Hephaestus</title>'],
 ['#070b13','#0b0b0e'],['</head>','<link rel="stylesheet" href="forge.css"></head>'],
 ['</body>','<script defer src="sun.js"></script><script defer src="forge.js"></script></body>'],
 ['BLACK HOLE · UPDATE 2/4 · DEV','HEPHAESTUS'],['BLACK HOLE DEV · 2/4','HEPHAESTUS'],['BLACK HOLE · DEV BUILD','HEPHAESTUS'],['Internal update 2 of 4','Mobile SR ×2 + Pulse RTX'],[/BLACK HOLE/g,'HEPHAESTUS'],
 ['Аппаратные датчики Samsung','Датчики'],['<div class="device-info-list" id="platformInfo">','<p id="profileFeedback"></p><div class="device-info-list" id="platformInfo">'],
 [/(id="sensorList".*?)<\/section>/,'$1<details id="sensorInventory" hidden><summary></summary><ul></ul></details></section>'],
 ['<main>',`<main><section class="page" id="page-studio" data-page="studio"></section>`],
 ['<nav class="tabs"',`<button hidden class="tab" data-tab="studio">Студия</button><nav class="tabs"`]);
patch(web+'js/graphics/pulse-graphics-lab.js',[/PULSE BLACK HOLE/g,'HEPHAESTUS']);
patch(web+'js/ai/pulse-ai-lab.js',[/PULSE BLACK HOLE/g,'HEPHAESTUS'],
 ['Центр диагностики нейросетевого runtime, модели PULSE x2 и готовности к обучению. Все статусы поступают из Android bridge; неподключённые возможности явно отмечаются.','Диагностика отдельной модели ONNX. Встроенный Pulse ×2 работает в Студии независимо от её загрузки.'],
 [/Важно: ONNX inference[^']+/, 'Обучение V6 выполняется отдельно. На телефоне доступны запуск встроенной сети в Студии и проверка совместимых пакетов ONNX.']);
patch(web+'js/onboarding/pulse-whats-new.js',
 [/const slides = \[[\s\S]*?\n  \];/,`const slides = [
    ["PULSE / HEPHAESTUS","Новый центр управления","Пять разделов всегда под рукой.",["Графики открываются из обзора","Настройки и доступы собраны в одном месте"],"Интерфейс","Анимацию можно отключить в настройках.","cyan"],
    ["PULSE DLSS · MOBILE SR","Сравните один кадр","В Студии сеть восстанавливает изображение вдвое по каждой оси.",["Передвиньте границу сравнения","Оцените детали в движении и на паузе"],"WebGL 2","Работает внутри сцены Pulse.","violet"],
    ["PULSE RTX","Свет и полутени","Сферы отражают окружение и отбрасывают тени.",["Включите мягкий свет","Сравните время кадра"],"Программные лучи","Аппаратные RT-блоки не требуются.","cyan"],
    ["PULSE HUD","Свободный экран","Системный HUD скрывается, пока вы в Pulse.",["За пределами приложения он появится снова","Минус сворачивает панель"],"Android","Для запуска нужны разрешения оверлея.","violet"]
  ];`],
 [/if\(!seen\)window.setTimeout\(open,650\);/,'trigger.dataset.fresh=String(!seen);']);

cpSync('forge/android.mjs',root+'scripts/forge-android.mjs');
const hook=root+'scripts/install-native.mjs';
write(hook,read(hook,'utf8')+"\nawait import('./forge-android.mjs');\n");
patch(web+'index.html',['PULSE INTELLIGENCE · ASTRA 3.2','HEPHAESTUS / ASTRA']);
patch(web+'js/onboarding/pulse-whats-new.js',[/BLACK HOLE/g,'HEPHAESTUS']);
patch(web+'js/app.js',["'CHARGING' : 'DISCHARGE'","'Заряжается' : 'От батареи'"]);
patch(web+'js/native-controls.js',["const metric = byId.get(id);","const metric = byId.get(id);\n          if (!metric || metric.status === 'UNAVAILABLE' || metric.value == null) return;"],
 ["statusRoot.textContent = 'Реальные: '","panel.hidden = !metricsRoot.childElementCount;\n        statusRoot.textContent = 'Реальные: '"]);
patch(web+'js/ai/pulse-ai-lab.js',
 ['rows.forEach(([label, value]) => node.appendChild(row(label, value)));',`const known = rows.filter(([,v])=>v && v!=='Недоступно' && v!=='Не подтверждено');
    if (!known.length) return document.createDocumentFragment();
    known.forEach(([label, value]) => node.appendChild(row(label, value)));`],
 ["card('Вычислительная платформа', [",`card('Встроено в Студию', [
        ['Pulse ×2', 'Mobile SR · WebGL 2'],
        ['Сеть смешивания', '8 → 12 → 3'],
        ['Обучение', '22 эпохи'],
        ['Тест 320×180 → 640×360', '31,06 дБ · 96 кадров'],
        ['Pulse RTX', 'Лучи и мягкие тени'],
        ['Полутени', '100 000 примеров']
      ]),
      card('Вычислительная платформа', [`],
 [/'Обучение на устройстве', \[[\s\S]*?\n      \]/,`'Исследования V6 Terra', [
        ['Temporal', '35,34 дБ · 272 пары'],
        ['Neural RTX', '41,08 дБ · 16 примеров'],
        ['Веса Terra', 'Отдельный архив']
      ]`],
 ['Runtime может быть подключён, но одобренного подписанного PULSE x2 пакета нет. Обучение на телефоне ещё не реализовано; прогресс не имитируется.','Подписанный пакет ONNX не найден. Встроенные веса Студии уже в приложении.'],
 ["m.state || 'NOT_LOADED'", "m.state === 'NOT_LOADED' || !m.state ? 'Не загружена' : m.state"],
 ["'Inference provider', m.provider || 'Не выбран'", "'Исполнитель', m.provider && m.provider !== 'none' ? m.provider : 'Не выбран'"],
 ["'PULSE x2 · модель'","'Внешняя модель ONNX'"],
 ["'CPU cores'","'Ядра CPU'"],
 ["'PULSE AI Training Lab'","'Pulse AI Lab'"],
 ['if (training) training.disabled = true;',`if (training) training.disabled = true;
    if (load) load.hidden = !packageReady || m.loaded === true;
    if (unload) unload.hidden = m.loaded !== true;`]);
await import('./refine.mjs');
await import('./performance.mjs');
