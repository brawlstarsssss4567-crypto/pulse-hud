(function () {
  'use strict';
  const MODAL_ID = 'pulseGraphicsModal';
  const STORAGE_KEY = 'pulse.graphics.preferences.v1';
  const FEATURES = [
    { key: 'spatialReconstruction', title: 'PULSE Reconstruction · Spatial', desc: 'Catmull-Rom реконструкция с anti-ringing фильтром. Нужен собственный подключённый рендерер.' },
    { key: 'temporalReconstruction', title: 'PULSE Reconstruction · Temporal', desc: 'YCoCg clipping, относительная проверка depth и confidence по движению. Нужны color, depth, motion vectors и history.' },
    { key: 'frameGeneration', title: 'PULSE Frame Interpolation', desc: 'Экспериментальная интерполяция: двунаправленные motion vectors, depth и frame pacing.' },
    { key: 'denoising', title: 'PULSE RTX Neural Denoiser', desc: 'Отдельная модель очистки линейного HDR-кадра. Нужны подписанные веса denoiser, linear HDR color, depth, normals и diffuse albedo.' },
    { key: 'screenSpaceEffects', title: 'PULSE Lighting · AO / GI / Contact Shadows', desc: 'Первая стадия экранного освещения: AO, diffuse bounce и контактные тени. Это не аппаратная трассировка лучей; нужны depth, normals и интеграция рендерера.' },
    { key: 'hardwareRayTracing', title: 'PULSE Hardware Ray Tracing', desc: 'Добавлен Vulkan ray-query shader для теней. Нужны совместимый GPU, runtime-probe, TLAS и подключённый Vulkan render graph.' }
  ];
  const MODES = [
    ['off', 'OFF — выключено'], ['quality', 'QUALITY — качество'],
    ['balanced', 'BALANCED — баланс'], ['performance', 'PERFORMANCE — производительность'],
    ['ultra_performance', 'ULTRA PERFORMANCE — экономия GPU']
  ];
  let preferences = { mode: 'balanced' };
  let capability = null;

  function el(tag, attrs, value) {
    const node = document.createElement(tag);
    Object.entries(attrs || {}).forEach(([key, attr]) => {
      if (key === 'className') node.className = attr;
      else node.setAttribute(key, attr);
    });
    if (value != null) node.textContent = value;
    return node;
  }

  function readPreferences() {
    try {
      const stored = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}');
      if (stored && typeof stored === 'object') preferences = { ...preferences, ...stored };
    } catch (_) { /* Invalid preferences are ignored. */ }
    if (!MODES.some(mode => mode[0] === preferences.mode)) preferences.mode = 'balanced';
    FEATURES.forEach(feature => { preferences[feature.key] = Boolean(preferences[feature.key]); });
  }

  function injectStyles() {
    if (document.getElementById('pulseGraphicsStyles')) return;
    const style = el('style', { id: 'pulseGraphicsStyles' });
    style.textContent = [
      "#pulseGraphicsModal{position:fixed;inset:0;z-index:10050;display:none;align-items:center;justify-content:center;padding:12px;background:rgba(2,6,16,.88);backdrop-filter:blur(14px);color:#e8f1ff}",
      "#pulseGraphicsModal.pulse-open{display:flex}",
      ".pulse-graphics-open{display:inline-flex;align-items:center;gap:8px;margin:12px 0;padding:11px 15px;border:1px solid rgba(34,211,238,.48);border-radius:13px;background:linear-gradient(135deg,rgba(8,145,178,.18),rgba(99,102,241,.13));color:inherit;font-weight:700;cursor:pointer}",
      ".pulse-graphics-panel{width:min(980px,100%);max-height:min(92dvh,900px);overflow:auto;border:1px solid rgba(100,160,210,.25);border-radius:22px;background:linear-gradient(155deg,#101a2b,#080d18 68%);box-shadow:0 24px 80px rgba(0,0,0,.52);padding:clamp(16px,3vw,28px)}",
      ".pulse-graphics-head{display:flex;align-items:flex-start;justify-content:space-between;gap:14px;margin-bottom:18px}",
      ".pulse-graphics-eyebrow{font-size:11px;letter-spacing:.18em;color:#67e8f9;font-weight:800}",
      ".pulse-graphics-title{font-size:clamp(22px,4vw,32px);font-weight:850;margin:5px 0}",
      ".pulse-graphics-sub{font-size:13px;line-height:1.55;color:#9eb0ca;max-width:720px}",
      ".pulse-graphics-close,.pulse-graphics-action{border:1px solid #33445f;background:#101b2c;color:#e8f1ff;border-radius:12px;padding:10px 13px;font-weight:700;cursor:pointer}",
      ".pulse-graphics-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}",
      ".pulse-graphics-card{border:1px solid rgba(100,140,190,.22);border-radius:16px;background:rgba(13,25,43,.78);padding:14px;min-width:0}",
      ".pulse-graphics-card h3{margin:0 0 7px;font-size:15px}",
      ".pulse-graphics-muted{font-size:12px;line-height:1.55;color:#99aac2}",
      ".pulse-graphics-row{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:9px 0;border-bottom:1px solid rgba(100,140,190,.13)}",
      ".pulse-graphics-row:last-child{border-bottom:0}",
      ".pulse-graphics-pill{display:inline-flex;white-space:nowrap;border:1px solid rgba(34,211,238,.28);background:rgba(34,211,238,.08);padding:4px 8px;border-radius:999px;font-size:10px;color:#a5f3fc}",
      ".pulse-graphics-feature{display:flex;gap:10px;align-items:flex-start;margin:11px 0}",
      ".pulse-graphics-feature input{margin-top:3px;accent-color:#22d3ee}",
      ".pulse-graphics-feature strong{display:block;font-size:13px;margin-bottom:3px}",
      ".pulse-graphics-feature-status{display:block;font-size:10px;line-height:1.45;margin-top:5px;color:#fcdba4}",
      ".pulse-graphics-select{width:100%;margin-top:10px;background:#0a1322;color:#edf6ff;border:1px solid #31435e;border-radius:11px;padding:11px}",
      ".pulse-graphics-actions{display:flex;flex-wrap:wrap;gap:9px;margin-top:18px}",
      ".pulse-graphics-action.primary{background:linear-gradient(110deg,#0e7490,#4f46e5);border-color:#22d3ee}",
      ".pulse-graphics-status{padding:12px 14px;margin:14px 0;border-radius:12px;background:rgba(8,145,178,.09);border:1px solid rgba(34,211,238,.2);font-size:12px;line-height:1.55;color:#c5f7ff}",
      ".pulse-graphics-warning{color:#fcdba4}",
      "@media(max-width:680px){.pulse-graphics-grid{grid-template-columns:1fr}.pulse-graphics-panel{border-radius:16px;padding:15px}.pulse-graphics-head{gap:8px}}",
      "@media(prefers-reduced-motion:reduce){#pulseGraphicsModal{backdrop-filter:none}}"
    ].join("\n");
    document.head.appendChild(style);
  }

  function setStatus(message, warning) {
    const node = document.getElementById('pulseGraphicsStatus');
    if (!node) return;
    node.textContent = message;
    node.classList.toggle('pulse-graphics-warning', Boolean(warning));
  }

  function buildModal() {
    const existing = document.getElementById(MODAL_ID);
    if (existing) return existing;
    injectStyles();
    const modal = el('div', { id: MODAL_ID, role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': 'pulseGraphicsTitle', tabindex: '-1' });
    const panel = el('div', { className: 'pulse-graphics-panel' });
    const head = el('div', { className: 'pulse-graphics-head' });
    const heading = el('div');
    heading.append(
      el('div', { className: 'pulse-graphics-eyebrow' }, 'PULSE BLACK HOLE · GRAPHICS'),
      el('div', { id: 'pulseGraphicsTitle', className: 'pulse-graphics-title' }, 'PULSE Graphics Lab'),
      el('div', { className: 'pulse-graphics-sub' },
        'Собственный графический SDK: PULSE Reconstruction и PULSE Lighting для интегрированных рендереров. Настройки сохраняют профиль, но не включают обработку кадров в сторонней игре.')
    );
    const close = el('button', { type: 'button', className: 'pulse-graphics-close', 'aria-label': 'Закрыть Graphics Lab' }, 'Закрыть');
    close.addEventListener('click', closeModal);
    head.append(heading, close);
    panel.append(head, el('div', { id: 'pulseGraphicsStatus', className: 'pulse-graphics-status', role: 'status' },
      'Проверяем возможности устройства и состояние графического SDK…'));

    const grid = el('div', { className: 'pulse-graphics-grid' });
    const device = el('section', { className: 'pulse-graphics-card' });
    device.appendChild(el('h3', {}, 'Профиль устройства'));
    device.appendChild(el('div', { id: 'pulseGraphicsDevice', className: 'pulse-graphics-muted' }, 'Ожидание диагностики…'));
    device.appendChild(el('label', { for: 'pulseGraphicsMode', className: 'pulse-graphics-muted' }, 'Профиль обработки'));
    const select = el('select', { id: 'pulseGraphicsMode', className: 'pulse-graphics-select' });
    MODES.forEach(([value, label]) => select.appendChild(el('option', { value }, label)));
    select.addEventListener('change', () => { preferences.mode = select.value; });
    device.appendChild(select);
    grid.appendChild(device);

    const features = el('section', { className: 'pulse-graphics-card' });
    features.appendChild(el('h3', {}, 'Графические конвейеры'));
    FEATURES.forEach(feature => {
      const label = el('label', { className: 'pulse-graphics-feature' });
      const checkbox = el('input', { type: 'checkbox', 'data-feature': feature.key });
      checkbox.addEventListener('change', () => { preferences[feature.key] = checkbox.checked; });
      const content = el('span');
      content.append(el('strong', {}, feature.title), el('span', { className: 'pulse-graphics-muted' }, feature.desc));
      content.appendChild(el('span', {
        className: 'pulse-graphics-feature-status',
        'data-feature-runtime-status': feature.key,
        'aria-live': 'polite'
      }, 'Runtime: ожидает проверки'));
      label.append(checkbox, content);
      features.appendChild(label);
    });
    grid.appendChild(features);

    const contract = el('section', { className: 'pulse-graphics-card' });
    contract.append(
      el('h3', {}, 'PULSE Graphics SDK v1'),
      el('div', { className: 'pulse-graphics-muted' },
        'Контракт кадра проверяет ABI, frame ID, timestamp, форматы и размеры color/depth/motion buffers. Выделение GPU-ресурсов и синхронизация остаются задачей движка.')
    );
    const contractButton = el('button', { type: 'button', className: 'pulse-graphics-action' }, 'Проверить контракт кадра');
    contractButton.addEventListener('click', runContractTest);
    contract.appendChild(contractButton);
    grid.appendChild(contract);

    const model = el('section', { className: 'pulse-graphics-card' });
    model.append(el('h3', {}, 'PULSE Neural Model Runtime'),
      el('div', { id: 'pulseGraphicsModelState', className: 'pulse-graphics-muted' },
        'Проверяем наличие подписанного пакета модели…'));
    const modelLoad = el('button', { id: 'pulseGraphicsModelLoad', type: 'button', className: 'pulse-graphics-action primary' }, 'Загрузить подписанную модель');
    modelLoad.addEventListener('click', loadModel);
    const modelUnload = el('button', { id: 'pulseGraphicsModelUnload', type: 'button', className: 'pulse-graphics-action' }, 'Выгрузить модель');
    modelUnload.addEventListener('click', unloadModel);
    modelLoad.disabled = true;
    modelUnload.disabled = true;
    model.append(modelLoad, modelUnload);
    grid.appendChild(model);

    const rtxModel = el('section', { className: 'pulse-graphics-card', id: 'pulseGraphicsRtxDenoiser' });
    rtxModel.append(el('h3', {}, 'PULSE RTX Neural Denoiser'),
      el('div', { id: 'pulseGraphicsRtxDenoiserState', className: 'pulse-graphics-muted' },
        'Проверяем отдельный подписанный RTX denoiser-пакет…'));
    const rtxLoad = el('button', { id: 'pulseGraphicsRtxDenoiserLoad', type: 'button', className: 'pulse-graphics-action primary' }, 'Загрузить RTX Denoiser');
    rtxLoad.addEventListener('click', loadRtxDenoiserModel);
    const rtxUnload = el('button', { id: 'pulseGraphicsRtxDenoiserUnload', type: 'button', className: 'pulse-graphics-action' }, 'Выгрузить RTX Denoiser');
    rtxUnload.addEventListener('click', unloadRtxDenoiserModel);
    rtxLoad.disabled = true;
    rtxUnload.disabled = true;
    rtxModel.append(rtxLoad, rtxUnload);
    grid.appendChild(rtxModel);

    const integration = el('section', { className: 'pulse-graphics-card' });
    integration.append(el('h3', {}, 'Статус интеграции'),
      el('div', { id: 'pulseGraphicsPipeline', className: 'pulse-graphics-muted' },
        'Renderer: не подключён. Shader prototypes не считаются запущенным GPU-конвейером.'));
    grid.appendChild(integration);
    panel.appendChild(grid);

    const actions = el('div', { className: 'pulse-graphics-actions' });
    const save = el('button', { type: 'button', className: 'pulse-graphics-action primary' }, 'Сохранить профиль');
    save.addEventListener('click', savePreferences);
    const reset = el('button', { type: 'button', className: 'pulse-graphics-action' }, 'Сбросить');
    reset.addEventListener('click', resetPreferences);
    const demo = el('button', { type: 'button', className: 'pulse-graphics-action' }, 'Hephaestus · Pulse ×2 + лучи');
    demo.addEventListener('click', () => {
      if (document.getElementById('pulse-mobile-demo')) return;
      const frame = document.createElement('iframe');
      frame.id = 'pulse-mobile-demo';
      frame.title = 'Hephaestus · Pulse ×2';
      frame.src = 'hephaestus/index.html';
      frame.style.cssText = 'position:fixed;inset:0;width:100%;height:100%;background:#080e16;border:0;z-index:2147483647';
      function closeDemo(event) {
        if (event.source !== frame.contentWindow || event.origin !== location.origin || event.data !== 'pulse-close') return;
        window.removeEventListener('message', closeDemo);
        frame.remove();
        demo.focus();
      }
      window.addEventListener('message', closeDemo);
      document.body.append(frame);
      frame.focus();
    });
    actions.append(demo);
    actions.append(save, reset);
    panel.appendChild(actions);
    modal.appendChild(panel);
    modal.addEventListener('click', event => { if (event.target === modal) closeModal(); });
    modal.addEventListener('keydown', event => { if (event.key === 'Escape') closeModal(); });
    document.body.appendChild(modal);
    return modal;
  }

  function formatBytes(value) {
    const bytes = Number(value);
    if (!Number.isFinite(bytes) || bytes <= 0) return 'н/д';
    return (bytes / (1024 * 1024 * 1024)).toFixed(1) + ' GB';
  }

  const FEATURE_RUNTIME_IDS = {
    spatialReconstruction: 'spatial_sr',
    temporalReconstruction: 'temporal_sr',
    frameGeneration: 'frame_generation',
    denoising: 'denoising',
    screenSpaceEffects: 'screen_space_ao',
    hardwareRayTracing: 'hardware_ray_tracing'
  };

  const FEATURE_STATUS_TEXT = {
    REQUIRES_RENDERER_INTEGRATION: 'ожидает подключения рендерера',
    MODEL_NOT_LOADED: 'нужная модель не загружена',
    MISSING_RENDER_INPUTS: 'не хватает буферов кадра',
    UNAVAILABLE: 'не поддерживается текущей конфигурацией',
    EXPERIMENTAL: 'проверки пройдены; экспериментальный режим',
    AVAILABLE: 'доступно'
  };

  function updateFeatureStatuses() {
    const sdk = window.PulseGraphicsSDK;
    if (!sdk || typeof sdk.resolveFeature !== 'function') return;
    const modelState = capability && capability.modelState || {};
    const caps = {
      rendererIntegrated: Boolean(capability && capability.rendererIntegrated === true),
      computeBackend: Boolean(capability && capability.computeBackend === true),
      framePacing: Boolean(capability && capability.framePacing === true),
      vulkan: Boolean(capability && capability.vulkan === true),
      vulkan12OrNewer: Boolean(capability && capability.vulkan12OrNewer === true),
      rayQuery: Boolean(capability && capability.rayQuery === true),
      accelerationStructures: Boolean(capability && capability.accelerationStructures === true),
      bufferDeviceAddress: Boolean(capability && capability.bufferDeviceAddress === true),
      accelerationStructureBuild: Boolean(capability && capability.accelerationStructureBuild === true),
      spatialModelLoaded: Boolean((capability && capability.spatialModelLoaded === true) || modelState.loaded === true),
      rtxDenoiserModelLoaded: Boolean(capability && capability.rtxDenoiserModelLoaded === true)
    };
    const inputs = {
      color: Boolean(capability && (capability.renderTargetsConnected === true || capability.hasColor === true)),
      depth: Boolean(capability && (capability.depthBufferConnected === true || capability.hasDepth === true)),
      normals: Boolean(capability && (capability.normalBufferConnected === true || capability.hasNormals === true)),
      motionVectors: Boolean(capability && (capability.motionVectorsConnected === true || capability.hasMotionVectors === true)),
      reverseMotionVectors: Boolean(capability && (capability.reverseMotionVectorsConnected === true || capability.hasReverseMotionVectors === true)),
      history: Boolean(capability && (capability.historyBufferConnected === true || capability.hasHistory === true)),
      previousFrame: Boolean(capability && (capability.previousFrameConnected === true || capability.hasPreviousFrame === true)),
      nextFrame: Boolean(capability && (capability.nextFrameConnected === true || capability.hasNextFrame === true)),
      linearHdrColor: Boolean(capability && (capability.linearHdrColorConnected === true || capability.hasLinearHdrColor === true)),
      diffuseAlbedo: Boolean(capability && (capability.diffuseAlbedoConnected === true || capability.hasDiffuseAlbedo === true))
    };
    FEATURES.forEach(feature => {
      const node = document.querySelector('[data-feature-runtime-status="' + feature.key + '"]');
      if (!node) return;
      const featureId = FEATURE_RUNTIME_IDS[feature.key];
      const status = featureId ? sdk.resolveFeature(featureId, caps, inputs) : 'UNAVAILABLE';
      node.textContent = 'Runtime: ' + (FEATURE_STATUS_TEXT[status] || status);
      node.setAttribute('data-runtime-status', status);
    });
  }

  function renderDevice() {
    const node = document.getElementById('pulseGraphicsDevice');
    if (!node) return;
    node.textContent = '';
    const deviceName = capability ? [capability.manufacturer, capability.deviceModel].filter(Boolean).join(' ') : '';
    const display = capability && capability.displayWidthPixels && capability.displayHeightPixels
      ? capability.displayWidthPixels + ' × ' + capability.displayHeightPixels + ' px' : 'н/д';
    const rows = [
      ['Устройство', deviceName || 'н/д'],
      ['Android API', capability && capability.androidApiLevel != null ? capability.androidApiLevel : 'н/д'],
      ['Версия Android', capability && capability.androidRelease || 'н/д'],
      ['CPU cores', capability && capability.cpuCores != null ? capability.cpuCores : 'н/д'],
      ['RAM всего', formatBytes(capability && capability.totalMemoryBytes)],
      ['RAM свободно', formatBytes(capability && capability.availableMemoryBytes)],
      ['Low-RAM device', capability && typeof capability.lowRamDevice === 'boolean' ? (capability.lowRamDevice ? 'да' : 'нет') : 'н/д'],
      ['Android memory class', capability && capability.memoryClassMb ? capability.memoryClassMb + ' MB' : 'н/д'],
      ['Large memory class', capability && capability.largeMemoryClassMb ? capability.largeMemoryClassMb + ' MB' : 'н/д'],
      ['64-bit ABI', capability && typeof capability.supports64BitAbi === 'boolean' ? (capability.supports64BitAbi ? 'есть' : 'не обнаружен') : 'н/д'],
      ['Inference provider order', capability && capability.inferenceProviderOrder || 'н/д'],
      ['Экран', display],
      ['Частота дисплея', capability && capability.displayRefreshRateHz ? Number(capability.displayRefreshRateHz).toFixed(1) + ' Hz' : 'н/д'],
      ['OpenGL ES', capability && capability.glEsVersion || 'неизвестно'],
      ['Vulkan feature declaration', capability && capability.vulkanFeatureDeclared ? 'заявлена системой' : 'не обнаружена'],
      ['Vulkan ray query', 'нужен runtime probe в native renderer'],
      ['ONNX Runtime', capability && capability.onnxRuntimeAvailable ? capability.onnxRuntimeVersion : 'недоступен'],
      ['NNAPI delegate', capability && capability.nnapiProviderAvailable ? 'доступен; NPU не гарантирован' : 'не обнаружен'],
      ['XNNPACK CPU', capability && capability.xnnpackProviderAvailable ? 'доступен' : 'не обнаружен'],
      ['Model package', capability && capability.modelPackage || 'не проверен'],
      ['Spatial SR model', capability && (capability.spatialModelLoaded || (capability.modelState && capability.modelState.loaded)) ? 'загружена' : 'не загружена'],
      ['RTX denoiser model', capability && capability.rtxDenoiserModelLoaded ? 'загружена' : 'не загружена'],
      ['WebGL 2', capability && capability.webgl2 ? 'обнаружен в WebView' : 'не обнаружен'],
      ['WebGPU', capability && capability.webgpu ? 'обнаружен в WebView' : 'не обнаружен']
    ];
    rows.forEach(([name, value]) => {
      const row = el('div', { className: 'pulse-graphics-row' });
      row.append(el('span', {}, name), el('span', { className: 'pulse-graphics-pill' }, String(value)));
      node.appendChild(row);
    });
    if (capability && capability.supportedAbis) node.appendChild(el('p', { className: 'pulse-graphics-muted' }, 'ABI: ' + capability.supportedAbis));
  }

  function renderModelState() {
    const node = document.getElementById('pulseGraphicsModelState');
    const load = document.getElementById('pulseGraphicsModelLoad');
    const unload = document.getElementById('pulseGraphicsModelUnload');
    if (!node || !load || !unload) return;
    const packageState = String(capability && capability.modelPackage || 'MODEL_WEIGHTS_NOT_BUNDLED');
    const packagePresent = packageState.startsWith('SIGNED_PACKAGE_PRESENT');
    const modelState = capability && capability.modelState || {};
    if (modelState.loaded) {
      node.textContent = 'Модель загружена и проверена подписью. Execution provider: ' + (modelState.provider || 'неизвестен') + '.';
    } else if (modelState.state === 'MODEL_PACKAGE_REJECTED') {
      node.textContent = 'Пакет модели отклонён проверкой подписи или ABI. Запуск запрещён.';
    } else if (modelState.state === 'THERMAL_GUARD_BLOCKED') {
      node.textContent = 'Загрузка остановлена Thermal Guard: температура устройства слишком высокая. Дайте телефону остыть и повторите попытку.';
    } else if (modelState.state === 'MEMORY_BUDGET_EXCEEDED') {
      node.textContent = 'Недостаточно свободной памяти для безопасной загрузки модели. Закройте тяжёлые приложения и повторите попытку.';
    } else if (modelState.state === 'MEMORY_INFO_UNAVAILABLE') {
      node.textContent = 'Android не предоставил сведения о свободной памяти. Для безопасности загрузка модели отменена.';
    } else if (modelState.state === 'THERMAL_STATUS_UNAVAILABLE') {
      node.textContent = 'Android не предоставил сведения о температурном состоянии. Для безопасности загрузка модели отменена.';
    } else if (modelState.state === 'MODEL_LOAD_FAILED') {
      node.textContent = 'Пакет найден, но ONNX Runtime не смог открыть модель (' + (modelState.reason || 'ошибка') + ').';
    } else if (packagePresent) {
      node.textContent = 'Пакет найден. Перед использованием будет проверена ECDSA-подпись, SHA-256 и ABI модели.';
    } else {
      node.textContent = 'Обученных весов пока нет. Загрузить нечего: сначала нужен обученный ONNX-пакет с подписью.';
    }
    load.disabled = !packagePresent || Boolean(modelState.loaded);
    unload.disabled = !Boolean(modelState.loaded);
  }

  function renderRtxDenoiserState() {
    const node = document.getElementById('pulseGraphicsRtxDenoiserState');
    const load = document.getElementById('pulseGraphicsRtxDenoiserLoad');
    const unload = document.getElementById('pulseGraphicsRtxDenoiserUnload');
    if (!node || !load || !unload) return;
    const state = capability && capability.rtxDenoiserModelState || {};
    const present = state.packagePresent === true;
    if (state.loaded) {
      node.textContent = 'Отдельная RTX Neural модель проверена и загружена через ' +
        (state.provider || 'неизвестный provider') +
        '. ABI: 10×64×64 HDR/depth/normals/albedo → RGB 64×64. Модель остаётся исследовательской; production и игровой renderer не активированы.';
    } else if (state.state === 'MODEL_PACKAGE_REJECTED') {
      node.textContent = 'RTX пакет отклонён: не прошли pin ключа, ECDSA подпись, SHA-256 или ABI. Запуск запрещён.';
    } else if (state.state === 'THERMAL_GUARD_BLOCKED') {
      node.textContent = 'Загрузка RTX модели заблокирована Thermal Guard. Дайте устройству остыть и повторите попытку.';
    } else if (state.state === 'MEMORY_BUDGET_EXCEEDED') {
      node.textContent = 'Свободной памяти недостаточно для безопасной загрузки RTX модели.';
    } else if (state.state === 'MODEL_LOAD_FAILED' || state.state === 'NO_COMPATIBLE_INFERENCE_PROVIDER') {
      node.textContent = 'RTX пакет найден, но inference session не запущена: ' + (state.reason || state.state) + '.';
    } else if (present) {
      node.textContent = 'RTX пакет найден. Перед загрузкой будут проверены владелец ключа, ECDSA подпись, SHA-256, 10-канальный ABI и исследовательские метрики.';
    } else {
      node.textContent = 'Подписанные RTX веса пока не добавлены. Пространственная x2 модель не используется как подмена RTX denoiser.';
    }
    load.disabled = !present || Boolean(state.loaded);
    unload.disabled = !Boolean(state.loaded);
  }

  async function loadRtxDenoiserModel() {
    const bridge = window.PulseGraphicsNative;
    if (!bridge || typeof bridge.loadRtxDenoiserModel !== 'function') {
      setStatus('Нативная загрузка RTX Denoiser недоступна в этой сборке.', true);
      return;
    }
    const button = document.getElementById('pulseGraphicsRtxDenoiserLoad');
    if (button) button.disabled = true;
    setStatus('Проверяем отдельный RTX пакет и открываем ONNX inference session…');
    try {
      const result = await bridge.loadRtxDenoiserModel();
      capability.rtxDenoiserModelState = await bridge.getRtxDenoiserModelState();
      capability.rtxDenoiserModelLoaded = capability.rtxDenoiserModelState.loaded === true;
      if (result && result.loaded) {
        setStatus('RTX Neural Denoiser загружен через ' + result.provider +
          '. Это подтверждает работу модели на одном tile ABI, но не подключение игрового renderer или аппаратного ray tracing.');
      } else {
        setStatus('RTX Denoiser не загружен: ' + (result && result.state || 'ошибка') +
          (result && result.reason ? ' (' + result.reason + ')' : ''), true);
      }
    } catch (error) {
      setStatus('Ошибка загрузки RTX Denoiser: ' + (error && error.message || 'неизвестная ошибка'), true);
    }
    renderRtxDenoiserState();
    renderDevice();
    updateFeatureStatuses();
  }

  async function unloadRtxDenoiserModel() {
    const bridge = window.PulseGraphicsNative;
    if (!bridge || typeof bridge.unloadRtxDenoiserModel !== 'function') {
      setStatus('Нативная выгрузка RTX Denoiser недоступна в этой сборке.', true);
      return;
    }
    try {
      await bridge.unloadRtxDenoiserModel();
      capability.rtxDenoiserModelState = await bridge.getRtxDenoiserModelState();
      capability.rtxDenoiserModelLoaded = capability.rtxDenoiserModelState.loaded === true;
      renderRtxDenoiserState();
      renderDevice();
      updateFeatureStatuses();
      setStatus('RTX Denoiser выгружен; ONNX inference session закрыта.');
    } catch (error) {
      setStatus('Не удалось выгрузить RTX Denoiser: ' + (error && error.message || 'ошибка'), true);
    }
  }

  async function loadModel() {
    const bridge = window.PulseGraphicsNative;
    if (!bridge || typeof bridge.loadModel !== 'function') {
      setStatus('Нативная загрузка модели недоступна в этой сборке.', true);
      return;
    }
    const button = document.getElementById('pulseGraphicsModelLoad');
    if (button) button.disabled = true;
    setStatus('Проверяем подпись и загружаем PULSE-модель в ONNX Runtime…');
    try {
      const result = await bridge.loadModel();
      capability.modelState = await bridge.getModelState();
      capability.spatialModelLoaded = capability.modelState.loaded === true;
      if (result && result.loaded) {
        setStatus('PULSE-модель проверена и загружена через ' + result.provider + '. Это подтверждает inference session, но не игровую интеграцию рендерера.');
      } else {
        setStatus('Модель не загружена: ' + (result && result.state ? result.state : 'ошибка') +
          (result && result.reason ? ' (' + result.reason + ')' : ''), true);
      }
    } catch (error) {
      setStatus('Ошибка загрузки PULSE-модели: ' + (error && error.message ? error.message : 'неизвестная ошибка'), true);
    }
    renderModelState();
    renderDevice();
    updateFeatureStatuses();
  }

  async function unloadModel() {
    const bridge = window.PulseGraphicsNative;
    if (!bridge || typeof bridge.unloadModel !== 'function') {
      setStatus('Нативная выгрузка модели недоступна в этой сборке.', true);
      return;
    }
    try {
      await bridge.unloadModel();
      capability.modelState = await bridge.getModelState();
      capability.spatialModelLoaded = capability.modelState.loaded === true;
      renderModelState();
      renderDevice();
      updateFeatureStatuses();
      setStatus('PULSE-модель выгружена; память inference session освобождена.');
    } catch (error) {
      setStatus('Не удалось выгрузить модель: ' + (error && error.message ? error.message : 'ошибка'), true);
    }
  }

  function syncControls() {
    const select = document.getElementById('pulseGraphicsMode');
    if (select) select.value = preferences.mode;
    FEATURES.forEach(feature => {
      const input = document.querySelector('[data-feature="' + feature.key + '"]');
      if (input) input.checked = Boolean(preferences[feature.key]);
    });
  }

  async function refresh() {
    const webgl2 = (() => {
      try { return Boolean(document.createElement('canvas').getContext('webgl2')); }
      catch (_) { return false; }
    })();
    const webgpu = typeof navigator !== 'undefined' && Boolean(navigator.gpu);
    capability = { webgl2, webgpu, rendererIntegrated: false, computeBackend: false };
    let bridgeAvailable = false;
    try {
      const bridge = window.PulseGraphicsNative;
      if (bridge && typeof bridge.getCapabilities === 'function') {
        capability = { ...capability, ...(await bridge.getCapabilities()), webgl2, webgpu };
        bridgeAvailable = true;
      }
      if (bridge && typeof bridge.getState === 'function') {
        const state = await bridge.getState();
        if (state && state.mode && MODES.some(mode => mode[0] === state.mode)) preferences.mode = state.mode;
        FEATURES.forEach(feature => {
          const nativeKey = feature.key;
          if (state && typeof state[nativeKey] === 'boolean') preferences[feature.key] = state[nativeKey];
        });
      }
      if (bridge && typeof bridge.getModelState === 'function') {
        capability.modelState = await bridge.getModelState();
        capability.spatialModelLoaded = capability.modelState.loaded === true;
      }
      if (bridge && typeof bridge.getRtxDenoiserModelState === 'function') {
        capability.rtxDenoiserModelState = await bridge.getRtxDenoiserModelState();
        capability.rtxDenoiserModelLoaded = capability.rtxDenoiserModelState.loaded === true;
      }
    } catch (error) {
      setStatus('Нативная диагностика недоступна: ' + (error && error.message ? error.message : 'ошибка моста') +
        '. Показаны только возможности WebView; данные не подменяются.', true);
    }
    renderDevice();
    renderModelState();
    renderRtxDenoiserState();
    updateFeatureStatuses();
    syncControls();
    const connected = Boolean(capability.rendererIntegrated);
    document.getElementById('pulseGraphicsPipeline').textContent = connected
      ? 'Renderer зарегистрирован. Каждая функция всё равно должна пройти runtime validation.'
      : 'Renderer не подключён. Профиль сохраняет намерение пользователя; обработка кадров другой игры не выполняется.';
    setStatus(bridgeAvailable
      ? 'Диагностика Android и ONNX Runtime завершена. NNAPI/XNNPACK подтверждены runtime; это ещё не означает, что обученные веса загружены или renderer передаёт кадры модели.'
      : 'Нативный мост недоступен. Отображается только диагностика WebView; графические функции не считаются активными.', !bridgeAvailable || !connected);
  }

  function runContractTest() {
    const sdk = window.PulseGraphicsSDK;
    if (!sdk) return setStatus('JavaScript SDK не загружен.', true);
    const descriptor = {
      abiVersion: sdk.ABI_VERSION, frameId: 1, timestampNs: 1000000,
      color: { handle: 1, width: 1280, height: 720, format: 'rgba16f' },
      depth: { handle: 2, width: 1280, height: 720, format: 'r16f' },
      motionVectors: { handle: 3, width: 1280, height: 720, format: 'rg16f' }
    };
    const result = sdk.validateFramePacket(descriptor);
    setStatus(result.valid
      ? 'Тестовый описатель кадра прошёл проверку. Проверены только метаданные, не GPU rendering или FPS.'
      : 'Контракт кадра отклонён: ' + result.errors.join(', '), !result.valid);
  }

  async function savePreferences() {
    preferences.mode = document.getElementById('pulseGraphicsMode')?.value || 'balanced';
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(preferences)); } catch (_) { /* local storage optional */ }
    try {
      const bridge = window.PulseGraphicsNative;
      if (bridge && typeof bridge.setMode === 'function') {
        const result = await bridge.setMode({
          mode: preferences.mode,
          spatialReconstruction: Boolean(preferences.spatialReconstruction),
          temporalReconstruction: Boolean(preferences.temporalReconstruction),
          frameGeneration: Boolean(preferences.frameGeneration),
          denoising: Boolean(preferences.denoising),
          screenSpaceEffects: Boolean(preferences.screenSpaceEffects),
          hardwareRayTracing: Boolean(preferences.hardwareRayTracing)
        });
        if (!result || !result.saved) throw new Error('native preferences were not persisted');
        setStatus('Профиль сохранён в Android. Renderer не подключён: эффекты ожидают интеграции и не активируются в сторонней игре.');
      } else {
        setStatus('Профиль сохранён только локально в интерфейсе. Нативный мост недоступен.', true);
      }
    } catch (error) {
      setStatus('Не удалось сохранить профиль в Android: ' + (error && error.message ? error.message : 'ошибка'), true);
    }
  }

  async function resetPreferences() {
    preferences = { mode: 'balanced' };
    FEATURES.forEach(feature => { preferences[feature.key] = false; });
    syncControls();
    await savePreferences();
  }

  async function openModal() {
    const modal = buildModal();
    modal.classList.add('pulse-open');
    modal.focus();
    await refresh();
  }

  function closeModal() {
    const modal = document.getElementById(MODAL_ID);
    if (modal) modal.classList.remove('pulse-open');
  }

  function init() {
    if (!document.body || document.getElementById('pulseGraphicsOpen')) return;
    readPreferences();
    const button = el('button', { id: 'pulseGraphicsOpen', type: 'button', className: 'pulse-graphics-open' }, '◈  PULSE GRAPHICS LAB');
    button.addEventListener('click', openModal);
    const anchor = document.getElementById('pulseGamingSession');
    if (anchor && anchor.parentNode) anchor.parentNode.insertBefore(button, anchor.nextSibling);
    else {
      button.style.position = 'fixed';
      button.style.right = '14px';
      button.style.bottom = '76px';
      button.style.zIndex = '9998';
      document.body.appendChild(button);
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init, { once: true });
  else init();
})();