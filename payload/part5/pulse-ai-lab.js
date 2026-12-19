(() => {
  'use strict';
  const MODAL_ID = 'pulseAiLabModal';
  const TRAINING_BACKEND = 'UNAVAILABLE';
  let snapshot = null;

  const el = (tag, attrs, text) => {
    const node = document.createElement(tag);
    Object.entries(attrs || {}).forEach(([key, value]) => {
      if (key === 'className') node.className = value;
      else node.setAttribute(key, value);
    });
    if (text != null) node.textContent = text;
    return node;
  };

  function styles() {
    if (document.getElementById('pulseAiLabStyles')) return;
    const style = el('style', { id: 'pulseAiLabStyles' });
    style.textContent = [
      '#pulseAiLabModal{position:fixed;inset:0;z-index:10060;display:none;align-items:center;justify-content:center;padding:12px;background:rgba(2,6,16,.9);backdrop-filter:blur(14px);color:#e8f1ff}',
      '#pulseAiLabModal.pai-open{display:flex}',
      '.pulse-ai-open{display:inline-flex;align-items:center;gap:8px;margin:12px 0 12px 8px;padding:11px 15px;border:1px solid rgba(167,139,250,.5);border-radius:13px;background:linear-gradient(135deg,rgba(109,40,217,.2),rgba(8,145,178,.14));color:inherit;font-weight:800;cursor:pointer}',
      '.pai-panel{width:min(980px,100%);max-height:min(92dvh,900px);overflow:auto;border:1px solid rgba(140,130,220,.3);border-radius:22px;background:radial-gradient(ellipse at 90% 0%,rgba(91,70,170,.2),transparent 42%),linear-gradient(155deg,#11182b,#080d18 70%);box-shadow:0 24px 80px rgba(0,0,0,.55);padding:clamp(16px,3vw,28px)}',
      '.pai-head{display:flex;align-items:flex-start;justify-content:space-between;gap:14px;margin-bottom:16px}',
      '.pai-eyebrow{font-size:10px;letter-spacing:.2em;color:#c4b5fd;font-weight:900}',
      '.pai-title{font-size:clamp(24px,4vw,34px);font-weight:850;margin:5px 0}',
      '.pai-sub{font-size:13px;line-height:1.55;color:#aab7ce;max-width:740px}',
      '.pai-close,.pai-action{border:1px solid #39425e;background:#111b30;color:#edf2ff;border-radius:11px;padding:10px 13px;font-weight:750;cursor:pointer}',
      '.pai-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:11px}',
      '.pai-card{min-width:0;border:1px solid rgba(130,145,190,.22);border-radius:15px;background:rgba(14,24,43,.78);padding:14px}',
      '.pai-card h3{margin:0 0 10px;font-size:14px}',
      '.pai-row{display:flex;justify-content:space-between;gap:12px;padding:8px 0;border-bottom:1px solid rgba(130,145,190,.14);font-size:12px}',
      '.pai-row:last-child{border-bottom:0}.pai-row span:first-child{color:#9eacc4}.pai-row strong{text-align:right;overflow-wrap:anywhere}',
      '.pai-status{padding:12px 14px;margin:12px 0;border-radius:12px;background:rgba(109,40,217,.12);border:1px solid rgba(167,139,250,.25);font-size:12px;line-height:1.6;color:#e0d7ff}',
      '.pai-warning{background:rgba(180,83,9,.12);border-color:rgba(251,191,36,.28);color:#fde7bd}',
      '.pai-muted{font-size:12px;line-height:1.6;color:#9eacc4}',
      '.pai-actions{display:flex;flex-wrap:wrap;gap:9px;margin-top:14px}',
      '.pai-action.primary{background:linear-gradient(110deg,#5b21b6,#0e7490);border-color:#a78bfa}',
      '.pai-action:disabled{opacity:.42;cursor:not-allowed}',
      '.pai-foot{margin-top:14px;padding-top:12px;border-top:1px solid rgba(130,145,190,.16);font-size:11px;line-height:1.6;color:#8f9db5}',
      '@media(max-width:680px){.pai-grid{grid-template-columns:1fr}.pai-panel{border-radius:16px;padding:15px}.pai-head{gap:8px}}',
      '@media(prefers-reduced-motion:reduce){#pulseAiLabModal{backdrop-filter:none}}'
    ].join('\n');
    document.head.appendChild(style);
  }

  function formatBytes(value) {
    const bytes = Number(value);
    if (!Number.isFinite(bytes) || bytes <= 0) return 'Недоступно';
    return (bytes / (1024 * 1024 * 1024)).toFixed(1) + ' GB';
  }

  function row(label, value) {
    const node = el('div', { className: 'pai-row' });
    node.append(el('span', {}, label), el('strong', {}, value == null || value === '' ? 'Недоступно' : String(value)));
    return node;
  }

  function card(title, rows) {
    const node = el('section', { className: 'pai-card' });
    node.appendChild(el('h3', {}, title));
    rows.forEach(([label, value]) => node.appendChild(row(label, value)));
    return node;
  }

  function bridge() {
    const api = window.PulseGraphicsNative;
    if (!api || typeof api.getCapabilities !== 'function' || typeof api.getModelState !== 'function') return null;
    return api;
  }

  function setStatus(message, warning) {
    const node = document.getElementById('pulseAiLabStatus');
    if (!node) return;
    node.textContent = message;
    node.classList.toggle('pai-warning', Boolean(warning));
  }

  function render() {
    const target = document.getElementById('pulseAiLabGrid');
    if (!target || !snapshot) return;
    target.replaceChildren();
    const c = snapshot.capabilities || {};
    const m = snapshot.model || {};
    target.append(
      card('Вычислительная платформа', [
        ['Устройство', [c.manufacturer, c.deviceModel].filter(Boolean).join(' ') || 'Недоступно'],
        ['Android API', c.androidApiLevel ?? 'Недоступно'],
        ['Версия Android', c.androidRelease || 'Недоступно'],
        ['Архитектура ABI', c.supportedAbis || 'Недоступно'],
        ['CPU cores', c.cpuCores ?? 'Недоступно'],
        ['RAM всего', formatBytes(c.totalMemoryBytes)],
        ['RAM свободно', formatBytes(c.availableMemoryBytes)],
        ['Экран', c.displayWidthPixels && c.displayHeightPixels ? c.displayWidthPixels + ' × ' + c.displayHeightPixels + ' px' : 'Недоступно'],
        ['Частота дисплея', c.displayRefreshRateHz ? Number(c.displayRefreshRateHz).toFixed(1) + ' Hz' : 'Недоступно'],
        ['OpenGL ES', c.glEsVersion || 'Недоступно'],
        ['Vulkan feature declaration', c.vulkanFeatureDeclared === true ? 'Объявлено системой' : 'Не подтверждено'],
        ['Compute declaration', c.computeFeatureDeclared === true ? 'Есть декларация' : 'Не подтверждено'],
        ['GPU memory', c.gpuMemory === 'UNAVAILABLE_SHARED_OR_DRIVER_MANAGED' ? 'Общая память; отдельная VRAM не раскрывается Android' : (c.gpuMemory || 'Недоступно')]
      ]),
      card('Нейросетевой runtime', [
        ['ONNX Runtime', c.onnxRuntimeAvailable ? (c.onnxRuntimeVersion || 'Подключён') : 'Недоступен'],
        ['NNAPI provider', c.nnapiProviderAvailable ? 'Доступен' : 'Недоступен'],
        ['XNNPACK provider', c.xnnpackProviderAvailable ? 'Доступен' : 'Недоступен'],
        ['CPU provider', c.cpuProviderAvailable ? 'Доступен' : 'Недоступен'],
        ['Порядок выбора', c.inferenceProviderOrder || 'NONE']
      ]),
      card('PULSE x2 · модель', [
        ['Пакет весов', c.modelPackage || c.modelWeights || 'Не найден'],
        ['Состояние', m.state || 'NOT_LOADED'],
        ['Загружена', m.loaded === true ? 'Да' : 'Нет'],
        ['Inference provider', m.provider || 'Не выбран'],
        ['Подпись', c.signatureVerifierAvailable ? 'Проверка доступна при загрузке' : 'Проверка недоступна']
      ]),
      card('Обучение на устройстве', [
        ['Training backend', TRAINING_BACKEND],
        ['Состояние обучения', 'НЕ ЗАПУЩЕНО'],
        ['Эпохи / прогресс', 'Нет обучающей сессии'],
        ['GPU training', 'Не реализовано'],
        ['Температура / RAM telemetry', 'Не подключена к тренеру']
      ])
    );
    const load = document.getElementById('pulseAiLabLoad');
    const unload = document.getElementById('pulseAiLabUnload');
    const packageReady = String(c.modelPackage || '').startsWith('SIGNED_PACKAGE_PRESENT');
    if (load) load.disabled = !packageReady || m.loaded === true || !bridge();
    if (unload) unload.disabled = m.loaded !== true || !bridge();
    const training = document.getElementById('pulseAiLabTrain');
    if (training) training.disabled = true;
  }

  async function refresh() {
    const api = bridge();
    if (!api) {
      snapshot = { capabilities: {}, model: {} };
      render();
      setStatus('Нативный Android bridge недоступен. Показаны только безопасные значения по умолчанию.', true);
      return;
    }
    setStatus('Читаем реальные возможности Android и состояние ONNX Runtime…', false);
    try {
      const [capabilities, model] = await Promise.all([api.getCapabilities(), api.getModelState()]);
      snapshot = { capabilities: capabilities || {}, model: model || {} };
      render();
      const c = snapshot.capabilities;
      const ready = c.onnxRuntimeAvailable && String(c.modelPackage || '').startsWith('SIGNED_PACKAGE_PRESENT');
      setStatus(ready
        ? 'Подписанный пакет найден. Перед загрузкой Android повторно проверит подпись, хэш, ABI, память и температуру.'
        : 'Runtime может быть подключён, но одобренного подписанного PULSE x2 пакета нет. Обучение на телефоне ещё не реализовано; прогресс не имитируется.',
        !ready);
    } catch (error) {
      snapshot = { capabilities: {}, model: {} };
      render();
      setStatus('Не удалось получить состояние AI runtime: ' + (error && error.message ? error.message : 'ошибка bridge'), true);
    }
  }

  async function loadModel() {
    const api = bridge();
    if (!api || typeof api.loadModel !== 'function') return;
    setStatus('Проверяем подписанный пакет и ограничения устройства перед загрузкой…', false);
    try {
      const result = await api.loadModel();
      await refresh();
      if (!result || result.loaded !== true) setStatus('Модель не загружена: ' + (result && (result.reason || result.state) || 'неизвестная причина'), true);
    } catch (error) {
      setStatus('Загрузка модели отклонена: ' + (error && error.message ? error.message : 'ошибка'), true);
    }
  }

  async function unloadModel() {
    const api = bridge();
    if (!api || typeof api.unloadModel !== 'function') return;
    try {
      await api.unloadModel();
      await refresh();
      setStatus('Сессия модели выгружена. Память inference освобождена.');
    } catch (error) {
      setStatus('Не удалось выгрузить модель: ' + (error && error.message ? error.message : 'ошибка'), true);
    }
  }

  function close() {
    const modal = document.getElementById(MODAL_ID);
    if (modal) modal.classList.remove('pai-open');
  }

  function open() {
    const modal = document.getElementById(MODAL_ID);
    if (!modal) return;
    modal.classList.add('pai-open');
    modal.focus();
    refresh();
  }

  function init() {
    if (!document.body || document.getElementById('pulseAiLabOpen')) return;
    styles();
    const button = el('button', { id: 'pulseAiLabOpen', type: 'button', className: 'pulse-ai-open' }, '◉  PULSE AI LAB');
    button.addEventListener('click', open);
    const graphics = document.getElementById('pulseGraphicsOpen');
    if (graphics && graphics.parentNode) graphics.parentNode.insertBefore(button, graphics.nextSibling);
    else {
      button.style.position = 'fixed';
      button.style.right = '14px';
      button.style.bottom = '126px';
      button.style.zIndex = '9998';
      document.body.appendChild(button);
    }

    const modal = el('div', { id: MODAL_ID, role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': 'pulseAiLabTitle', tabindex: '-1' });
    const panel = el('div', { className: 'pai-panel' });
    const head = el('div', { className: 'pai-head' });
    const title = el('div');
    title.append(
      el('div', { className: 'pai-eyebrow' }, 'PULSE BLACK HOLE · NEURAL LAB'),
      el('div', { id: 'pulseAiLabTitle', className: 'pai-title' }, 'PULSE AI Training Lab'),
      el('div', { className: 'pai-sub' }, 'Центр диагностики нейросетевого runtime, модели PULSE x2 и готовности к обучению. Все статусы поступают из Android bridge; неподключённые возможности явно отмечаются.')
    );
    const closeButton = el('button', { type: 'button', className: 'pai-close', 'aria-label': 'Закрыть AI Lab' }, 'Закрыть');
    closeButton.addEventListener('click', close);
    head.append(title, closeButton);
    panel.append(head, el('div', { id: 'pulseAiLabStatus', className: 'pai-status', role: 'status' }, 'Ожидание диагностики…'));
    panel.appendChild(el('div', { id: 'pulseAiLabGrid', className: 'pai-grid' }));
    const actions = el('div', { className: 'pai-actions' });
    const refreshButton = el('button', { type: 'button', className: 'pai-action' }, 'Обновить диагностику');
    refreshButton.addEventListener('click', refresh);
    const loadButton = el('button', { id: 'pulseAiLabLoad', type: 'button', className: 'pai-action primary' }, 'Загрузить PULSE x2');
    loadButton.addEventListener('click', loadModel);
    const unloadButton = el('button', { id: 'pulseAiLabUnload', type: 'button', className: 'pai-action' }, 'Выгрузить модель');
    unloadButton.addEventListener('click', unloadModel);
    const trainButton = el('button', { id: 'pulseAiLabTrain', type: 'button', className: 'pai-action primary', disabled: 'disabled', title: 'Обучающий backend ещё не подключён' }, 'Начать обучение');
    trainButton.disabled = true;
    actions.append(refreshButton, loadButton, unloadButton, trainButton);
    panel.appendChild(actions);
    panel.appendChild(el('div', { className: 'pai-foot' },
      'Важно: ONNX inference — это запуск уже обученных весов, а не обучение. Для реального обучения нужны отдельный Android training backend, GPU compute kernel, датасет, checkpoint/resume и независимый quality gate. Vulkan feature declaration сама по себе не подтверждает доступность GPU training или ray query.'));
    modal.appendChild(panel);
    modal.addEventListener('click', event => { if (event.target === modal) close(); });
    document.addEventListener('keydown', event => { if (event.key === 'Escape') close(); });
    document.body.appendChild(modal);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init, { once: true });
  else init();
})();