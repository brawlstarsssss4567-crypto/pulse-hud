import { readFile, writeFile, mkdir } from "node:fs/promises";
import { dirname } from "node:path";
const root = process.cwd();
async function replaceOnce(file, before, after) {
  const path = root + "/" + file;
  const source = await readFile(path, "utf8");
  if (!source.includes(before)) throw new Error("Patch anchor not found in " + file);
  await writeFile(path, source.replace(before, after), "utf8");
}
async function replaceRegex(file, pattern, after) {
  const path = root + "/" + file;
  const source = await readFile(path, "utf8");
  if (!pattern.test(source)) throw new Error("Regex patch anchor not found in " + file);
  await writeFile(path, source.replace(pattern, after), "utf8");
}
async function writeLines(file, lines) {
  const path = root + "/" + file;
  await mkdir(dirname(path), { recursive: true });
  await writeFile(path, lines.join("\n") + "\n", "utf8");
}
await writeLines("www/js/device/native-bridge.js", [
  "/** Capacitor native plugin resolver for a static, non-bundled WebView. */",
  "export function resolveNativePlugin(name, capacitor = globalThis.Capacitor) {",
  "  if (!name || !capacitor) return null;",
  "  const injected = capacitor.Plugins?.[name];",
  "  if (injected && (typeof injected === 'object' || typeof injected === 'function')) return injected;",
  "  if (typeof capacitor.registerPlugin === 'function') {",
  "    try { const registered = capacitor.registerPlugin(name); if (registered) return registered; } catch { }",
  "  }",
  "  return null;",
  "}",
  "export function getNativeBridgeStatus(name, capacitor = globalThis.Capacitor) {",
  "  const plugin = resolveNativePlugin(name, capacitor);",
  "  const injected = Boolean(plugin || typeof capacitor?.toNative === 'function' || typeof capacitor?.nativePromise === 'function' || (Array.isArray(capacitor?.PluginHeaders) && capacitor.PluginHeaders.length > 0));",
  "  const platform = capacitor?.getPlatform?.() || capacitor?.platform || (injected ? 'native' : 'web');",
  "  const isNative = typeof capacitor?.isNativePlatform === 'function' ? Boolean(capacitor.isNativePlatform()) || injected : platform !== 'web' || injected;",
  "  return { platform, isNative, pluginAvailable: Boolean(plugin), source: plugin ? (capacitor?.Plugins?.[name] === plugin ? 'injected-registry' : 'registerPlugin') : 'missing', reason: plugin ? null : (isNative ? 'native-plugin-not-registered' : 'web-platform') };",
  "}"
]);
// Resolve the bridge independently of the exact imports used by the Astra/Part 1–3 source.
await replaceRegex("www/js/native-controls.js", /^/, "import { resolveNativePlugin, getNativeBridgeStatus } from './device/native-bridge.js';\\n");
await replaceRegex("www/js/native-controls.js",
  /const capacitor = globalThis\\.Capacitor;\\s*(?:const|let) native = [\\s\\S]*?;/,
  "const capacitor = globalThis.Capacitor;\\nlet native = resolveNativePlugin('PulseTelemetry', capacitor);\\nconst nativeBridgeStatus = getNativeBridgeStatus('PulseTelemetry', capacitor);\\nconst refreshNativeBridge = () => { native = resolveNativePlugin('PulseTelemetry', globalThis.Capacitor); return native; };\\nwindow.addEventListener('focus', refreshNativeBridge);\\nwindow.addEventListener('pageshow', refreshNativeBridge);"
);
await replaceOnce("www/js/native-controls.js",
  "  window.PulseGraphicsNative = Object.freeze({\n    getCapabilities: () => native.getGraphicsCapabilities(),\n    getState: () => native.getGraphicsState(),\n    setMode: options => native.setGraphicsMode(options),\n    getModelState: () => native.getGraphicsModelState(),\n    loadModel: () => native.loadGraphicsModel(),\n    unloadModel: () => native.unloadGraphicsModel()\n  });",
  "  const getGraphicsNative = () => {\n    const currentCapacitor = window.Capacitor;\n    if (currentCapacitor?.Plugins?.PulseTelemetry) return currentCapacitor.Plugins.PulseTelemetry;\n    if (typeof currentCapacitor?.registerPlugin === 'function') {\n      try { return currentCapacitor.registerPlugin('PulseTelemetry'); } catch (_) { return null; }\n    }\n    return null;\n  };\n  const graphicsCall = (method, payload) => {\n    const plugin = getGraphicsNative();\n    if (!plugin || typeof plugin[method] !== 'function') {\n      return Promise.reject(new Error('Android PulseTelemetry bridge is unavailable. Reopen the app or rebuild the Android package.'));\n    }\n    try { return Promise.resolve(payload === undefined ? plugin[method]() : plugin[method](payload)); }\n    catch (error) { return Promise.reject(error); }\n  };\n  window.PulseGraphicsNative = Object.freeze({\n    getCapabilities: () => graphicsCall('getGraphicsCapabilities'),\n    getState: () => graphicsCall('getGraphicsState'),\n    setMode: options => graphicsCall('setGraphicsMode', options),\n    getModelState: () => graphicsCall('getGraphicsModelState'),\n    loadModel: () => graphicsCall('loadGraphicsModel'),\n    unloadModel: () => graphicsCall('unloadGraphicsModel')\n  });"
);
await replaceOnce("www/js/native-controls.js",
  "function renderPermissionState(state) {\n  latestPermissionState = state;",
  "function renderPermissionState(state) {\n  const previous = latestPermissionState;\n  latestPermissionState = state;"
);
await replaceOnce("www/js/native-controls.js",
  "  if ($('accessStatusGrid')) $('accessStatusGrid').replaceChildren(...rows.map(([name, value]) => row(name, value)));\n}",
  [
    "  if ($('accessStatusGrid')) $('accessStatusGrid').replaceChildren(...rows.map(([name, value]) => row(name, value)));",
    "  const changed = !previous || previous.overlayPermissionGranted !== state.overlayPermissionGranted;",
    "  if (changed && $('overlayStatus')) {",
    "    if (!state.overlayConsentGranted) $('overlayStatus').textContent = 'Сначала включите согласие на плавающий HUD в разделе «Доступы».';",
    "    else if (!state.overlayPermissionGranted) $('overlayStatus').textContent = 'Нужно разрешить PULSE HUD отображаться поверх других приложений.';",
    "    else if (!state.notificationConsentGranted) $('overlayStatus').textContent = 'Согласие на постоянное уведомление выключено. Включите его в разделе «Доступы». ';",
    "    else if (!state.notificationPermissionGranted) $('overlayStatus').textContent = 'Разрешение на показ уведомлений выключено в Android. Включите его, чтобы запустить системный HUD.';",
    "    else $('overlayStatus').textContent = state.serviceRunning ? 'Разрешения выданы. Системный HUD отмечен как запущенный.' : 'Разрешение «Поверх других приложений» получено. Теперь можно запустить системный HUD.';",
    "  }",
    "}"
  ].join("\n")
);
await replaceRegex("www/js/native-controls.js",
  /\['RAM устройства', device\.memoryTotalBytes \? \x60[^\n]*\x60 : 'Недоступно'\],/,
  "['RAM устройства', Number.isFinite(device.memoryTotalBytes) && Number.isFinite(device.memoryAvailableBytes) && device.memoryTotalBytes > 0 ? ((device.memoryTotalBytes - device.memoryAvailableBytes) / 1073741824).toFixed(1) + ' / ' + (device.memoryTotalBytes / 1073741824).toFixed(1) + ' GB' : 'Недоступно'],"
);
await replaceOnce("www/js/native-controls.js",
  [
    "  document.addEventListener('visibilitychange', () => {",
    "    if (document.hidden && sensorStreaming) native.setSensorStreaming({ enabled: false }).finally(() => { sensorStreaming = false; });",
    "    else { refreshPermissionState(); refreshProfileState(); refreshNativeData(); }",
    "  });",
    "  refreshPermissionState().then(state => { if (state && !state.onboardingComplete) openPermissionModal(); });",
    "} else {",
    "  addUnavailableState();",
    "}"
  ].join("\n"),
  [
    "  const refreshAfterResume = () => {",
    "    if (document.hidden) return;",
    "    refreshPermissionState(); refreshProfileState(); refreshNativeData();",
    "  };",
    "  document.addEventListener('visibilitychange', () => {",
    "    if (document.hidden && sensorStreaming) native.setSensorStreaming({ enabled: false }).finally(() => { sensorStreaming = false; });",
    "    else refreshAfterResume();",
    "  });",
    "  window.addEventListener('focus', refreshAfterResume);",
    "  window.addEventListener('pageshow', refreshAfterResume);",
    "  refreshPermissionState().then(state => { if (state && !state.onboardingComplete) openPermissionModal(); });",
    "} else {",
    "  addUnavailableState();",
    "  if (nativeBridgeStatus.isNative) {",
    "    const message = 'Android обнаружен, но PulseTelemetry не зарегистрирован в нативном мосте. Обновите APK или проверьте регистрацию плагина.';",
    "    if ($('astraAutomationStatus')) $('astraAutomationStatus').textContent = message;",
    "    if ($('overlayStatus')) $('overlayStatus').textContent = message;",
    "    console.error('[PULSE HUD] Native bridge unavailable', nativeBridgeStatus);",
    "  }",
    "}"
  ].join("\n")
);
await replaceOnce("www/js/device/telemetry.js",
  "/** Collects only metrics the current platform actually exposes. Missing values stay null. */",
  "import { resolveNativePlugin, getNativeBridgeStatus } from './native-bridge.js';\n\n/** Collects only metrics the current platform actually exposes. Missing values stay null. */"
);
await replaceOnce("www/js/device/telemetry.js", "  #telemetryConsent = false;\n", "  #telemetryConsent = false;\n  #bridgeStatus;\n");
await replaceOnce("www/js/device/telemetry.js",
  "    const capacitor = globalThis.Capacitor;\n    // Capacitor 3+ uses registerPlugin(); the legacy Capacitor.Plugins registry is deprecated.\n    this.#native = typeof capacitor?.registerPlugin === 'function'\n      ? capacitor.registerPlugin('PulseTelemetry')\n      : null;",
  "    const capacitor = globalThis.Capacitor;\n    this.#native = resolveNativePlugin('PulseTelemetry', capacitor);\n    this.#bridgeStatus = getNativeBridgeStatus('PulseTelemetry', capacitor);"
);
await replaceOnce("www/js/device/telemetry.js",
  "      telemetryConsentGranted: consent,\n      native: null,",
  "      telemetryConsentGranted: consent,\n      nativeBridge: { ...this.#bridgeStatus },\n      native: null,"
);
await replaceOnce("www/js/device/telemetry.js",
  "if (!this.#native?.requestOverlayPermission) return { supported: false, granted: false };",
  "if (!this.#native?.requestOverlayPermission) return { supported: false, granted: false, reason: this.#bridgeStatus.reason, platform: this.#bridgeStatus.platform };"
);
await replaceOnce("www/js/device/telemetry.js",
  "if (!this.#native?.startOverlay) return { started: false, supported: false };",
  "if (!this.#native?.startOverlay) return { started: false, supported: false, reason: this.#bridgeStatus.reason, platform: this.#bridgeStatus.platform };"
);
await replaceOnce("www/js/app.js",
  "    if (native?.memoryTotalBytes > 0) {\n      const total = native.memoryTotalBytes; const available = native.memoryAvailableBytes; const used = Math.max(0, total - available);",
  "    if (Number.isFinite(native?.memoryTotalBytes) && Number.isFinite(native?.memoryAvailableBytes) && native.memoryTotalBytes > 0) {\n      const total = native.memoryTotalBytes; const available = native.memoryAvailableBytes; const used = Math.max(0, total - available);"
);
await replaceOnce("www/js/app.js",
  "      const result = await telemetry.requestOverlayPermission();\n      $('overlayStatus').textContent = result.granted",
  [
    "      const result = await telemetry.requestOverlayPermission();",
    "      if (result.supported === false) {",
    "        const reason = result.reason === 'native-plugin-not-registered' ? 'Android найден, но модуль PulseTelemetry не подключён к нативному мосту. Проверьте APK.' : 'Системное разрешение можно запросить только в установленном Android-приложении.';",
    "        $('overlayStatus').textContent = reason; toast(reason, 'error'); return;",
    "      }",
    "      $('overlayStatus').textContent = result.granted"
  ].join("\n")
);
await replaceOnce("www/js/app.js",
  "      else toast('Нативный системный HUD доступен только в Android APK', 'error');",
  [
    "      else {",
    "        const reason = result.reason === 'native-plugin-not-registered' ? 'Android найден, но нативный PulseTelemetry не зарегистрирован. Проверьте APK.' : result.reason === 'web-platform' ? 'Системный HUD доступен только в установленном Android APK.' : 'Нативный системный HUD сейчас недоступен. Проверьте статус Android-моста.';",
    "        $('overlayStatus').textContent = reason; toast(reason, 'error');",
    "      }"
  ].join("\n")
);
await replaceOnce("native/android/PulseTelemetryPlugin.java",
  [
    "        boolean granted = Settings.canDrawOverlays(getContext());",
    "        try {",
    "            Intent intent = new Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse(\"package:\" + getContext().getPackageName()));",
    "            getActivity().startActivity(intent);",
    "        } catch (Exception error) { call.reject(\"Не удалось открыть настройки оверлея: \" + error.getMessage()); return; }",
    "        JSObject result = new JSObject(); result.put(\"supported\", true); result.put(\"granted\", granted); result.put(\"openedSettings\", true); call.resolve(result);"
  ].join("\n"),
  [
    "        boolean granted = Settings.canDrawOverlays(getContext());",
    "        if (granted) {",
    "            JSObject result = new JSObject(); result.put(\"supported\", true); result.put(\"granted\", true);",
    "            result.put(\"openedSettings\", false); call.resolve(result); return;",
    "        }",
    "        try {",
    "            Intent intent = new Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse(\"package:\" + getContext().getPackageName()));",
    "            getActivity().startActivity(intent);",
    "        } catch (Exception error) { call.reject(\"Не удалось открыть настройки оверлея: \" + error.getMessage()); return; }",
    "        JSObject result = new JSObject(); result.put(\"supported\", true); result.put(\"granted\", false); result.put(\"openedSettings\", true); call.resolve(result);"
  ].join("\n")
);
await writeLines("tests/native-bridge.test.mjs", [
  "import test from 'node:test';",
  "import assert from 'node:assert/strict';",
  "import { readFile } from 'node:fs/promises';",
  "import { resolveNativePlugin, getNativeBridgeStatus } from '../www/js/device/native-bridge.js';",
  "const read = path => readFile(new URL(path, import.meta.url), 'utf8');",
  "test('resolves injected Capacitor plugin shim', () => {",
  "  const plugin = {}; const capacitor = { Plugins: { PulseTelemetry: plugin } };",
  "  assert.equal(resolveNativePlugin('PulseTelemetry', capacitor), plugin);",
  "});",
  "test('falls back to Capacitor registerPlugin runtime', () => {",
  "  const plugin = {}; const calls = [];",
  "  const capacitor = { registerPlugin(name) { calls.push(name); return plugin; } };",
  "  assert.equal(resolveNativePlugin('PulseTelemetry', capacitor), plugin); assert.deepEqual(calls, ['PulseTelemetry']);",
  "});",
  "test('reports missing plugin separately from browser platform', () => {",
  "  const status = getNativeBridgeStatus('PulseTelemetry', { getPlatform: () => 'android', isNativePlatform: () => true, Plugins: {} });",
  "  assert.equal(status.isNative, true); assert.equal(status.pluginAvailable, false); assert.equal(status.reason, 'native-plugin-not-registered');",
  "});",
  "test('both consumers use the shared bridge resolver', async () => {",
  "  const [controls, telemetry] = await Promise.all([read('../www/js/native-controls.js'), read('../www/js/device/telemetry.js')]);",
  "  assert.match(controls, /resolveNativePlugin\\('PulseTelemetry'/); assert.match(telemetry, /resolveNativePlugin\\('PulseTelemetry'/);",
  "});",
  "test('MainActivity registers PulseTelemetry before Capacitor bridge startup', async () => {",
  "  const activity = await read('../native/android/MainActivity.java'); const plugin = await read('../native/android/PulseTelemetryPlugin.java');",
  "  assert.match(activity, /registerPlugin\\(PulseTelemetryPlugin\\.class\\);\\s*super\\.onCreate/);",
  "  assert.match(plugin, /@CapacitorPlugin\\(name\\s*=\\s*\"PulseTelemetry\"\\)/);",
  "});",
  "test('overlay permission request does not reopen Settings when already granted', async () => {",
  "  const plugin = await read('../native/android/PulseTelemetryPlugin.java');",
  "  const start = plugin.indexOf('@PluginMethod public void requestOverlayPermission'); const end = plugin.indexOf('@PluginMethod public void openUsageSettings', start);",
  "  const method = plugin.slice(start, end); assert.match(method, /if \\(granted\\)\\s*\\{/);",
  "  assert.match(method, /result\\.put\\(\"openedSettings\", false\\)/); assert.ok(method.indexOf('if (granted)') < method.indexOf('startActivity(intent)'));",
  "});",
  "test('permission state refreshes on focus and pageshow after Android Settings', async () => {",
  "  const controls = await read('../www/js/native-controls.js');",
  "  assert.match(controls, /window\\.addEventListener\\('focus', refreshAfterResume\\)/);",
  "  assert.match(controls, /window\\.addEventListener\\('pageshow', refreshAfterResume\\)/);",
  "});"
]);
console.log("Applied Astra 3.2 native bridge repair.");
