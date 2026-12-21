import { readFile, writeFile, mkdir } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(process.argv[2] || '.');
const sourceRoot = path.dirname(fileURLToPath(import.meta.url));
const read = async relative => readFile(path.join(root, relative), 'utf8');
const write = async (relative, content) => {
  const target = path.join(root, relative);
  await mkdir(path.dirname(target), { recursive: true });
  await writeFile(target, content, 'utf8');
};
const replaceOnce = (content, search, replacement, label) => {
  const first = content.indexOf(search);
  if (first < 0) throw new Error(`Part 3 patch anchor missing: ${label}`);
  if (content.indexOf(search, first + search.length) >= 0) throw new Error(`Part 3 patch anchor is ambiguous: ${label}`);
  return content.slice(0, first) + replacement + content.slice(first + search.length);
};
const replaceBetween = (content, startMarker, endMarker, replacement, label) => {
  const start = content.indexOf(startMarker);
  if (start < 0) throw new Error(`Part 3 start anchor missing: ${label}`);
  const end = content.indexOf(endMarker, start + startMarker.length);
  if (end < 0) throw new Error(`Part 3 end anchor missing: ${label}`);
  return content.slice(0, start) + replacement + content.slice(end);
};

await write('native/android/PulseGamingEngine.java', await readFile(path.join(sourceRoot, 'PulseGamingEngine.java'), 'utf8'));
await write('native/android/PulseUsageEventState.java', await readFile(path.join(sourceRoot, 'PulseUsageEventState.java'), 'utf8'));
await write('native/android/PulseMetricEnvelope.java', await readFile(path.join(sourceRoot, 'PulseMetricEnvelope.java'), 'utf8'));
await write('native/android/PulseTelemetryCoordinator.java', await readFile(path.join(sourceRoot, 'PulseTelemetryCoordinator.java'), 'utf8'));
await write('native/android/PulseAndroidTelemetryRuntime.java', await readFile(path.join(sourceRoot, 'PulseAndroidTelemetryRuntime.java'), 'utf8'));

let profile = await read('native/android/PulseProfileEngine.java');
profile = replaceOnce(profile,
  '    public static final String KEY_OVERLAY_STOP_REASON = "overlay_stop_reason";',
  `    public static final String KEY_OVERLAY_STOP_REASON = "overlay_stop_reason";
    public static final String KEY_USAGE_QUERY_AT = "usage_query_at";
    public static final String KEY_USAGE_FOREGROUND_PACKAGE = "usage_foreground_package";
    public static final String KEY_USAGE_TRACKER_INITIALIZED = "usage_tracker_initialized";
    public static final String KEY_SESSION_STARTED_AT = "foreground_session_started_at";
    public static final String KEY_GAMING_SESSION_ACTIVE = "gaming_session_active";

    private static final long USAGE_INITIAL_LOOKBACK_MS = 24L * 60L * 60L * 1000L;
    private static final long USAGE_QUERY_OVERLAP_MS = 5_000L;
    private static final long USAGE_TRACKER_FRESH_MS = 45_000L;`,
  'profile tracker constants');
profile = replaceBetween(profile,
  '    public static ForegroundApp findForegroundApp(Context context) {',
  '    public static String resolveProfile(Context context, String packageName, String label) {',  `    public static ForegroundApp findForegroundApp(Context context) {
        android.content.SharedPreferences prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        boolean allowed = hasConsent(context, KEY_CONSENT_USAGE)
            && hasUsageAccess(context) && isAutomationEnabled(context);
        if (!allowed) {
            resetUsageTracker(context);
            return null;
        }
        UsageStatsManager manager = (UsageStatsManager) context.getSystemService(Context.USAGE_STATS_SERVICE);
        if (manager == null) return null;

        long now = System.currentTimeMillis();
        long lastQueryAt = prefs.getLong(KEY_USAGE_QUERY_AT, 0L);
        boolean initialized = prefs.getBoolean(KEY_USAGE_TRACKER_INITIALIZED, false);
        boolean cacheFresh = initialized && now >= lastQueryAt && now - lastQueryAt <= USAGE_TRACKER_FRESH_MS;
        long queryStart = cacheFresh
            ? Math.max(0L, lastQueryAt - USAGE_QUERY_OVERLAP_MS)
            : Math.max(0L, now - USAGE_INITIAL_LOOKBACK_MS);
        String foregroundPackage = cacheFresh
            ? prefs.getString(KEY_USAGE_FOREGROUND_PACKAGE, "") : "";

        UsageEvents events;
        try {
            events = manager.queryEvents(queryStart, now);
            if (events == null) return cachedForegroundApp(context, foregroundPackage, cacheFresh);
            UsageEvents.Event event = new UsageEvents.Event();
            while (events.hasNextEvent()) {
                events.getNextEvent(event);
                String packageName = event.getPackageName();
                if (packageName == null || packageName.length() == 0) continue;
                int type = event.getEventType();
                boolean resumed = type == UsageEvents.Event.MOVE_TO_FOREGROUND;
                boolean paused = type == UsageEvents.Event.MOVE_TO_BACKGROUND;
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    resumed = resumed || type == UsageEvents.Event.ACTIVITY_RESUMED;
                    paused = paused || type == UsageEvents.Event.ACTIVITY_PAUSED
                        || type == UsageEvents.Event.ACTIVITY_STOPPED;
                }
                foregroundPackage = PulseUsageEventState.apply(foregroundPackage, packageName, resumed, paused);
            }
        } catch (Exception ignored) {
            return cachedForegroundApp(context, foregroundPackage, cacheFresh);
        }

        prefs.edit().putLong(KEY_USAGE_QUERY_AT, now)
            .putBoolean(KEY_USAGE_TRACKER_INITIALIZED, true)
            .putString(KEY_USAGE_FOREGROUND_PACKAGE, foregroundPackage).apply();
        if (foregroundPackage == null || foregroundPackage.length() == 0) return null;
        return new ForegroundApp(foregroundPackage, getApplicationLabel(context, foregroundPackage));
    }

    private static ForegroundApp cachedForegroundApp(Context context, String packageName, boolean cacheFresh) {
        if (!cacheFresh || packageName == null || packageName.length() == 0) return null;
        return new ForegroundApp(packageName, getApplicationLabel(context, packageName));
    }

    public static void resetUsageTracker(Context context) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .remove(KEY_USAGE_QUERY_AT).remove(KEY_USAGE_FOREGROUND_PACKAGE)
            .putBoolean(KEY_USAGE_TRACKER_INITIALIZED, false).apply();
    }

`,
  'incremental foreground app tracker');
profile = replaceOnce(profile,
  '    public static String resolveProfile(Context context, String packageName, String label) {',
  `    public static boolean isGameApplication(Context context, String packageName, String label) {
        if (packageName == null || packageName.length() == 0 || packageName.equals(context.getPackageName())) return false;
        try {
            JSONObject rules = new JSONObject(context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY_RULES, "{}"));
            String assigned = rules.optString(packageName, "");
            if (isValidProfile(assigned)) return "game".equals(assigned);
        } catch (JSONException ignored) { }
        try {
            ApplicationInfo info = context.getPackageManager().getApplicationInfo(packageName, 0);
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && info.category == ApplicationInfo.CATEGORY_GAME) return true;
        } catch (PackageManager.NameNotFoundException ignored) { }
        String value = (packageName + " " + (label == null ? "" : label)).toLowerCase(java.util.Locale.ROOT);
        return contains(value, ".game", "games", "minecraft", "mojang", "roblox", "pubg", "battleground",
            "imobile", "tencent.ig", "freefire", "dts.freefire", "genshin", "mihoyo", "hoyoverse",
            "hkrpgoversea", "clash", "wildrift", "mobilelegends", "mobile.legends", "activision",
            "callofduty", "codm", "ea.games", "supercell");
    }

    public static String resolveProfile(Context context, String packageName, String label) {`,
  'independent game classifier');

profile = replaceBetween(profile,
  '    public static void saveActiveState(Context context, String profile, String packageName, String label) {',
  '    public static int saveRule(Context context, String packageName, String profile) throws JSONException {',
  `    public static void saveActiveState(Context context, String profile, String packageName, String label) {
        android.content.SharedPreferences prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        prefs.edit().putString(KEY_ACTIVE, isValidProfile(profile) ? profile : "balanced")
            .putString(KEY_PACKAGE, packageName == null ? "" : packageName)
            .putString(KEY_LABEL, label == null ? "" : label).apply();
    }

    public static void updateGamingSessionState(Context context, boolean active) {
        android.content.SharedPreferences prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        boolean previous = prefs.getBoolean(KEY_GAMING_SESSION_ACTIVE, false);
        android.content.SharedPreferences.Editor editor = prefs.edit().putBoolean(KEY_GAMING_SESSION_ACTIVE, active);
        if (active && !previous) editor.putLong(KEY_SESSION_STARTED_AT, System.currentTimeMillis());
        if (!active) editor.putLong(KEY_SESSION_STARTED_AT, 0L);
        editor.apply();
    }

`,
  'foreground session timestamp');
await write('native/android/PulseProfileEngine.java', profile);

let overlay = await read('native/android/PulseOverlayService.java');
overlay = replaceOnce(overlay,
  '            boolean thermalGuard = telemetryEnabled && (thermalStatus >= 2\n                || (!Float.isNaN(batteryTempC) && batteryTempC >= 41.5f)\n                || (!Float.isNaN(thermalHeadroom) && thermalHeadroom >= 0.80f));',
  `            if (!telemetryEnabled) {
                thermalStatus = -1;
                batteryTempC = Float.NaN;
                thermalHeadroom = Float.NaN;
            }
            String gamingMode = currentGamingMode();
            boolean powerSave = telemetryEnabled && isPowerSaveMode();
            boolean thermalGuard = PulseGamingEngine.isThermalGuard(
                gamingMode, thermalStatus, batteryTempC, thermalHeadroom, powerSave
            );`,
  'thermal guard mode policy');
overlay = replaceOnce(overlay,
  '            int interval = PulseProfileEngine.overlayIntervalMs(activeProfile);',
  `            int interval = PulseProfileEngine.overlayIntervalMs(activeProfile);
            if ("game".equals(activeProfile) && "competitive".equals(gamingMode)) interval = Math.min(interval, 1500);`,
  'competitive HUD cadence');
overlay = replaceOnce(overlay,
  '    private long appDetectionIntervalMs() {',
  `    private String currentGamingMode() {
        return PulseGamingEngine.normalizeMode(getSharedPreferences(PulseProfileEngine.PREFS, MODE_PRIVATE)
            .getString(PulseGamingEngine.KEY_MODE, PulseGamingEngine.DEFAULT_MODE));
    }

    private boolean isPowerSaveMode() {
        try {
            PowerManager power = (PowerManager) getSystemService(POWER_SERVICE);
            return power != null && power.isPowerSaveMode();
        } catch (Exception ignored) { return false; }
    }

    private long appDetectionIntervalMs() {
        if ("game".equals(activeProfile)) return PulseGamingEngine.detectionIntervalMs(currentGamingMode(), activeProfile);`,
  'mode-aware app detection cadence');
overlay = replaceOnce(overlay,
  '        String next = PulseProfileEngine.manualProfile(this);',
  `        PulseProfileEngine.resetUsageTracker(this);
        PulseProfileEngine.updateGamingSessionState(this, false);
        String next = PulseProfileEngine.manualProfile(this);
        next = PulseGamingEngine.resolveProfile(currentGamingMode(), next, thermalStatus,
            batteryTempC, thermalHeadroom, isPowerSaveMode());`,
  'manual profile gaming policy');
overlay = replaceOnce(overlay,
  '        String nextProfile = app == null ? PulseProfileEngine.manualProfile(this)\n            : PulseProfileEngine.resolveProfile(this, app.packageName, app.label);',
  `        String detectedProfile = app == null ? PulseProfileEngine.manualProfile(this)
            : PulseProfileEngine.resolveProfile(this, app.packageName, app.label);
        boolean gamingSessionActive = app != null
            && PulseProfileEngine.isGameApplication(this, app.packageName, app.label);
        PulseProfileEngine.updateGamingSessionState(this, gamingSessionActive);
        String nextProfile = PulseGamingEngine.resolveProfile(currentGamingMode(), detectedProfile, thermalStatus,
            batteryTempC, thermalHeadroom, isPowerSaveMode());`,
  'detected app gaming policy');
await write('native/android/PulseOverlayService.java', overlay);

let plugin = await read('native/android/PulseTelemetryPlugin.java');
plugin = replaceOnce(plugin, '        result.put("activeProfile", active);',
  `        result.put("activeProfile", active);
        result.put("gamingMode", PulseGamingEngine.normalizeMode(
            prefs.getString(PulseGamingEngine.KEY_MODE, PulseGamingEngine.DEFAULT_MODE)));
        boolean gamingSessionActive = auto && serviceRunning
            && prefs.getBoolean(PulseProfileEngine.KEY_GAMING_SESSION_ACTIVE, false);
        long sessionStartedAt = gamingSessionActive ? prefs.getLong(PulseProfileEngine.KEY_SESSION_STARTED_AT, 0L) : 0L;
        result.put("gamingSessionActive", gamingSessionActive);
        result.put("foregroundSessionStartedAt", sessionStartedAt);
        result.put("foregroundSessionDurationMs", sessionStartedAt > 0L
            ? Math.max(0L, System.currentTimeMillis() - sessionStartedAt) : 0L);`,
  'profile state gaming mode fields');
plugin = replaceOnce(plugin, '    @PluginMethod public void requestUsageAccess(PluginCall call) {',
  `    @PluginMethod public void getHephaestusSnapshot(PluginCall call) {
        try {
            if (!PulseProfileEngine.hasConsent(getContext(), PulseProfileEngine.KEY_CONSENT_TELEMETRY)) {
                call.reject("Включите системную телеметрию в разделе Доступы", "CONSENT_REQUIRED");
                return;
            }
            call.resolve(PulseAndroidTelemetryRuntime.readSnapshot(getContext()));
        } catch (RuntimeException error) {
            call.reject("Не удалось прочитать телеметрию Hephaestus", "HEPHAESTUS_TELEMETRY_ERROR");
        }
    }

    @PluginMethod public void setGamingMode(PluginCall call) {
        String mode = call.getString("mode", "");
        if (!PulseGamingEngine.isValidMode(mode)) {
            call.reject("Неизвестный режим PULSE Gaming Engine", "INVALID_GAMING_MODE");
            return;
        }
        getContext().getSharedPreferences(PulseProfileEngine.PREFS, Context.MODE_PRIVATE).edit()
            .putString(PulseGamingEngine.KEY_MODE, mode).apply();
        JSObject result = new JSObject();
        result.put("mode", mode);
        result.put("saved", true);
        result.put("appliesOnNextHudTick", PulseOverlayService.isInstanceActive());
        call.resolve(result);
    }

    @PluginMethod public void requestUsageAccess(PluginCall call) {`,
  'validated gaming mode native API');
await write('native/android/PulseTelemetryPlugin.java', plugin);

let installer = await read('scripts/install-native.mjs');
installer = replaceOnce(installer,
  "'PulseProfileEngine.java', 'PulseAdpfController.java'",
  "'PulseProfileEngine.java', 'PulseAdpfController.java', 'PulseGamingEngine.java', 'PulseUsageEventState.java', 'PulseMetricEnvelope.java', 'PulseTelemetryCoordinator.java', 'PulseAndroidTelemetryRuntime.java'",
  'native installer copies Part 3 and Hephaestus engines');
await write('scripts/install-native.mjs', installer);

let controls = await read('www/js/native-controls.js');
controls = replaceOnce(controls, 'let profileUiBound = false;',
  'let profileUiBound = false;\nlet gamingModeDirty = false;', 'gaming mode dirty-state guard');
controls = replaceOnce(controls,
  "  if ($('astraAutoEnabled')) $('astraAutoEnabled').checked = Boolean(state.autoEnabled);",
  `  if ($('astraAutoEnabled')) $('astraAutoEnabled').checked = Boolean(state.autoEnabled);
  if (!gamingModeDirty && $('pulseGamingMode')) $('pulseGamingMode').value = state.gamingMode || 'ai_adaptive';
  if ($('pulseGamingSession')) {
    const durationMs = Number(state.foregroundSessionDurationMs || 0);
    const minutes = Math.floor(Math.max(0, durationMs) / 60000);
    $('pulseGamingSession').textContent = state.gamingSessionActive && state.foregroundPackage
      ? (minutes > 0 ? ('Игровой сеанс: ' + minutes + ' мин') : 'Игровой сеанс распознан')
      : 'Активный игровой сеанс не определён';
  }
  if ($('pulseGamingModeStatus')) {
    const names = { black_hole_max: 'BLACK HOLE MAX', competitive: 'COMPETITIVE', balanced: 'BALANCED', battery_saver: 'BATTERY SAVER', thermal_shield: 'THERMAL SHIELD', ai_adaptive: 'AI ADAPTIVE' };
    $('pulseGamingModeStatus').textContent = 'Режим: ' + (names[state.gamingMode || 'ai_adaptive'] || 'AI ADAPTIVE') + ' · влияет на профиль и частоту HUD. Частоты и потоки игры остаются под управлением Android и Samsung.';
  }`,
  'render gaming mode and session');
controls = replaceOnce(controls,
  "  $('astraManualProfile')?.addEventListener('change', event => applyProfile(event.target.value));",
  `  $('astraManualProfile')?.addEventListener('change', event => applyProfile(event.target.value));
  $('pulseGamingMode')?.addEventListener('change', async event => {
    const mode = event.target.value;
    gamingModeDirty = true;
    try {
      const result = await native.setGamingMode({ mode });
      if (!result?.saved || result.mode !== mode) throw new Error('Режим не был сохранён.');
      gamingModeDirty = false;
      await refreshProfileState();
      if ($('pulseGamingModeStatus')) $('pulseGamingModeStatus').textContent = 'Режим сохранён. Существующий HUD применит его на следующем цикле.';
    } catch (error) {
      gamingModeDirty = false;
      event.target.value = latestProfileState?.gamingMode || 'ai_adaptive';
      if ($('pulseGamingModeStatus')) $('pulseGamingModeStatus').textContent = error.message || 'Не удалось сохранить игровой режим.';
    }
  });
  function installPulseHephaestusPanel() {
    if (window.__pulseHephaestusBound) return;
    const panel = document.getElementById('pulseHephaestusPanel');
    const metricsRoot = document.getElementById('pulseHephaestusMetrics');
    const statusRoot = document.getElementById('pulseHephaestusStatus');
    if (!panel || !metricsRoot || !statusRoot) {
      document.addEventListener('DOMContentLoaded', installPulseHephaestusPanel, { once: true });
      return;
    }
    window.__pulseHephaestusBound = true;
    const plugin = native;
    if (!plugin || typeof plugin.getHephaestusSnapshot !== 'function') {
      statusRoot.textContent = 'Нативный модуль Hephaestus пока недоступен в этом окружении.';
      return;
    }
    const labels = {
      'battery.level_pct': 'Заряд батареи',
      'battery.temperature_c': 'Температура батареи',
      'thermal.status': 'Термостатус Android',
      'thermal.headroom_10s': 'Тепловой бюджет (прогноз)',
      'memory.available_mb': 'Свободная системная RAM',
      'memory.low_state': 'Состояние памяти',
      'display.refresh_rate_hz': 'Частота дисплея',
      'runtime.available_processors': 'Процессоры доступны runtime'
    };
    const thermalNames = ['Норма', 'Низкая нагрузка', 'Умеренная нагрузка', 'Высокая нагрузка', 'Критическая', 'Аварийная', 'Отключение'];
    let timer = null;
    let busy = false;
    function formatMetric(metric) {
      if (!metric || metric.status === 'UNAVAILABLE' || metric.value == null) return 'Нет данных';
      const value = Number(metric.value);
      if (!Number.isFinite(value)) return 'Некорректное значение';
      switch (metric.id) {
        case 'battery.level_pct': return Math.round(value) + '%';
        case 'battery.temperature_c': return value.toFixed(1) + ' °C';
        case 'thermal.status': return thermalNames[Math.max(0, Math.min(6, Math.round(value)))] || 'Неизвестно';
        case 'thermal.headroom_10s': return (value * 100).toFixed(0) + '% термобюджета';
        case 'memory.available_mb': return value.toFixed(0) + ' MiB';
        case 'memory.low_state': return value >= 0.5 ? 'Низкая память' : 'Норма';
        case 'display.refresh_rate_hz': return value.toFixed(0) + ' Hz';
        case 'runtime.available_processors': return Math.round(value) + ' доступных процессоров';
        default: return value + (metric.unit ? ' ' + metric.unit : '');
      }
    }
    async function refreshHephaestus() {
      if (busy || document.hidden) return;
      busy = true;
      try {
        const snapshot = await plugin.getHephaestusSnapshot();
        const items = Array.isArray(snapshot && snapshot.metrics) ? snapshot.metrics : [];
        const byId = new Map(items.map(item => [item.id, item]));
        metricsRoot.replaceChildren();
        Object.keys(labels).forEach(id => {
          const metric = byId.get(id);
          const row = document.createElement('div');
          row.style.cssText = 'padding:9px;border-radius:10px;background:rgba(255,255,255,.045);min-width:0';
          const label = document.createElement('div');
          label.style.cssText = 'font-size:11px;opacity:.72;margin-bottom:4px';
          label.textContent = labels[id];
          const value = document.createElement('div');
          value.style.cssText = 'font-size:14px;font-weight:600;overflow-wrap:anywhere';
          value.textContent = formatMetric(metric);
          row.append(label, value);
          metricsRoot.appendChild(row);
        });
        statusRoot.textContent = 'Реальные: ' + Number(snapshot.realCount || 0)
          + ' · Оценочные: ' + Number(snapshot.estimatedCount || 0)
          + ' · Недоступные: ' + Number(snapshot.unavailableCount || 0)
          + '. GPU/CPU-загрузка и FPS сторонней игры не измеряются без поддерживаемой интеграции.';
      } catch (error) {
        metricsRoot.replaceChildren();
        statusRoot.textContent = 'Ошибка получения телеметрии: ' + (error && error.message ? error.message : 'неизвестная ошибка');
      } finally {
        busy = false;
      }
    }
    function startHephaestus() {
      if (timer !== null) return;
      refreshHephaestus();
      timer = setInterval(refreshHephaestus, 5000);
    }
    function stopHephaestus() {
      if (timer === null) return;
      clearInterval(timer);
      timer = null;
    }
    document.addEventListener('visibilitychange', function () {
      if (document.hidden) stopHephaestus();
      else startHephaestus();
    });
    if (!document.hidden) startHephaestus();
  }
  installPulseHephaestusPanel();`,
  'gaming mode selector handler and Hephaestus');
controls = replaceOnce(controls,
  "  ['astraAutoEnabled', 'astraUsageAccess', 'astraManualProfile', 'astraRememberApp', 'astraOpenGamingHub'].forEach(id => { if ($(id)) $(id).disabled = true; });",
  "  ['astraAutoEnabled', 'astraUsageAccess', 'astraManualProfile', 'astraRememberApp', 'astraOpenGamingHub', 'pulseGamingMode'].forEach(id => { if ($(id)) $(id).disabled = true; });",
  'disable gaming mode outside native android');
await write('www/js/native-controls.js', controls);

let html = await read('www/index.html');
html = replaceOnce(html,
  '            <p class="fine-print" id="astraAutomationStatus">Для определения активного приложения Android запрашивает отдельное разрешение «Доступ к статистике использования».</p>',
  `            <p class="fine-print" id="astraAutomationStatus">Для определения активного приложения Android запрашивает отдельное разрешение «Доступ к статистике использования».</p>
            <label class="astra-select-label" for="pulseGamingMode">Режим PULSE Gaming Engine</label>
            <select id="pulseGamingMode" class="astra-profile-select">
              <option value="black_hole_max">BLACK HOLE MAX — максимум отзывчивости HUD</option>
              <option value="competitive">COMPETITIVE — частый опрос и короткий цикл HUD</option>
              <option value="balanced">BALANCED — умеренная нагрузка</option>
              <option value="battery_saver">BATTERY SAVER — экономия энергии</option>
              <option value="thermal_shield">THERMAL SHIELD — защитный режим</option>
              <option value="ai_adaptive" selected>AI ADAPTIVE — автоматический тепловой баланс</option>
            </select>
            <p class="fine-print" id="pulseGamingModeStatus">Игровой режим будет применяться к профилю и частоте работы PULSE HUD.</p>
            <p class="fine-print" id="pulseGamingSession">Активный игровой сеанс не определён.</p>
            <section id="pulseHephaestusPanel" aria-labelledby="pulseHephaestusTitle" style="margin-top:14px;padding:12px;border:1px solid rgba(255,255,255,.14);border-radius:14px;background:rgba(0,0,0,.16)">
              <div id="pulseHephaestusTitle" class="astra-select-label">PULSE: HEPHAESTUS · ТЕЛЕМЕТРИЯ УСТРОЙСТВА</div>
              <div id="pulseHephaestusMetrics" aria-live="polite" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(132px,1fr));gap:8px;margin-top:8px">
                <div>Получение данных Android…</div>
              </div>
              <p class="fine-print" id="pulseHephaestusStatus">Показания берутся из системных API. Недоступные датчики не заменяются симуляцией.</p>
            </section>`,
  'gaming engine selector markup');
await write('www/index.html', html);

await write('tests/gaming-engine.test.mjs', `import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const html = await readFile(new URL('../www/index.html', import.meta.url), 'utf8');
const controls = await readFile(new URL('../www/js/native-controls.js', import.meta.url), 'utf8');
const engine = await readFile(new URL('../native/android/PulseGamingEngine.java', import.meta.url), 'utf8');
const profiles = await readFile(new URL('../native/android/PulseProfileEngine.java', import.meta.url), 'utf8');
const overlay = await readFile(new URL('../native/android/PulseOverlayService.java', import.meta.url), 'utf8');
const plugin = await readFile(new URL('../native/android/PulseTelemetryPlugin.java', import.meta.url), 'utf8');

test('Gaming Engine exposes the six allow-listed user modes', () => {
  for (const mode of ['black_hole_max', 'competitive', 'balanced', 'battery_saver', 'thermal_shield', 'ai_adaptive']) {
    assert.ok(html.includes('value="' + mode + '"'), 'missing UI mode ' + mode);
    assert.ok(engine.includes('"' + mode + '"'), 'missing native mode ' + mode);
  }
  assert.ok(html.includes('id="pulseGamingMode"'));
  assert.ok(controls.includes('native.setGamingMode({ mode })'));
});

test('Usage Access tracker retains foreground state between incremental polls', () => {
  assert.ok(profiles.includes('KEY_USAGE_QUERY_AT'));
  assert.ok(profiles.includes('KEY_USAGE_FOREGROUND_PACKAGE'));
  assert.ok(profiles.includes('USAGE_QUERY_OVERLAP_MS'));
  assert.ok(profiles.includes('PulseUsageEventState.apply'));
  assert.ok(!profiles.includes('now - 60_000L'), 'old rolling 60-second-only scan must not return');
  assert.ok(overlay.includes('PulseGamingEngine.resolveProfile'));
  assert.ok(profiles.includes('KEY_GAMING_SESSION_ACTIVE'));
  assert.ok(profiles.includes('updateGamingSessionState'));
  assert.ok(profiles.includes('isGameApplication'));
  assert.ok(plugin.includes('result.put("gamingSessionActive", gamingSessionActive)'));
  assert.ok(controls.includes('state.gamingSessionActive && state.foregroundPackage'));
});

test('Gaming policy preserves non-game classifications and does not promise game clock control', () => {
  assert.ok(engine.includes('never writes device clocks or controls'));
  assert.ok(controls.includes('Частоты и потоки игры остаются под управлением Android и Samsung'));
});
`);

await write('tests/hephaestus-telemetry.test.mjs', "import test from 'node:test';\nimport assert from 'node:assert/strict';\nimport { readFile } from 'node:fs/promises';\n\nconst runtime = await readFile(new URL('../native/android/PulseAndroidTelemetryRuntime.java', import.meta.url), 'utf8');\nconst plugin = await readFile(new URL('../native/android/PulseTelemetryPlugin.java', import.meta.url), 'utf8');\n\ntest('Hephaestus snapshot is exposed through the existing native telemetry plugin', () => {\n  assert.ok(plugin.includes('getHephaestusSnapshot'));\n  assert.ok(plugin.includes('PulseAndroidTelemetryRuntime.readSnapshot(getContext())'));\n});\n\ntest('Hephaestus uses supported public Android metric sources', () => {\n  for (const token of [\n    'Intent.ACTION_BATTERY_CHANGED',\n    'BatteryManager.EXTRA_LEVEL',\n    'BatteryManager.EXTRA_TEMPERATURE',\n    'PowerManager.getCurrentThermalStatus',\n    'PowerManager.getThermalHeadroom',\n    'ActivityManager.getMemoryInfo',\n    'Display.getRefreshRate',\n    'Runtime.availableProcessors'\n  ]) assert.ok(runtime.includes(token), 'missing Android source: ' + token);\n});\n\ntest('unsupported CPU/GPU utilization, GPU temperature and external-game FPS are unavailable', () => {\n  for (const id of ['cpu.utilization_pct', 'gpu.utilization_pct', 'gpu.temperature_c', 'game.fps']) {\n    assert.ok(runtime.includes('\"' + id + '\"'), 'missing unavailable metric: ' + id);\n  }\n  assert.ok(runtime.includes('PulseMetricEnvelope.unavailable'));\n});\n\ntest('the adapter does not create background polling or request additional permissions', () => {\n  assert.ok(runtime.includes('coordinator.setForegroundActive(false)'));\n  assert.ok(runtime.includes('backgroundPolling\", false'));\n  assert.ok(!runtime.includes('new Thread('));\n  assert.ok(!runtime.includes('WakeLock'));\n  assert.ok(!runtime.includes('requestPermissions'));\n  assert.ok(!runtime.includes('Settings.ACTION_USAGE_ACCESS_SETTINGS'));\n});\n");

await write('tests/hephaestus-ui.test.mjs', "import test from 'node:test';\nimport assert from 'node:assert/strict';\nimport { readFile } from 'node:fs/promises';\n\nconst html = await readFile(new URL('../www/index.html', import.meta.url), 'utf8');\nconst controls = await readFile(new URL('../www/js/native-controls.js', import.meta.url), 'utf8');\n\ntest('Hephaestus live metrics panel is present in the existing application UI', () => {\n  assert.ok(html.includes('id=\"pulseHephaestusPanel\"'));\n  assert.ok(html.includes('id=\"pulseHephaestusMetrics\"'));\n  assert.ok(html.includes('id=\"pulseHephaestusStatus\"'));\n});\n\ntest('Hephaestus UI polls only while visible and renders the native snapshot', () => {\n  assert.ok(controls.includes('installPulseHephaestusPanel'));\n  assert.ok(controls.includes('getHephaestusSnapshot'));\n  assert.ok(controls.includes('document.addEventListener(\\'visibilitychange\\''));\n  assert.ok(controls.includes('clearInterval(timer)'));\n  assert.ok(controls.includes('GPU/CPU-загрузка и FPS сторонней игры не измеряются'));\n});\n");

console.log('PULSE Gaming Engine + Hephaestus telemetry patch applied.');
