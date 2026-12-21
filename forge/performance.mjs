import fs from 'node:fs';
const base='pulsehud_work/';
function change(path,...pairs){
 let code=fs.readFileSync(base+path,'utf8');
 for(const [a,b] of pairs){const next=code.replace(a,b);if(code===next)throw Error(path+' '+a);code=next}
 fs.writeFileSync(base+path,code);
}
change('native/android/PulseTelemetryPlugin.java',
 ['@PluginMethod public void openOverlaySettings',`@PluginMethod public void openPulseSettings(PluginCall call) {
        try {
            Intent intent = new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                Uri.parse("package:" + getContext().getPackageName()));
            getActivity().startActivity(intent);
            JSObject result = new JSObject(); result.put("opened", true); call.resolve(result);
        } catch (Exception e) { call.reject("Откройте настройки Android → Приложения → Pulse"); }
    }

    @PluginMethod public void openOverlaySettings`]);
change('native/android/PulseOverlayService.java',
 ['if ("game".equals(activeProfile) && "competitive".equals(gamingMode)) interval = Math.min(interval, 1500);',`boolean lean = "game".equals(activeProfile) &&
                ("competitive".equals(gamingMode) || "black_hole_max".equals(gamingMode));
            if (lean) interval = Math.max(interval, "competitive".equals(gamingMode) ? 4000 : 6000);
            if (!expanded) interval = Math.max(interval, 6000);`],
 ['if (telemetryEnabled) updateCpu(); else cpuLoad = Float.NaN;',`if (!expanded) {
                handler.postDelayed(this, interval);
                return;
            }
            if (telemetryEnabled && !lean) updateCpu(); else cpuLoad = Float.NaN;`],
 ['params.width = dp(expanded ? 272 : 184);',`params.width = dp(expanded ? 272 : 184);
            if (expanded) { handler.removeCallbacks(ticker); handler.post(ticker); }`]);
change('www/index.html',
 ['HEPHAESTUS MAX — максимум отзывчивости HUD','Максимум FPS · облегчённый HUD'],
 ['COMPETITIVE — частый опрос и короткий цикл HUD','Соревнование · приоритет FPS'],
 ['<p class="fine-print" id="pulseGamingSession">','<button class="secondary-btn full-width" type="button" id="testMode">Испытать режим в Студии</button><p class="fine-print" id="pulseGamingSession">']);
change('www/js/native-controls.js',
 ["if (!gamingModeDirty && $('pulseGamingMode')) $('pulseGamingMode').value = state.gamingMode || 'ai_adaptive';",`if (!gamingModeDirty && $('pulseGamingMode')) {
      $('pulseGamingMode').value = state.gamingMode || 'ai_adaptive';
      window.dispatchEvent(new CustomEvent('pulse-policy',{detail:$('pulseGamingMode').value}));
    }
    if ($('astraActiveInterval') && active.id==='game' && ['competitive','black_hole_max'].includes(state.gamingMode)) {
      $('astraActiveInterval').textContent='Интервал HUD от '+(state.gamingMode==='competitive'?4:6)+' с';
    }`],
 [/ · влияет на профиль и частоту HUD[^']*/, ' · управляет нагрузкой HUD. Для графики Pulse нажмите «Испытать режим в Студии».'],
 ['<button class="primary-btn" id="managePermissions">Управление доступами</button>',`<div class="accessLinks"><button class="primary-btn" id="managePermissions">Управление доступами</button><button class="secondary-btn" id="appPermissions">Настройки Pulse в Android</button><p role="status" id="appSettingsStatus"></p></div>`],
 ["$('managePermissions')?.addEventListener",`$('appPermissions')?.addEventListener('click',async()=>{
      try{await native.openPulseSettings()}catch{$('appSettingsStatus').textContent='Откройте настройки Android → Приложения → Pulse'}
    });
    $('managePermissions')?.addEventListener`]);

