import { readFile, writeFile, mkdir, cp } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(process.argv[2] || '.');
const sourceRoot = path.dirname(fileURLToPath(import.meta.url));
await cp(path.join(sourceRoot, 'pulse-graphics-sdk'), path.join(root, 'graphics-sdk'), {
  recursive: true,
  force: true
});
const read = async relative => readFile(path.join(root, relative), 'utf8');
const readPayload = async relative => readFile(path.join(sourceRoot, relative), 'utf8');
const write = async (relative, content) => {
  const target = path.join(root, relative);
  await mkdir(path.dirname(target), { recursive: true });
  await writeFile(target, content, 'utf8');
};
const replaceOnce = (content, search, replacement, label) => {
  const first = content.indexOf(search);
  if (first < 0) throw new Error(`Part 4 patch anchor missing: ${label}`);
  if (content.indexOf(search, first + search.length) >= 0)
    throw new Error(`Part 4 patch anchor is ambiguous: ${label}`);
  return content.slice(0, first) + replacement + content.slice(first + search.length);
};

for (const name of ['PulseGraphicsEngine.java', 'PulseGraphicsAndroidCapabilities.java', 'PulseGraphicsInferenceRuntime.java', 'PulseModelManifestContract.java', 'PulseV6TrackContract.java', 'PulseV6MultiTrackInferenceRuntime.java']) {
  await write('native/android/' + name, await readPayload(name));
}

let plugin = await read('native/android/PulseTelemetryPlugin.java');
const graphicsPluginMethods = "    @PluginMethod public void getGraphicsCapabilities(PluginCall call) {\n        call.resolve(PulseGraphicsAndroidCapabilities.read(getContext()));\n    }\n\n    @PluginMethod public void getGraphicsState(PluginCall call) {\n        android.content.SharedPreferences prefs = getContext().getSharedPreferences(\n            PulseProfileEngine.PREFS, android.content.Context.MODE_PRIVATE);\n        JSObject result = new JSObject();\n        result.put(\"apiVersion\", 1);\n        result.put(\"mode\", PulseGraphicsEngine.normalizeMode(\n            prefs.getString(PulseGraphicsEngine.KEY_MODE, PulseGraphicsEngine.DEFAULT_MODE)));\n        result.put(\"spatialReconstruction\", prefs.getBoolean(PulseGraphicsEngine.KEY_SPATIAL, false));\n        result.put(\"temporalReconstruction\", prefs.getBoolean(PulseGraphicsEngine.KEY_TEMPORAL, false));\n        result.put(\"frameGeneration\", prefs.getBoolean(PulseGraphicsEngine.KEY_FRAME_GENERATION, false));\n        result.put(\"denoising\", prefs.getBoolean(PulseGraphicsEngine.KEY_DENOISING, false));\n        result.put(\"screenSpaceEffects\", prefs.getBoolean(PulseGraphicsEngine.KEY_SCREEN_SPACE, false));\n        result.put(\"hardwareRayTracing\", prefs.getBoolean(PulseGraphicsEngine.KEY_HARDWARE_RT, false));\n        result.put(\"rendererIntegrated\", false);\n        result.put(\"renderTargetsConnected\", false);\n        result.put(\"status\", PulseGraphicsEngine.STATUS_REQUIRES_RENDERER);\n        call.resolve(result);\n    }\n\n    @PluginMethod public void setGraphicsMode(PluginCall call) {\n        String mode = call.getString(\"mode\", PulseGraphicsEngine.DEFAULT_MODE);\n        if (!PulseGraphicsEngine.isValidMode(mode)) {\n            call.reject(\"Неизвестный режим PULSE Graphics\", \"INVALID_GRAPHICS_MODE\");\n            return;\n        }\n        android.content.SharedPreferences prefs = getContext().getSharedPreferences(\n            PulseProfileEngine.PREFS, android.content.Context.MODE_PRIVATE);\n        boolean saved = prefs.edit()\n            .putString(PulseGraphicsEngine.KEY_MODE, mode)\n            .putBoolean(PulseGraphicsEngine.KEY_SPATIAL, call.getBoolean(\"spatialReconstruction\", false))\n            .putBoolean(PulseGraphicsEngine.KEY_TEMPORAL, call.getBoolean(\"temporalReconstruction\", false))\n            .putBoolean(PulseGraphicsEngine.KEY_FRAME_GENERATION, call.getBoolean(\"frameGeneration\", false))\n            .putBoolean(PulseGraphicsEngine.KEY_DENOISING, call.getBoolean(\"denoising\", false))\n            .putBoolean(PulseGraphicsEngine.KEY_SCREEN_SPACE, call.getBoolean(\"screenSpaceEffects\", false))\n            .putBoolean(PulseGraphicsEngine.KEY_HARDWARE_RT, call.getBoolean(\"hardwareRayTracing\", false))\n            .commit();\n        JSObject result = new JSObject();\n        result.put(\"saved\", saved);\n        result.put(\"mode\", mode);\n        result.put(\"rendererIntegrated\", false);\n        result.put(\"status\", PulseGraphicsEngine.STATUS_REQUIRES_RENDERER);\n        call.resolve(result);\n    }\n\n    @PluginMethod public void getGraphicsModelState(PluginCall call) {\n        call.resolve(PulseGraphicsInferenceRuntime.getModelState());\n    }\n\n    @PluginMethod public void loadGraphicsModel(PluginCall call) {\n        final android.content.Context appContext = getContext().getApplicationContext();\n        Thread loader = new Thread(() -> {\n            JSObject result = PulseGraphicsInferenceRuntime.loadModel(appContext);\n            call.resolve(result);\n        }, \"PulseGraphicsModelLoad\");\n        loader.start();\n    }\n\n    @PluginMethod public void unloadGraphicsModel(PluginCall call) {\n        call.resolve(PulseGraphicsInferenceRuntime.unloadModel());\n    }\n\n    @PluginMethod public void getV6GraphicsTrackState(PluginCall call) {\n        call.resolve(PulseV6MultiTrackInferenceRuntime.getShared().readState());\n    }\n\n    @PluginMethod public void loadV6GraphicsTracks(PluginCall call) {\n        final android.content.Context appContext = getContext().getApplicationContext();\n        Thread loader = new Thread(() -> {\n            JSObject result = PulseV6MultiTrackInferenceRuntime.getShared().loadSignedTracks(appContext);\n            call.resolve(result);\n        }, \"PulseV6GraphicsTracksLoad\");\n        loader.start();\n    }\n\n    @PluginMethod public void unloadV6GraphicsTracks(PluginCall call) {\n        PulseV6MultiTrackInferenceRuntime.getShared().unloadAll();\n        call.resolve(PulseV6MultiTrackInferenceRuntime.getShared().readState());\n    }\n\n    @PluginMethod public void requestUsageAccess(PluginCall call) {";
plugin = replaceOnce(plugin, '    @PluginMethod public void requestUsageAccess(PluginCall call) {', graphicsPluginMethods, 'graphics native bridge methods');
await write('native/android/PulseTelemetryPlugin.java', plugin);

let installer = await read('scripts/install-native.mjs');
installer = replaceOnce(installer,
  "'PulseProfileEngine.java', 'PulseAdpfController.java', 'PulseGamingEngine.java', 'PulseUsageEventState.java'",
  "'PulseProfileEngine.java', 'PulseAdpfController.java', 'PulseGamingEngine.java', 'PulseUsageEventState.java', 'PulseGraphicsEngine.java', 'PulseGraphicsAndroidCapabilities.java', 'PulseGraphicsInferenceRuntime.java', 'PulseModelManifestContract.java', 'PulseV6TrackContract.java', 'PulseV6MultiTrackInferenceRuntime.java'",
  'native installer copies Graphics Engine classes');
installer += String.raw`
 
// PULSE Graphics: install ONNX Runtime after Capacitor creates the Android project.
const __pulseFs = await import('node:fs/promises');
const __pulseGradleCandidates = ['android/app/build.gradle', 'android/app/build.gradle.kts'];
let __pulseGradlePath = null;
for (const candidate of __pulseGradleCandidates) {
  try { await __pulseFs.access(candidate); __pulseGradlePath = candidate; break; }
  catch (error) { if (!error || error.code !== 'ENOENT') throw error; }
}
if (!__pulseGradlePath) throw new Error('PULSE Graphics: Android Gradle app file is missing after Capacitor sync.');
let __pulseGradle = await __pulseFs.readFile(__pulseGradlePath, 'utf8');
if (!__pulseGradle.includes('com.microsoft.onnxruntime:onnxruntime-android')) {
  const __pulseDependency = __pulseGradlePath.endsWith('.kts')
    ? '    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.18.0")'
    : "    implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.18.0'";
  const __pulseAnchor = __pulseGradle.indexOf('dependencies {');
  if (__pulseAnchor < 0) throw new Error('PULSE Graphics: Gradle dependencies block not found.');
  const __pulseInsertAt = __pulseAnchor + 'dependencies {'.length;
  __pulseGradle = __pulseGradle.slice(0, __pulseInsertAt) + '\n' + __pulseDependency + __pulseGradle.slice(__pulseInsertAt);
  await __pulseFs.writeFile(__pulseGradlePath, __pulseGradle, 'utf8');
}
const __pulseModelSource = 'native/android/assets/pulse-models';
try {
  await __pulseFs.access(__pulseModelSource);
  const __pulseModelTarget = 'android/app/src/main/assets/pulse-models';
  await __pulseFs.mkdir(__pulseModelTarget, { recursive: true });
  await __pulseFs.cp(__pulseModelSource, __pulseModelTarget, { recursive: true, force: true });
} catch (error) { if (!error || error.code !== 'ENOENT') throw error; }
`;
await write('scripts/install-native.mjs', installer);

try {
  await cp(path.join(sourceRoot, 'models'), path.join(root, 'native/android/assets/pulse-models'), {
    recursive: true, force: true
  });
} catch (error) {
  if (!error || error.code !== 'ENOENT') throw error;
}

let controls = await read('www/js/native-controls.js');
controls = replaceOnce(controls, 'let gamingModeDirty = false;',
  `let gamingModeDirty = false;
if (typeof window !== 'undefined') {
  window.PulseGraphicsNative = Object.freeze({
    getCapabilities: () => native.getGraphicsCapabilities(),
    getState: () => native.getGraphicsState(),
    setMode: options => native.setGraphicsMode(options),
    getModelState: () => native.getGraphicsModelState(),
    loadModel: () => native.loadGraphicsModel(),
    unloadModel: () => native.unloadGraphicsModel(),
    getV6TrackState: () => native.getV6GraphicsTrackState(),
    loadV6Tracks: () => native.loadV6GraphicsTracks(),
    unloadV6Tracks: () => native.unloadV6GraphicsTracks()
  });
}`,
  'expose allow-listed graphics bridge');
await write('www/js/native-controls.js', controls);

let html = await read('www/index.html');
if (html.includes('js/graphics/pulse-graphics-lab.js')) {
  throw new Error('Part 4 Graphics Lab script already exists; refusing duplicate insertion.');
}
html = replaceOnce(html, '</body>',
  `  <script src="js/graphics/pulse-graphics-sdk.js"></script>
  <script src="js/graphics/pulse-graphics-runtime.js"></script>
  <script src="js/graphics/pulse-graphics-lab.js"></script>
</body>`,
  'load versioned Graphics SDK and Lab');
await write('www/index.html', html);

await write('www/js/graphics/pulse-graphics-sdk.js', await readPayload('pulse-graphics-sdk.js'));
await write('www/js/graphics/pulse-graphics-runtime.js', await readPayload('pulse-graphics-runtime.js'));
await write('www/js/graphics/pulse-graphics-lab.js', await readPayload('pulse-graphics-lab.js'));
await write('tests/graphics-engine.test.mjs', await readPayload('tests/graphics-engine.test.mjs'));

console.log('PULSE Graphics Lab Part 4 patch applied.');
