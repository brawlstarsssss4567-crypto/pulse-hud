import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const read = relative => readFile(path.join(root, relative), 'utf8');

test('Graphics Lab is wired into the existing Astra UI without replacing the app shell', async () => {
  const html = await read('www/index.html');
  const controls = await read('www/js/native-controls.js');
  assert.ok(html.includes('js/graphics/pulse-graphics-sdk.js'));
  assert.ok(html.includes('js/graphics/pulse-graphics-lab.js'));
  assert.ok(html.includes('pulseGamingSession'), 'the Part 3 anchor must remain');
  assert.ok(controls.includes('window.PulseGraphicsNative'));
  assert.ok(controls.includes('native.getGraphicsCapabilities'));
  assert.ok(controls.includes('native.setGraphicsMode'));
});

test('Graphics SDK validates input descriptors and rejects incomplete temporal inputs', async () => {
  const sdk = await read('www/js/graphics/pulse-graphics-sdk.js');
  assert.ok(sdk.includes('validateFramePacket'));
  assert.ok(sdk.includes('motionVectors'));
  assert.ok(sdk.includes('depth'));
  assert.ok(sdk.includes('ABI_VERSION'));
  assert.ok(sdk.includes('MAX_DIMENSION'));
});

test('Graphics Lab never claims settings activate an external game renderer', async () => {
  const lab = await read('www/js/graphics/pulse-graphics-lab.js');
  const sdk = await read('www/js/graphics/pulse-graphics-sdk.js');
  const nativeEngine = await read('native/android/PulseGraphicsEngine.java');
  assert.ok(lab.includes('rendererIntegrated'));
  assert.ok(sdk.includes('REQUIRES_RENDERER_INTEGRATION'));
  assert.ok(nativeEngine.includes('rendererIntegrated,'));
  assert.ok(nativeEngine.includes('STATUS_REQUIRES_RENDERER'));
  assert.ok(!lab.includes('FPS +'), 'do not invent frame-rate gains');
  assert.ok(lab.includes('Renderer не подключён'));
});

test('Graphics shaders expose their required renderer inputs', async () => {
  const base = 'graphics-sdk/v1/shaders/';
  const temporal = await read(base + 'temporal_reconstruct.comp');
  const frameGen = await read(base + 'frame_interpolate.comp');
  const denoise = await read(base + 'denoise.comp');
  const upscale = await read(base + 'spatial_upscale.comp');
  const reflections = await read(base + 'screen_space_reflections.comp');
  assert.ok(temporal.includes('motionVectors') && temporal.includes('historyLinearDepth'));
  assert.ok(frameGen.includes('motion0') && frameGen.includes('motion1'));
  assert.ok(denoise.includes('linearDepth'));
  assert.ok(upscale.includes('catmullRom'));
  assert.ok(reflections.includes('linearDepth') && reflections.includes('viewNormal'));
});
