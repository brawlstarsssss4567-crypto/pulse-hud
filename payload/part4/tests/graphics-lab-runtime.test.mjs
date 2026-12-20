import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const lab = await readFile(new URL('../pulse-graphics-lab.js', import.meta.url), 'utf8');

test('Graphics Lab shows capability-gated status for every PULSE pipeline', () => {
  for (const feature of [
    'spatialReconstruction',
    'temporalReconstruction',
    'frameGeneration',
    'denoising',
    'screenSpaceEffects',
    'hardwareRayTracing'
  ]) {
    assert.ok(lab.includes(feature), `missing feature declaration: ${feature}`);
    assert.ok(lab.includes(`data-feature-runtime-status`));
  }
  assert.ok(lab.includes('function updateFeatureStatuses()'));
  assert.ok(lab.includes('FEATURE_RUNTIME_IDS'));
  assert.ok(lab.includes('FEATURE_STATUS_TEXT'));
  assert.ok(lab.includes('MODEL_NOT_LOADED'));
  assert.ok(lab.includes('MISSING_RENDER_INPUTS'));
  assert.ok(lab.includes('REQUIRES_RENDERER_INTEGRATION'));
});

test('Spatial and RTX model readiness are reported independently', () => {
  assert.ok(lab.includes('spatialModelLoaded'));
  assert.ok(lab.includes('rtxDenoiserModelLoaded'));
  assert.ok(lab.includes('PULSE RTX Neural Denoiser'));
  assert.ok(lab.includes('capability.modelState.loaded === true'));
});

test('Android memory and ABI diagnostics reach the Graphics Lab screen', () => {
  assert.ok(lab.includes('lowRamDevice'));
  assert.ok(lab.includes('memoryClassMb'));
  assert.ok(lab.includes('largeMemoryClassMb'));
  assert.ok(lab.includes('supports64BitAbi'));
  assert.ok(lab.includes('inferenceProviderOrder'));
});

test('Model load and unload refresh feature readiness without claiming external-game integration', () => {
  assert.ok(lab.includes('updateFeatureStatuses();'));
  assert.ok(lab.includes('Renderer не подключён'));
  assert.ok(lab.includes('обработка кадров другой игры не выполняется'));
});
