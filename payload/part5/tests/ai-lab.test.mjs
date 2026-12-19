import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const source = await readFile(path.join(here, '..', 'pulse-ai-lab.js'), 'utf8');

test('AI Lab reports real inference capabilities and keeps training disabled without a backend', () => {
  assert.match(source, /getCapabilities/);
  assert.match(source, /getModelState/);
  assert.match(source, /loadModel/);
  assert.match(source, /unloadModel/);
  assert.match(source, /TRAINING_BACKEND = 'UNAVAILABLE'/);
  assert.match(source, /trainButton\.disabled = true/);
  assert.match(source, /НЕ ЗАПУЩЕНО/);
  assert.match(source, /ONNX inference — это запуск уже обученных весов, а не обучение/);
});

test('AI Lab does not claim GPU training or expose fabricated training progress', () => {
  assert.match(source, /GPU training/);
  assert.match(source, /Не реализовано/);
  assert.match(source, /Нет обучающей сессии/);
  assert.match(source, /Vulkan feature declaration сама по себе не подтверждает доступность GPU training/);
});
