import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, readFile, writeFile, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';

const here = path.dirname(fileURLToPath(import.meta.url));
const script = path.join(here, '..', 'apply-part5.mjs');

test('Part 5 installer adds presentation assets and script tags', async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), 'pulse-part5-'));
  try {
    await mkdir(path.join(root, 'www'), { recursive: true });
    await writeFile(path.join(root, 'www/index.html'), '<html><head></head><body><main>App</main></body></html>');
    const result = spawnSync(process.execPath, [script, root], { encoding: 'utf8' });
    assert.equal(result.status, 0, result.stderr);
    const html = await readFile(path.join(root, 'www/index.html'), 'utf8');
    const js = await readFile(path.join(root, 'www/js/onboarding/pulse-whats-new.js'), 'utf8');
    const css = await readFile(path.join(root, 'www/css/pulse-whats-new.css'), 'utf8');
    const refreshCss = await readFile(path.join(root, 'www/css/pulse-black-hole-refresh.css'), 'utf8');
    const aiLab = await readFile(path.join(root, 'www/js/ai/pulse-ai-lab.js'), 'utf8');
    assert.ok(html.includes('css/pulse-whats-new.css'));
    assert.ok(html.includes('css/pulse-black-hole-refresh.css'));
    assert.ok(refreshCss.includes('--pulse-cyan'));
    assert.ok(refreshCss.includes('.pai-panel'));
    assert.ok(refreshCss.includes('.pulse-graphics-panel'));
    assert.ok(refreshCss.includes('prefers-reduced-motion'));
    assert.ok(html.includes('js/onboarding/pulse-whats-new.js'));
    assert.ok(html.includes('js/ai/pulse-ai-lab.js'));
    assert.ok(js.includes('role="dialog"'));
    assert.ok(js.includes('PULSE DLSS'));
    assert.ok(js.includes('PULSE RTX'));
    assert.ok(js.includes('localStorage'));
    assert.ok(css.includes('prefers-reduced-motion'));
    assert.ok(css.includes('@keyframes pwnTextIn'));
    assert.ok(aiLab.includes('PULSE AI Training Lab'));
    assert.ok(aiLab.includes('Начать обучение'));
    assert.ok(aiLab.includes('TRAINING_BACKEND = \'UNAVAILABLE\''));
    assert.ok(aiLab.includes('trainButton.disabled = true'));
  } finally { await rm(root, { recursive: true, force: true }); }
});

test('Part 5 installer is idempotent', async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), 'pulse-part5-repeat-'));
  try {
    await mkdir(path.join(root, 'www'), { recursive: true });
    await writeFile(path.join(root, 'www/index.html'), '<html><head></head><body></body></html>');
    for (let i=0;i<2;i++) {
      const result = spawnSync(process.execPath, [script, root], { encoding: 'utf8' });
      assert.equal(result.status, 0, result.stderr);
    }
    const html = await readFile(path.join(root, 'www/index.html'), 'utf8');
    assert.equal(html.split('css/pulse-whats-new.css').length - 1, 1);
    assert.equal(html.split('css/pulse-black-hole-refresh.css').length - 1, 1);
    assert.equal(html.split('js/onboarding/pulse-whats-new.js').length - 1, 1);
    assert.equal(html.split('js/ai/pulse-ai-lab.js').length - 1, 1);
  } finally { await rm(root, { recursive: true, force: true }); }
});

test('AI Lab displays native device capability fields without fabricating training progress', async () => {
  const aiLab = await readFile(new URL('../pulse-ai-lab.js', import.meta.url), 'utf8');
  for (const field of ['Android API', 'Версия Android', 'Архитектура ABI', 'RAM всего', 'RAM свободно', 'Частота дисплея']) {
    assert.ok(aiLab.includes(field), 'missing device field: ' + field);
  }
  assert.ok(aiLab.includes("TRAINING_BACKEND = 'UNAVAILABLE'"));
  assert.ok(aiLab.includes("trainButton.disabled = true"));
});
