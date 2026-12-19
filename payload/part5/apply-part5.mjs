import { readFile, writeFile, mkdir, copyFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(process.argv[2] || '.');
const sourceRoot = path.dirname(fileURLToPath(import.meta.url));
const indexPath = path.join(root, 'www/index.html');
let html = await readFile(indexPath, 'utf8');

const cssTag = '<link rel="stylesheet" href="css/pulse-whats-new.css">';
const refreshCssTag = '<link rel="stylesheet" href="css/pulse-black-hole-refresh.css">';
const jsTag = '<script src="js/onboarding/pulse-whats-new.js" defer></script>';
const aiLabTag = '<script src="js/ai/pulse-ai-lab.js" defer></script>';

if (!html.includes(cssTag)) {
  const head = html.indexOf('</head>');
  if (head < 0) throw new Error('Part 5: </head> anchor not found in www/index.html');
  html = html.slice(0, head) + '  ' + cssTag + '\n' + html.slice(head);
}
if (!html.includes(refreshCssTag)) {
  const head = html.indexOf('</head>');
  if (head < 0) throw new Error('Part 5 refresh: </head> anchor not found in www/index.html');
  html = html.slice(0, head) + '  ' + refreshCssTag + '\n' + html.slice(head);
}
if (!html.includes(jsTag)) {
  const body = html.indexOf('</body>');
  if (body < 0) throw new Error('Part 5: </body> anchor not found in www/index.html');
  html = html.slice(0, body) + '  ' + jsTag + '\n' + html.slice(body);
}
if (!html.includes(aiLabTag)) {
  const body = html.indexOf('</body>');
  if (body < 0) throw new Error('Part 5 AI Lab: </body> anchor not found in www/index.html');
  html = html.slice(0, body) + '  ' + aiLabTag + '\n' + html.slice(body);
}

const cssTarget = path.join(root, 'www/css/pulse-whats-new.css');
const refreshCssTarget = path.join(root, 'www/css/pulse-black-hole-refresh.css');
const jsTarget = path.join(root, 'www/js/onboarding/pulse-whats-new.js');
const aiLabTarget = path.join(root, 'www/js/ai/pulse-ai-lab.js');
await mkdir(path.dirname(cssTarget), { recursive: true });
await mkdir(path.dirname(refreshCssTarget), { recursive: true });
await mkdir(path.dirname(jsTarget), { recursive: true });
await mkdir(path.dirname(aiLabTarget), { recursive: true });
await copyFile(path.join(sourceRoot, 'pulse-whats-new.css'), cssTarget);
await copyFile(path.join(sourceRoot, 'pulse-black-hole-refresh.css'), refreshCssTarget);
await copyFile(path.join(sourceRoot, 'pulse-whats-new.js'), jsTarget);
await copyFile(path.join(sourceRoot, 'pulse-ai-lab.js'), aiLabTarget);
await writeFile(indexPath, html, 'utf8');
console.log("PULSE Part 5 presentation and AI Lab installed.");
