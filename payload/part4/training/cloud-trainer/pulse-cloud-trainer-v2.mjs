import { buildTarArchive, trainingImagePath } from "./pulse-webdataset-core.mjs";

const MAX_SELECTED = 32;
const MAX_ARCHIVE_BYTES = 48 * 1024 * 1024;
const $ = id => document.getElementById(id);
const state = {
  loader: null, connected: false, token: "", currentRows: [], selected: new Map(),
  previewUrls: new Map(), controller: null, manifest: null, archive: null,
  validated: false, loading: false
};

function log(message) {
  const box = $("log");
  if (!box) return;
  const stamp = new Date().toLocaleTimeString("ru-RU", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  box.textContent += "\n[" + stamp + "] " + message;
  box.scrollTop = box.scrollHeight;
}
function setStatus(message, kind = "") {
  $("apiStatus").textContent = message;
  $("apiStatus").className = "status " + kind;
}
function setConnection(on, message) {
  $("connectionDot").className = "dot " + (on ? "good" : "");
  $("connectionBadge").textContent = message || (on ? "HUGGING FACE ONLINE" : "НЕ ПОДКЛЮЧЕНО");
}
function setProgress(percent, label) {
  $("progressBar").style.width = Math.max(0, Math.min(100, percent)) + "%";
  $("progressPercent").textContent = Math.round(percent) + "%";
  $("progressText").textContent = label;
}
function revokePreviews() {
  for (const url of state.previewUrls.values()) URL.revokeObjectURL(url);
  state.previewUrls.clear();
}
function resetPrepared() {
  state.validated = false;
  state.manifest = null;
  state.archive = null;
  $("exportModelBtn").disabled = true;
  $("copyReportBtn").disabled = true;
  if ($("statReady")) $("statReady").textContent = "—";
}
function cleanupPreviews() {
  const keep = new Set(state.currentRows.map(item => item.key));
  for (const key of state.selected.keys()) keep.add(key);
  for (const [key, url] of state.previewUrls) {
    if (!keep.has(key)) { URL.revokeObjectURL(url); state.previewUrls.delete(key); }
  }
}
function makePreview(item) {
  if (!state.previewUrls.has(item.key)) state.previewUrls.set(item.key, URL.createObjectURL(item.blob));
  return state.previewUrls.get(item.key);
}
function appendEmpty(parent, message) {
  const node = document.createElement("div");
  node.className = "empty";
  node.textContent = message;
  parent.appendChild(node);
}
function renderGallery() {
  const gallery = $("gallery");
  gallery.replaceChildren();
  if (!state.currentRows.length) {
    appendEmpty(gallery, "Загрузи TAR-фрагменты Hugging Face, чтобы просмотреть изображения.");
    return;
  }
  for (const item of state.currentRows) {
    const selected = state.selected.has(item.key);
    const card = document.createElement("button");
    card.type = "button";
    card.className = "photo" + (selected ? " selected" : "");
    card.setAttribute("aria-pressed", selected ? "true" : "false");
    card.title = item.memberPath;
    card.addEventListener("click", () => toggleSelection(item));
    const image = document.createElement("img");
    image.loading = "lazy";
    image.alt = item.name;
    image.src = makePreview(item);
    const mark = document.createElement("span");
    mark.className = "check";
    mark.textContent = selected ? "✓" : "+";
    const meta = document.createElement("div");
    meta.className = "photo-meta";
    const name = document.createElement("span");
    name.className = "photo-name";
    name.textContent = item.name;
    const score = document.createElement("span");
    score.textContent = item.qualityScore == null ? "—" : Math.round(item.qualityScore * 100) + "%";
    meta.append(name, score);
    card.append(image, mark, meta);
    gallery.appendChild(card);
  }
  $("galleryCount").textContent = state.currentRows.length + " изображений в памяти · источник: TAR";
}
function toggleSelection(item) {
  if (state.selected.has(item.key)) state.selected.delete(item.key);
  else {
    if (state.selected.size >= MAX_SELECTED) {
      setStatus("Лимит набора — " + MAX_SELECTED + " изображений. Удали часть перед добавлением.", "warn");
      return;
    }
    state.selected.set(item.key, item);
  }
  resetPrepared();
  renderGallery();
  updateSelection();
}
function updateSelection() {
  $("selectedCount").innerHTML = state.selected.size + " <small>/ " + MAX_SELECTED + "</small>";
  $("selectionMessage").textContent = state.selected.size < 5
    ? "Нужно минимум 5 изображений"
    : "Набор можно проверить";
  $("trainBtn").disabled = state.selected.size < 5 || state.loading || currentTrack() !== "vision_sr";
  $("clearSelectionBtn").disabled = state.selected.size === 0;
  const list = $("selectedList");
  list.replaceChildren();
  if (!state.selected.size) {
    appendEmpty(list, "Пока ничего не выбрано.");
    return;
  }
  for (const item of state.selected.values()) {
    const row = document.createElement("div");
    row.className = "selected-item";
    const image = document.createElement("img");
    image.alt = "";
    image.src = makePreview(item);
    const name = document.createElement("div");
    name.className = "selected-name";
    name.textContent = item.name + " · " + Math.round(item.size / 1024) + " KB";
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "remove";
    remove.textContent = "×";
    remove.title = "Удалить из набора";
    remove.addEventListener("click", () => toggleSelection(item));
    row.append(image, name, remove);
    list.appendChild(row);
  }
  $("statFound").textContent = String(state.selected.size);
}
function hamming64(left, right) {
  let bits = BigInt("0x" + left) ^ BigInt("0x" + right);
  let count = 0;
  while (bits) { bits &= bits - 1n; count++; }
  return count;
}
async function inspectImage(item) {
  const bitmap = await createImageBitmap(item.blob);
  try {
    item.width = bitmap.width;
    item.height = bitmap.height;
    if (bitmap.width < 128 || bitmap.height < 128) throw new Error("Размер меньше 128×128.");
    const canvas = document.createElement("canvas");
    canvas.width = 9;
    canvas.height = 8;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    if (!context) throw new Error("Canvas недоступен.");
    context.drawImage(bitmap, 0, 0, 9, 8);
    const pixels = context.getImageData(0, 0, 9, 8).data;
    const gray = [];
    let sum = 0;
    for (let y = 0; y < 8; y++) {
      for (let x = 0; x < 9; x++) {
        const i = (y * 9 + x) * 4;
        const value = (0.2126 * pixels[i] + 0.7152 * pixels[i + 1] + 0.0722 * pixels[i + 2]) / 255;
        gray.push(value);
        sum += value;
      }
    }
    const mean = sum / gray.length;
    let variance = 0, edge = 0, hash = 0n;
    for (let i = 0; i < gray.length; i++) variance += (gray[i] - mean) ** 2;
    variance /= gray.length;
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) {
      const index = y * 9 + x;
      edge += Math.abs(gray[index] - gray[index + 1]);
      hash = (hash << 1n) | (gray[index] > gray[index + 1] ? 1n : 0n);
    }
    edge /= 64;
    item.dHash = hash.toString(16).padStart(16, "0");
    item.qualityScore = Math.min(1, Math.sqrt(variance) * 2.8) * 0.55 + Math.min(1, edge * 3.5) * 0.45;
    return item;
  } finally { bitmap.close(); }
}
function selectDiverse(items, count) {
  const ranked = items.slice().sort((a, b) => b.qualityScore - a.qualityScore);
  const chosen = [];
  while (ranked.length && chosen.length < count) {
    if (!chosen.length) { chosen.push(ranked.shift()); continue; }
    let bestIndex = 0, bestScore = -Infinity;
    for (let i = 0; i < ranked.length; i++) {
      const nearest = Math.min(...chosen.map(item => hamming64(item.dHash, ranked[i].dHash)));
      const score = ranked[i].qualityScore * 0.7 + (nearest / 64) * 0.3;
      if (score > bestScore) { bestScore = score; bestIndex = i; }
    }
    chosen.push(ranked.splice(bestIndex, 1)[0]);
  }
  return chosen;
}
function formatBytes(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / 1024 / 1024).toFixed(2) + " MB";
}
function currentTrack() { return $("trackSelect").value; }
function updateTrackState() {
  const supported = currentTrack() === "vision_sr";
  $("trackNotice").textContent = supported
    ? "Совместимо: LUCID RGB-фотографии подходят для PULSE SR v3. Валидацию и тест нужно хранить отдельно."
    : currentTrack() === "rtx_neural_denoise"
      ? "RTX Neural требует пары noisy/clean HDR-рендеров и depth/normals/albedo. Обычные фотографии не подходят."
      : "FrameGen требует последовательности кадров, motion vectors и depth. Одиночные фотографии не подходят.";
  $("loadPageBtn").disabled = !state.connected || !supported || state.loading;
  $("randomBtn").disabled = !state.currentRows.length || !supported;
  $("trainBtn").disabled = state.selected.size < 5 || !supported || state.loading;
  if (!supported) resetPrepared();
}
async function connectDataset() {
  const dataset = $("datasetId").value.trim();
  const token = $("hfToken").value.trim();
  if (state.controller) state.controller.abort();
  state.loading = false;
  $("stopBtn").disabled = true;
  $("connectBtn").disabled = true;
  setConnection(false, "ПОДКЛЮЧЕНИЕ…");
  setStatus("Подключаюсь напрямую к Hub API и индексирую TAR-файлы. Dataset Viewer /rows не используется.");
  $("formatWarning").classList.add("hidden");
  log("Подключение к " + dataset);
  try {
    const result = await state.loader.connect({ dataset, token });
    state.token = token;
    state.connected = true;
    state.currentRows = [];
    state.selected.clear();
    revokePreviews();
    resetPrepared();
    setConnection(true, "HUGGING FACE ONLINE");
    $("datasetHint").textContent = result.dataset + " · ревизия " + result.revision.slice(0, 10) + " · " + result.shardCount + " TAR-файлов · " + formatBytes(result.totalBytes);
    $("licenseBadge").textContent = "ЛИЦЕНЗИЯ: " + (result.license || "ТРЕБУЕТ ПРОВЕРКИ");
    $("partialHint").textContent = "WebDataset TAR · immutable revision";
    setStatus("Подключено. Данные будут читаться небольшими фрагментами без загрузки полных архивов.", "good");
    log("Hub подключён. Revision " + result.revision + "; TAR shards: " + result.shardCount + ".");
    updateTrackState();
    updateSelection();
  } catch (error) {
    state.connected = false;
    setConnection(false, "ОШИБКА HUB API");
    setStatus(state.loader.formatError(error), "bad");
    $("datasetHint").textContent = "Проверь ID, доступ к датасету и соединение.";
    log("Ошибка подключения: " + state.loader.formatError(error));
  } finally {
    $("connectBtn").disabled = false;
  }
}
async function loadSamples() {
  if (!state.connected || currentTrack() !== "vision_sr" || state.loading) return;
  state.loading = true;
  state.controller = new AbortController();
  $("loadPageBtn").disabled = true;
  $("randomBtn").disabled = true;
  $("stopBtn").disabled = false;
  setProgress(0, "Открываю TAR-фрагменты…");
  setStatus("Читаю ограниченные диапазоны TAR через Hugging Face Hub SDK. Полные архивы не скачиваются.");
  try {
    const limit = Math.min(32, Number($("pageSize").value) || 24);
    const result = await state.loader.sample({
      limit,
      signal: state.controller.signal,
      onProgress: progress => {
        if (progress.stage === "shard") {
          setProgress((progress.current / Math.max(1, progress.total)) * 80,
            "TAR-файл " + progress.current + "/" + progress.total + " · " + progress.path);
        }
      }
    });
    let accepted = 0;
    for (const item of result) {
      try {
        await inspectImage(item);
        if (!state.currentRows.some(row => row.key === item.key)) {
          state.currentRows.push(item);
          accepted++;
        }
      } catch (error) {
        log("Пропуск " + item.name + ": " + error.message);
      }
    }
    state.currentRows = state.currentRows.slice(-96);
    cleanupPreviews();
    setProgress(100, "Получено " + accepted + " новых изображений");
    $("galleryCount").textContent = state.currentRows.length + " изображений · " + formatBytes(state.loader.stats.sessionBytes) + " сетевых данных";
    $("statSize").textContent = formatBytes(state.loader.stats.sessionBytes);
    $("datasetHint").textContent = state.loader.dataset + " · shard'ов использовано: " + state.loader.stats.usedShards;
    renderGallery();
    updateSelection();
    setStatus("Загружено " + accepted + " новых изображений. Исходные данные остаются в памяти вкладки.", "good");
    log("Загрузка завершена: " + accepted + " изображений; передано " + formatBytes(state.loader.stats.sessionBytes) + ".");
  } catch (error) {
    if (error.name === "AbortError") {
      setStatus("Загрузка остановлена. Уже полученные изображения сохранены в текущем наборе.", "warn");
      log("Пользователь остановил загрузку.");
    } else {
      setStatus(state.loader.formatError(error), "bad");
      log("Ошибка TAR: " + state.loader.formatError(error));
    }
  } finally {
    state.loading = false;
    state.controller = null;
    $("stopBtn").disabled = true;
    $("loadPageBtn").disabled = !state.connected || currentTrack() !== "vision_sr";
    $("randomBtn").disabled = !state.currentRows.length;
    $("trainBtn").disabled = state.selected.size < 5 || currentTrack() !== "vision_sr";
  }
}
function autoPick() {
  if (currentTrack() !== "vision_sr") return;
  const candidates = state.currentRows.filter(item => !state.selected.has(item.key));
  const count = Math.min(12, MAX_SELECTED - state.selected.size, candidates.length);
  if (!count) {
    setStatus("Нет новых изображений для автоподбора. Загрузи ещё TAR-фрагменты.", "warn");
    return;
  }
  const picked = selectDiverse(candidates, count);
  for (const item of picked) state.selected.set(item.key, item);
  resetPrepared();
  renderGallery();
  updateSelection();
  setStatus("Автоподбор завершён: выбраны изображения с деталями и перцептивным разнообразием. Это эвристика, не модельный active learning.", "good");
  log("Автоподбор: " + picked.length + " изображений.");
}
async function validateSelection() {
  if (currentTrack() !== "vision_sr") throw new Error("Выбранный тип данных не поддерживается этим датасетом.");
  if (!state.connected) throw new Error("Сначала подключи Hugging Face.");
  if (state.selected.size < 5) throw new Error("Выбери минимум 5 изображений.");
  const license = state.loader.license;
  if (license !== "cc0-1.0") throw new Error("Не удалось подтвердить CC0-1.0 по карточке датасета. Экспорт заблокирован до проверки лицензии.");
  let total = 0, count = 0;
  const samples = [];
  for (const item of state.selected.values()) {
    const image = await inspectImage(item);
    total += item.size;
    if (total > MAX_ARCHIVE_BYTES) throw new Error("Набор превышает лимит 48 MB. Уменьши число изображений.");
    count++;
    samples.push({
      sample_id: "lucid_" + String(count).padStart(4, "0"),
      path: trainingImagePath(count, item.memberPath),
      sha256: item.sha256,
      width: image.width,
      height: image.height,
      bytes: item.size,
      source: item.source
    });
  }
  const manifest = {
    schema_version: 4,
    format: "pulse.training.dataset.v4",
    track: "vision_sr",
    architecture: {
      name: "PULSEReconstructionNet",
      version: 3,
      channels: 48,
      residual_dense_blocks: 12,
      growth_channels: 24,
      scale: 2,
      input: "RGB NCHW 64x64",
      target: "RGB NCHW 128x128",
      trainer: "payload/part4/training/train_pulse_sr.py"
    },
    source: {
      provider: "Hugging Face Hub",
      repo_id: state.loader.dataset,
      immutable_revision: state.loader.revision,
      license: license,
      shard_count_available: state.loader.files.length,
      shard_count_sampled: state.loader.usedShards.size
    },
    split_policy: {
      included_split: "train",
      validation_included: false,
      test_included: false,
      note: "This is a small train-only sample pack, not a full audited training dataset. Use the independent Phips/lucid-val-512 benchmark for evaluation. Preserve original-photo groups when building full splits."
    },
    sampler: {
      method: "quality-and-perceptual-diversity-heuristic",
      not_model_active_learning: true
    },
    sample_count: samples.length,
    image_bytes: total,
    samples
  };
  state.manifest = manifest;
  state.archive = await buildTarArchive([
    ...Array.from(state.selected.values()).map((item, index) => ({
      path: trainingImagePath(index + 1, item.memberPath),
      data: item.blob
    })),
    { path: "pulse_training_manifest.json", data: new TextEncoder().encode(JSON.stringify(manifest, null, 2)) },
    { path: "ATTRIBUTION.txt", data: new TextEncoder().encode(
      "PULSE SR v3 training sample pack\n" +
      "Dataset: " + state.loader.dataset + "\nRevision: " + state.loader.revision + "\n" +
      "License: CC0-1.0 as declared by the Hugging Face dataset card.\n" +
      "This archive contains train-only sample images and is not a full audited dataset.\n" +
      "Independent validation/test scenes must remain separate.\n"
    ) },
    { path: "HOW_TO_USE.txt", data: new TextEncoder().encode(
      "PULSE Training Core v4 / PULSEReconstructionNet v3\n\n" +
      "1. Extract this archive into a dataset workspace; its images are in train/.\n" +
      "2. Prepare a separate val/ directory from the independent Phips/lucid-val-512 dataset.\n" +
      "3. Run payload/part4/training/audit_dataset.py before training.\n" +
      "4. Run payload/part4/training/train_pulse_sr.py with --data pointing to the workspace.\n" +
      "5. Keep test scenes completely separate and use the independent benchmark/evolution gate.\n\n" +
      "This browser prepares a small data package. It does not train PULSEReconstructionNet or export ONNX weights.\n"
    ) }
  ]);
  if (state.archive.size > MAX_ARCHIVE_BYTES + 1024 * 1024) throw new Error("Готовый TAR-пакет превысил безопасный лимит.");
  state.validated = true;
  $("statFound").textContent = String(samples.length);
  $("statReady").textContent = String(count);
  $("statSize").textContent = formatBytes(state.archive.size);
  $("exportModelBtn").disabled = false;
  $("copyReportBtn").disabled = false;
  setProgress(100, "Набор проверен · пакет готов к экспорту");
  setStatus("Набор проверен: " + count + " train-изображений, CC0-1.0, ревизия закреплена. Validation/test намеренно не смешиваются с train.", "good");
  log("Manifest v4 готов. Архив: " + formatBytes(state.archive.size) + "; PULSE SR v3 contract.");
}
async function onValidate() {
  $("trainBtn").disabled = true;
  resetPrepared();
  setProgress(8, "Проверяю изображения и метаданные…");
  try { await validateSelection(); }
  catch (error) {
    resetPrepared();
    setProgress(0, "Проверка не пройдена");
    setStatus(error.message, "bad");
    log("Проверка набора: " + error.message);
  } finally {
    $("trainBtn").disabled = state.selected.size < 5 || currentTrack() !== "vision_sr" || state.loading;
  }
}
function downloadArchive() {
  if (!state.validated || !state.archive) return;
  const url = URL.createObjectURL(state.archive);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "PULSE-SR-v3-training-sample.tar";
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
  log("Экспорт TAR-пакета запущен.");
}
async function copyManifest() {
  if (!state.manifest) return;
  const content = JSON.stringify(state.manifest, null, 2);
  try {
    await navigator.clipboard.writeText(content);
    setStatus("Manifest v4 скопирован.", "good");
  } catch (_) {
    setStatus("Буфер обмена недоступен. Используй экспорт TAR-пакета.", "warn");
  }
}
async function boot() {
  try {
    const module = await import("./pulse-webdataset-loader.mjs");
    state.loader = new module.PulseWebDatasetLoader();
    state.loader.formatError = module.formatHubError;
  } catch (error) {
    setConnection(false, "HUB SDK НЕ ЗАГРУЖЕН");
    setStatus("Не удалось загрузить официальный Hugging Face SDK из CDN. Проверь соединение и разрешение cdn.jsdelivr.net: " + error.message, "bad");
    log("Ошибка загрузки SDK: " + error.message);
    $("connectBtn").disabled = true;
    return;
  }
  $("connectBtn").addEventListener("click", connectDataset);
  $("clearTokenBtn").addEventListener("click", () => {
    $("hfToken").value = "";
    state.token = "";
    if (state.loader) state.loader.token = "";
    setStatus("Поле токена очищено. Для публичного CC0 датасета токен обычно не нужен.");
  });
  $("loadPageBtn").addEventListener("click", loadSamples);
  $("randomBtn").addEventListener("click", autoPick);
  $("trainBtn").addEventListener("click", onValidate);
  $("stopBtn").addEventListener("click", () => {
    if (state.controller) state.controller.abort();
    $("stopBtn").disabled = true;
  });
  $("clearSelectionBtn").addEventListener("click", () => {
    state.selected.clear();
    resetPrepared();
    renderGallery();
    updateSelection();
  });
  $("exportModelBtn").addEventListener("click", downloadArchive);
  $("copyReportBtn").addEventListener("click", copyManifest);
  $("trackSelect").addEventListener("change", updateTrackState);
  $("hfToken").addEventListener("input", () => { state.token = $("hfToken").value.trim(); });
  updateSelection();
  updateTrackState();
  log("PULSE Training Core v4 online. Browser TAR loader ready.");
}
boot();
