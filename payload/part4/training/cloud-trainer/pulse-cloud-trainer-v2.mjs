import { buildTarArchive, trainingImagePath } from "./pulse-webdataset-core.mjs";

const MAX_SELECTED = 32;
const MAX_ARCHIVE_BYTES = 48 * 1024 * 1024;
const $ = id => document.getElementById(id);
const state = {
  loader: null, publisher: null, connected: false, token: "", currentRows: [], selected: new Map(),
  previewUrls: new Map(), controller: null, manifest: null, archive: null,
  validated: false, loading: false, autoLoading: false, autoLoadStarted: false,
  publishTrainingData: null, normalizeGitHubToken: null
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
  if ($("publishDataBtn")) $("publishDataBtn").disabled = true;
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
  if ($("publishDataBtn")) $("publishDataBtn").disabled = !state.validated || state.loading || state.autoLoading || currentTrack() !== "vision_sr";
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
    ? "Vision / SR активен: LUCID CC0 RGB-тайлы подходят для пространственного x2. Внутри Python-тренера работают ActiveLearningReplaySampler и журнал экспериментов."
    : currentTrack() === "rtx_neural_denoise"
      ? "RTX Neural пока не запускается из этого RGB-источника: нужны синхронные noisy/clean HDR-рендеры одной сцены и 10-канальные guides (depth, normals, albedo)."
      : "Motion / FrameGen пока не запускается из одиночных фото: нужны изолированные видео-последовательности, depth и motion vectors.";
  $("loadPageBtn").disabled = !state.connected || !supported || state.loading;
  $("randomBtn").disabled = !state.currentRows.length || !supported || state.loading;
  $("trainBtn").disabled = state.selected.size < 5 || !supported || state.loading;
  $("autoRunBtn").disabled = !supported || state.loading;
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
    return true;
  } catch (error) {
    state.connected = false;
    setConnection(false, "ОШИБКА HUB API");
    setStatus(state.loader.formatError(error), "bad");
    $("datasetHint").textContent = "Проверь ID, доступ к датасету и соединение.";
    log("Ошибка подключения: " + state.loader.formatError(error));
    return false;
  } finally {
    $("connectBtn").disabled = false;
  }
}
async function loadSamples() {
  if (!state.connected || currentTrack() !== "vision_sr" || state.loading) return 0;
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
    return accepted;
  } catch (error) {
    if (error.name === "AbortError") {
      setStatus("Загрузка остановлена. Уже полученные изображения сохранены в текущем наборе.", "warn");
      log("Пользователь остановил загрузку.");
    } else {
      setStatus(state.loader.formatError(error), "bad");
      log("Ошибка TAR: " + state.loader.formatError(error));
    }
    return 0;
  } finally {
    state.loading = false;
    state.controller = null;
    $("stopBtn").disabled = true;
    $("loadPageBtn").disabled = !state.connected || currentTrack() !== "vision_sr";
    $("randomBtn").disabled = !state.currentRows.length || currentTrack() !== "vision_sr";
    $("trainBtn").disabled = state.selected.size < 5 || currentTrack() !== "vision_sr";
    $("autoRunBtn").disabled = currentTrack() !== "vision_sr";
  }
}
function autoPick(requestedCount = 12) {
  if (currentTrack() !== "vision_sr") return 0;
  const candidates = state.currentRows.filter(item => !state.selected.has(item.key));
  const count = Math.min(Math.max(1, Number(requestedCount) || 12), MAX_SELECTED - state.selected.size, candidates.length);
  if (!count) {
    setStatus("Нет новых изображений для автоподбора. Загрузи ещё TAR-фрагменты.", "warn");
    return 0;
  }
  const picked = selectDiverse(candidates, count);
  for (const item of picked) state.selected.set(item.key, item);
  resetPrepared();
  renderGallery();
  updateSelection();
  setStatus("Автоподбор завершён: выбраны изображения с деталями и перцептивным разнообразием. Это эвристика, не модельный active learning.", "good");
  log("Автоподбор: " + picked.length + " изображений.");
  return picked.length;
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
    schema_version: 5,
    format: "pulse.recursive-learning.dataset.v5",
    project: "PULSE: Black Hole",
    architecture: {
      controller: "PULSE Recursive Learning Architecture v4",
      shared_quality_control_plane: true,
      tracks: [
        { id: "vision_sr", name: "Vision / Super Resolution", model: "PULSEReconstructionNet", version: 3, input: "RGB NCHW 64x64", output: "RGB NCHW 128x128", scale: 2, channels: 48, residual_dense_blocks: 12, growth_channels: 24 },
        { id: "rtx_neural_denoise", name: "RTX Neural Denoising", model: "guide-conditioned linear-HDR reconstruction", version: 1, input_channels: 10, output_channels: 3, tile: "64x64", required_guides: ["view_depth", "view_normals", "diffuse_albedo"], data_requirement: "paired low-SPP noisy and high-SPP clean renders from the same scene" },
        { id: "motion_framegen", name: "Motion / Frame Generation", model: "motion-compensated frame synthesis", version: 2, data_requirement: "source-isolated video sequences with depth and motion vectors" }
      ],
      selected_track: "vision_sr",
      trainer: "payload/part4/training/train_pulse_sr.py"
    },
    learning_cycle: [
      "data_intelligence",
      "train_only_active_learning",
      "candidate_model_evolution",
      "independent_quality_lab",
      "evolution_gate",
      "experiment_ledger"
    ],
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
      no_source_group_mixing: true,
      note: "This browser pack is a small train-only sample. Keep source groups isolated and use separate validation/test datasets for all quality decisions."
    },
    data_intelligence: {
      sha256_per_sample: true,
      dimensions_checked: true,
      perceptual_duplicate_hint: "dHash used only for browser preselection; full source/hash audit remains in the Python dataset audit."
    },
    active_learning: {
      browser_preselection: "quality-and-perceptual-diversity-heuristic",
      browser_preselection_is_model_active_learning: false,
      training_sampler: "ActiveLearningReplaySampler",
      replay_fraction: 0.10,
      warmup_epochs: 2,
      difficulty_signal: "training-only per-sample MSE EMA",
      validation_and_test_used_for_sampling: false
    },
    quality_control: {
      independent_test_scenes_required: 100,
      minimum_psnr_gain_db: 0.05,
      ssim_regression_allowed: false,
      lpips_regression_allowed: false,
      maximum_latency_regression_fraction: 0.05,
      maximum_memory_regression_fraction: 0.05,
      production_minimum_psnr_db: 35.0,
      status: "NOT_EVALUATED",
      measured_metrics: null
    },
    experiment_ledger: {
      format: "JSONL",
      status: "PENDING_REAL_TRAINING_AND_INDEPENDENT_BENCHMARK",
      checkpoint_sha256: null,
      gate_decision: null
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
      "PULSE Recursive Learning v4 · Vision SR v3 train-only sample pack\n" +
      "Dataset: " + state.loader.dataset + "\nRevision: " + state.loader.revision + "\n" +
      "License: CC0-1.0 as declared by the Hugging Face dataset card.\n" +
      "This archive contains train-only sample images and is not a full audited dataset.\n" +
      "Independent validation/test scenes must remain separate.\n"
    ) },
    { path: "HOW_TO_USE.txt", data: new TextEncoder().encode(
      "PULSE Recursive Learning Architecture v4 / PULSEReconstructionNet v3\n\n" +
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
  $("publishDataBtn").disabled = false;
  setProgress(100, "Набор проверен · пакет готов к экспорту");
  setStatus("Набор проверен: " + count + " train-изображений, CC0-1.0, ревизия закреплена. Validation/test намеренно не смешиваются с train.", "good");
  log("Manifest v4 готов. Архив: " + formatBytes(state.archive.size) + "; PULSE SR v3 contract.");
}

const MAX_UPLOAD_FILE_BYTES = 8 * 1024 * 1024;
const MAX_UPLOAD_BATCH_BYTES = 30 * 1024 * 1024;
async function uploadSelectedFiles(files) {
  const status = $("githubUploadStatus");
  let token = "";
  try {
    token = state.normalizeGitHubToken($("githubToken").value);
  } catch (error) {
    status.className = "status bad";
    status.textContent = error.message;
    return;
  }
  if (!token) { status.className="status bad"; status.textContent="Сначала добавь GitHub Fine-grained token с Contents: Read and write."; return; }
  if (!/^(github_pat_|ghp_)[A-Za-z0-9_]+$/.test(token)) {
    status.className="status bad";
    status.textContent="Токен содержит недопустимые символы или имеет неверный формат. Скопируй GitHub token заново (github_pat_...), без кавычек и пробелов.";
    return;
  }
  const ignoredDirs = new Set([".git","node_modules","__pycache__"]);
  const blockedNames = new Set([".env",".env.local",".env.production","id_rsa","id_ed25519"]);
  const candidates = files.filter(file => {
    const rel=file.webkitRelativePath || file.name;
    return !rel.split("/").some(part=>ignoredDirs.has(part)) &&
      !blockedNames.has(file.name.toLowerCase()) &&
      ![".pem",".key",".p12",".pfx"].some(ext=>file.name.toLowerCase().endsWith(ext));
  });
  const oversized=candidates.filter(file=>file.size>MAX_UPLOAD_FILE_BYTES);
  const accepted=candidates.filter(file=>file.size<=MAX_UPLOAD_FILE_BYTES);
  const total=accepted.reduce((sum,file)=>sum+file.size,0);
  if(!accepted.length){status.className="status warn";status.textContent="Нет подходящих файлов: секреты и файлы больше 8 MB пропускаются.";return;}
  if(accepted.length>50 || total>MAX_UPLOAD_BATCH_BYTES){status.className="status warn";status.textContent="Лимит одной отправки: 50 файлов и 30 MB. Раздели папку на несколько отправок.";return;}
  const buttons=["uploadFilesBtn","uploadFolderBtn"]; buttons.forEach(id=>$(id).disabled=true);
  const stamp=new Date().toISOString().replace(/[:.]/g,"-");
  const results=[];
  try {
    for(let i=0;i<accepted.length;i++){
      const file=accepted[i]; status.textContent="Отправка "+(i+1)+"/"+accepted.length+": "+file.name;
      const parts=(file.webkitRelativePath || file.name).split("/").filter(Boolean);
      if(parts.length>1) parts.shift();
      const safePath=parts.map(part=>part.replace(/[^A-Za-z0-9._-]/g,"_")).join("/");
      if(!safePath || safePath.split("/").some(part=>part==="." || part==="..")) throw new Error("Недопустимый путь файла: "+file.name);
      const path="payload/part4/training/web-uploads/"+stamp+"/"+safePath;
      const bytes=new Uint8Array(await file.arrayBuffer()); let binary="";
      for(let offset=0;offset<bytes.length;offset+=32768) binary+=String.fromCharCode(...bytes.subarray(offset,Math.min(bytes.length,offset+32768)));
      const response=await fetch("https://api.github.com/repos/brawlstarsssss4567-crypto/pulse-hud/contents/"+path.split("/").map(encodeURIComponent).join("/"),{
        method:"PUT",
        headers:new Headers({
          "Accept":"application/vnd.github+json",
          "Authorization":"Bearer "+token,
          "X-GitHub-Api-Version":"2022-11-28",
          "Content-Type":"application/json"
        }),
        body:JSON.stringify({message:"data: upload selected PULSE training artifact "+file.name,content:btoa(binary),branch:$("githubBranch").value.trim()})
      });
      let result={}; try{result=await response.json();}catch(_){}
      if(!response.ok) throw new Error("GitHub HTTP "+response.status+"."+ (result.message ? " GitHub: "+result.message : "")+" Файл: "+file.name);
      if(!result.commit || !result.commit.sha || !result.content) throw new Error("GitHub не вернул подтверждение commit для "+file.name);
      results.push(result);
    }
    status.className="status good";
    status.textContent="Успешно отправлено "+results.length+" файлов в payload/part4/training/web-uploads/."+(oversized.length?" Пропущено больших файлов: "+oversized.length+".":"");
    $("githubStatus").textContent="GitHub: загружено файлов — "+results.length+"; последний commit "+results[results.length-1].commit.sha.slice(0,7);
    log("GitHub: отправлено "+results.length+" файлов из выбранного набора.");
  } catch(error) {
    status.className="status bad"; status.textContent=error.message || "Не удалось загрузить файлы."; log("GitHub file upload error: "+status.textContent);
  } finally { buttons.forEach(id=>$(id).disabled=false); }
}

async function publishPreparedDataToGitHub() {
  const button = $("publishDataBtn");
  const status = $("publishDataStatus");
  if (state.loading || state.autoLoading) { status.className = "status warn"; status.textContent = "Дождись завершения загрузки данных."; return; }
  if (!state.validated || !state.manifest || state.selected.size < 5) { status.className = "status warn"; status.textContent = "Сначала дождись автоматической подготовки или проверь набор."; return; }
  let token;
  try { token = state.normalizeGitHubToken($("githubToken").value); }
  catch (error) { status.className = "status bad"; status.textContent = error.message; return; }
  button.disabled = true;
  status.className = "status";
  try {
    const uploaded = await state.publishTrainingData({
      repository: "brawlstarsssss4567-crypto/pulse-hud",
      branch: $("githubBranch").value.trim(),
      token,
      manifest: state.manifest,
      samples: Array.from(state.selected.values()),
      onProgress: (done, total, name) => { status.textContent = "Отправка в GitHub: " + done + "/" + total + " · " + name; }
    });
    const report = await state.publisher({ repository: "brawlstarsssss4567-crypto/pulse-hud", branch: $("githubBranch").value.trim(), token, manifest: state.manifest });
    status.className = "status good";
    status.textContent = "Готово: " + uploaded.imageCount + " изображений, manifest и attribution отправлены в " + uploaded.root + ". Отчёт: " + report.path;
    $("githubStatus").textContent = "GitHub: данные опубликованы · commit " + uploaded.commitSha.slice(0, 7);
    log("GitHub: набор данных (" + uploaded.imageCount + " изображений) и experiment report опубликованы.");
  } catch (error) {
    status.className = "status bad"; status.textContent = error.message || "Не удалось опубликовать подготовленный набор.";
    $("githubStatus").textContent = "GitHub: " + status.textContent; log("GitHub data publish error: " + status.textContent);
  } finally { button.disabled = !state.validated || currentTrack() !== "vision_sr"; }
}
async function runAutomatic() {
  const button = $("autoRunBtn");
  if (currentTrack() !== "vision_sr" || state.loading || state.autoLoading) return;
  button.disabled = true;
  $("connectBtn").disabled = true;
  setProgress(0, "Автоматический запуск…");
  try {
    if (!state.connected) {
      setStatus("Шаг 1/4: подключаю Hugging Face и фиксирую ревизию датасета…");
      const connected = await connectDataset();
      if (!connected) throw new Error("Не удалось подключить Hugging Face. Проверь ID датасета и доступ.");
    }

    let attempts = 0;
    while (state.selected.size < MAX_SELECTED && attempts < 4) {
      attempts++;
      setStatus("Шаг 2/4: автоматически просматриваю TAR-фрагменты · цикл " + attempts + "/4…");
      const loaded = await loadSamples();
      const picked = autoPick(Math.min(12, MAX_SELECTED - state.selected.size));
      if (!loaded && !picked) log("В цикле " + attempts + " не найдено подходящих изображений; проверю следующий набор TAR.");
      if (state.selected.size >= MAX_SELECTED) break;
    }
    if (state.selected.size < 5) throw new Error("Не удалось автоматически набрать минимум 5 подходящих изображений. Попробуй ещё раз или проверь доступность датасета.");

    setStatus("Шаг 3/4: проверяю лицензирование, размеры, SHA-256 и train-only манифест…");
    await validateSelection();

    const githubTokenValue = $("githubToken").value;
    if (githubTokenValue.trim()) {
      const githubToken = state.normalizeGitHubToken(githubTokenValue);
      setStatus("Шаг 4/5: отправляю train-изображения и manifest в GitHub…");
      const uploaded = await state.publishTrainingData({
        repository: "brawlstarsssss4567-crypto/pulse-hud",
        branch: $("githubBranch").value.trim(),
        token: githubToken,
        manifest: state.manifest,
        samples: Array.from(state.selected.values()),
        onProgress: (done, total, name) => setStatus("Шаг 4/5: GitHub " + done + "/" + total + " · " + name)
      });
      setStatus("Шаг 5/5: сохраняю журнал эксперимента в GitHub…");
      const pushed = await state.publisher({
        repository: "brawlstarsssss4567-crypto/pulse-hud",
        branch: $("githubBranch").value.trim(),
        token: githubToken,
        manifest: state.manifest
      });
      $("githubStatus").textContent = "Данные и отчёт опубликованы · " + uploaded.root + " · commit " + pushed.commitSha.slice(0, 7);
      $("publishDataStatus").className = "status good";
      $("publishDataStatus").textContent = "GitHub получил " + uploaded.imageCount + " изображений, manifest, attribution и отчёт.";
      setStatus("Готово: " + state.selected.size + " изображений подготовлены и отправлены в GitHub. TAR-пакет также готов к экспорту.", "good");
      log("GitHub data committed: " + uploaded.root + " (" + pushed.commitSha.slice(0, 7) + ").");
    } else {
      $("githubStatus").textContent = "Пакет готов; для автоматической публикации добавь Fine-grained token с Contents: Read and write.";
      setStatus("Готово: автоматически выбраны и проверены " + state.selected.size + " изображений. TAR-пакет готов; GitHub-пропуск — токен ещё не добавлен.", "warn");
    }
  } catch (error) {
    setStatus(error.message || "Автоматический запуск завершился ошибкой.", "bad");
    $("githubStatus").textContent = "GitHub: " + (error.message || "публикация не выполнена");
    log("Автозапуск остановлен: " + (error.message || String(error)));
  } finally {
    $("connectBtn").disabled = false;
    button.disabled = currentTrack() !== "vision_sr" || state.loading;
  }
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
async function autoLoadOnPageOpen() {
  if (state.autoLoadStarted || currentTrack() !== "vision_sr") return;
  state.autoLoadStarted = true;
  state.autoLoading = true;
  $("autoRunBtn").disabled = true;
  if ($("publishDataBtn")) $("publishDataBtn").disabled = true;
  setProgress(3, "Автоматически подключаю источник данных…");
  setStatus("Автозагрузка: подключаю Hugging Face и фиксирую ревизию датасета…");
  log("Автозагрузка датасета началась при открытии страницы.");
  try {
    const connected = state.connected || await connectDataset();
    if (!connected) return;
    if (!state.currentRows.length) {
      setStatus("Автозагрузка: получаю первую порцию изображений из Hugging Face…");
      const loaded = await loadSamples();
      if (!loaded) { setStatus("Датасет подключён, но первая выборка не получена. Нажми «Загрузить ещё» для повтора.", "warn"); return; }
    }
    if (!state.selected.size) autoPick(Math.min(12, state.currentRows.length, MAX_SELECTED));
    if (state.selected.size >= 5) {
      setStatus("Автозагрузка: проверяю изображения и создаю manifest…");
      await validateSelection();
      setStatus("Данные автоматически загружены и подготовлены. Для отправки набора нажми отдельную кнопку GitHub.", "good");
      log("Автозагрузка завершена: " + state.currentRows.length + " изображений просмотрено, " + state.selected.size + " выбрано.");
    } else { setStatus("Изображения загружены, но для подготовки нужно минимум 5 подходящих файлов.", "warn"); }
  } catch (error) {
    setStatus("Автозагрузка не завершилась: " + (error.message || String(error)) + ". Можно повторить вручную.", "warn");
    log("Автозагрузка: " + (error.message || String(error)));
  } finally {
    state.autoLoading = false;
    $("autoRunBtn").disabled = currentTrack() !== "vision_sr" || state.loading;
    if ($("publishDataBtn")) $("publishDataBtn").disabled = !state.validated || currentTrack() !== "vision_sr";
  }
}
async function boot() {
  try {
    const module = await import("./pulse-webdataset-loader.mjs");
    state.loader = new module.PulseWebDatasetLoader();
    state.loader.formatError = module.formatHubError;
    const publisher = await import("./pulse-github-publisher.mjs");
    state.publisher = publisher.publishExperimentReport;
    state.publishTrainingData = publisher.publishTrainingData;
    state.normalizeGitHubToken = publisher.normalizeGitHubToken;
  } catch (error) {
    setConnection(false, "HUB SDK НЕ ЗАГРУЖЕН");
    setStatus("Не удалось загрузить официальный Hugging Face SDK из CDN. Проверь соединение и разрешение cdn.jsdelivr.net: " + error.message, "bad");
    log("Ошибка загрузки SDK: " + error.message);
    $("connectBtn").disabled = true;
    return;
  }
  $("connectBtn").addEventListener("click", connectDataset);
  $("autoRunBtn").addEventListener("click", runAutomatic);
  $("publishDataBtn").addEventListener("click", publishPreparedDataToGitHub);
  $("clearGithubTokenBtn").addEventListener("click", () => {
    $("githubToken").value = "";
    $("githubStatus").textContent = "GitHub token очищен из памяти страницы.";
  });
  $("uploadFilesBtn").addEventListener("click", () => $("githubFilesInput").click());
  $("uploadFolderBtn").addEventListener("click", () => $("githubFolderInput").click());
  const onGitHubFilesSelected = event => {
    const files = Array.from(event.target.files || []);
    event.target.value = "";
    if (files.length) uploadSelectedFiles(files);
  };
  $("githubFilesInput").addEventListener("change", onGitHubFilesSelected);
  $("githubFolderInput").addEventListener("change", onGitHubFilesSelected);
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
  log("PULSE Recursive Learning v4 online. Three model tracks; Vision/SR browser data path ready.");
  void autoLoadOnPageOpen();
}
boot();
