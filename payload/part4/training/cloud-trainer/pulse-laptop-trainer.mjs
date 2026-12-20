import { publishLaptopBatch, normalizeGitHubToken } from "./pulse-laptop-github-publisher.mjs";
import { mountHuggingFaceIntake } from "./pulse-huggingface-intake.mjs";

const REPOSITORY = "brawlstarsssss4567-crypto/pulse-hud";
const BRANCH = "pulse-black-hole-foundation";
const ALLOWED = new Set(["png", "jpg", "jpeg", "webp", "bmp"]);
const $ = id => document.getElementById(id);

const state = {
  files: [],
  hashes: new Set(),
  totalBytes: 0,
  duplicates: 0,
  busy: false,
  automationBusy: false,
  platform: "desktop"
};

function detectDesktop() {
  const ua = navigator.userAgent || "";
  const platform = (navigator.userAgentData && navigator.userAgentData.platform) || navigator.platform || ua;
  const mobile = (navigator.userAgentData && navigator.userAgentData.mobile === true) ||
    /Android|iPhone|iPad|iPod|Mobile|Tablet|Windows Phone/i.test(ua) ||
    (/Macintosh/i.test(ua) && navigator.maxTouchPoints > 1);
  const desktop = /Windows|Win32|Macintosh|MacIntel|Linux|X11|CrOS|Chrome OS/i.test(platform + " " + ua);
  return { ok: !mobile && desktop, mobile, platform: String(platform).slice(0, 80), userAgent: ua };
}

const DEVICE_INFO = detectDesktop();
const MOBILE_MODE = !DEVICE_INFO.ok;
const MAX_FILES = MOBILE_MODE ? 8 : 32;
const MAX_FILE_BYTES = 8 * 1024 * 1024;
const MAX_TOTAL_BYTES = MOBILE_MODE ? 16 * 1024 * 1024 : 48 * 1024 * 1024;
const VALIDATION_CONCURRENCY = MOBILE_MODE ? 1 : 3;
const MAX_PIXELS = 40_000_000;

function browserName(ua) {
  if (/Edg\//.test(ua)) return "Edge";
  if (/YaBrowser\//.test(ua)) return "Yandex Browser";
  if (/Chrome\//.test(ua)) return "Chrome";
  if (/Firefox\//.test(ua)) return "Firefox";
  if (/Safari\//.test(ua)) return "Safari";
  return "desktop browser";
}

function setStatus(id, message, kind) {
  const element = $(id);
  element.textContent = message;
  element.className = "status" + (kind ? " " + kind : "");
}

function formatBytes(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / 1024 / 1024).toFixed(2) + " MB";
}

function setProgress(done, total, label) {
  const percent = total ? Math.min(100, Math.round(done / total * 100)) : 0;
  $("progressBar").style.width = percent + "%";
  $("progressPercent").textContent = percent + "%";
  $("progressText").textContent = label || (done + " / " + total);
}

function updateButtons() {
  const locked = state.busy || state.automationBusy;
  $("publishBtn").disabled = locked || state.files.length === 0 || !$("githubToken").value.trim();
  $("clearQueueBtn").disabled = locked || state.files.length === 0;
  $("pickFilesBtn").disabled = locked;
  $("pickFolderBtn").disabled = locked || MOBILE_MODE;
  $("githubToken").disabled = locked;
  $("clearTokenBtn").disabled = locked;
}

function clearFiles() {
  for (const item of state.files) URL.revokeObjectURL(item.previewUrl);
  state.files = [];
  state.hashes.clear();
  state.totalBytes = 0;
  state.duplicates = 0;
  renderFiles();
}

function renderFiles() {
  const list = $("fileList");
  list.replaceChildren();
  if (!state.files.length) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "Выбери изображения или перетащи их в эту область.";
    list.appendChild(empty);
  }
  for (const item of state.files) {
    const row = document.createElement("div");
    row.className = "file-row";
    const image = document.createElement("img");
    image.className = "thumb";
    image.alt = "";
    image.loading = "lazy";
    image.decoding = "async";
    image.width = 45;
    image.height = 45;
    image.src = item.previewUrl;
    const info = document.createElement("div");
    info.className = "file-info";
    const name = document.createElement("div");
    name.className = "file-name";
    name.textContent = item.file.name;
    const meta = document.createElement("div");
    meta.className = "file-meta";
    meta.textContent = item.width + " × " + item.height + " · " + formatBytes(item.file.size);
    info.append(name, meta);
    const remove = document.createElement("button");
    remove.className = "remove";
    remove.type = "button";
    remove.textContent = "×";
    remove.title = "Удалить файл из партии";
    remove.setAttribute("aria-label", "Удалить " + item.file.name);
    remove.addEventListener("click", () => {
      if (state.busy) return;
      state.files = state.files.filter(entry => entry !== item);
      state.hashes.delete(item.sha256);
      state.totalBytes -= item.file.size;
      URL.revokeObjectURL(item.previewUrl);
      renderFiles();
    });
    row.append(image, info, remove);
    list.appendChild(row);
  }
  $("fileCount").textContent = String(state.files.length);
  $("totalSize").textContent = formatBytes(state.totalBytes);
  $("duplicateCount").textContent = String(state.duplicates);
  $("queueLabel").textContent = state.files.length ? (state.files.length + " / " + MAX_FILES + " готово") : "Пока пусто";
  updateButtons();
}

function cleanSegment(value) {
  return String(value || "folder")
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^A-Za-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 70) || "folder";
}

function makeRepositoryPath(file, sha256) {
  const raw = String(file.webkitRelativePath || file.name || "image").replace(/\\/g, "/");
  let parts = raw.split("/").filter(Boolean);
  if (parts.length > 1) parts.shift();
  if (!parts.length) parts = [file.name || "image"];
  const fileName = parts.pop();
  const dot = fileName.lastIndexOf(".");
  const extension = dot > -1 ? fileName.slice(dot + 1).toLowerCase() : "";
  const stem = dot > 0 ? fileName.slice(0, dot) : fileName;
  const folders = parts.slice(0, 10).map(cleanSegment);
  const outputName = sha256.slice(0, 10) + "-" + cleanSegment(stem) + "." + extension;
  return "images/" + folders.concat(outputName).join("/");
}

async function inspectFileOnMain(file) {
  const extension = String(file.name || "").split(".").pop().toLowerCase();
  if (!ALLOWED.has(extension)) throw new Error("Формат не поддерживается: " + file.name);
  if (file.size <= 0) throw new Error("Файл пустой: " + file.name);
  if (file.size > MAX_FILE_BYTES) throw new Error("Файл больше 8 MiB: " + file.name);

  let bitmap;
  let width;
  let height;
  try {
    bitmap = await createImageBitmap(file);
    width = bitmap.width;
    height = bitmap.height;
  } catch (_) {
    throw new Error("Изображение повреждено или не читается: " + file.name);
  } finally {
    if (bitmap && typeof bitmap.close === "function") bitmap.close();
  }
  if (width < 128 || height < 128) throw new Error("Слишком маленькое изображение (минимум 128×128): " + file.name);
  if (width > 16384 || height > 16384 || width * height > MAX_PIXELS) {
    throw new Error("Слишком большое разрешение (максимум 40 Мп): " + file.name);
  }
  if (!crypto.subtle || typeof crypto.subtle.digest !== "function") {
    throw new Error("Для проверки SHA-256 нужен современный браузер с HTTPS.");
  }

  const bytes = await file.arrayBuffer();
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const sha256 = Array.from(new Uint8Array(digest), value => value.toString(16).padStart(2, "0")).join("");
  return { file, width, height, sha256, path: makeRepositoryPath(file, sha256) };
}

const WORKER_UNAVAILABLE = "PULSE_WORKER_UNAVAILABLE";
class ImageValidationPool {
  constructor(size) {
    this.queue = [];
    this.workers = [];
    this.nextId = 0;
    this.failed = typeof Worker !== "function";
    if (this.failed) return;
    try {
      for (let index = 0; index < size; index += 1) {
        const worker = new Worker(new URL("./pulse-file-worker.mjs", import.meta.url), {
          type: "module",
          name: "PULSE image validator " + (index + 1)
        });
        const slot = { worker, busy: null };
        worker.addEventListener("message", event => this.handleMessage(slot, event.data));
        worker.addEventListener("error", () => this.disable());
        worker.addEventListener("messageerror", () => this.disable());
        this.workers.push(slot);
      }
    } catch (_) {
      this.disable();
    }
  }

  validate(file) {
    if (this.failed || !this.workers.length) return inspectFileOnMain(file);
    return new Promise((resolve, reject) => {
      this.queue.push({ id: ++this.nextId, file, resolve, reject });
      this.pump();
    }).catch(error => {
      if (error && error.code === WORKER_UNAVAILABLE) return inspectFileOnMain(file);
      throw error;
    });
  }

  pump() {
    if (this.failed) return;
    for (const slot of this.workers) {
      if (slot.busy || !this.queue.length) continue;
      const task = this.queue.shift();
      slot.busy = task;
      try {
        slot.worker.postMessage({ id: task.id, file: task.file });
      } catch (_) {
        this.disable();
        return;
      }
    }
  }

  handleMessage(slot, data) {
    const task = slot.busy;
    if (!task || !data || data.id !== task.id) return;
    slot.busy = null;
    if (data.fallback) {
      const error = new Error("Фоновый декодер не поддерживается этим браузером.");
      error.code = WORKER_UNAVAILABLE;
      task.reject(error);
    } else if (data.ok && Number.isInteger(data.width) && Number.isInteger(data.height) &&
        /^[a-f0-9]{64}$/i.test(String(data.sha256 || ""))) {
      task.resolve({
        file: task.file,
        width: data.width,
        height: data.height,
        sha256: data.sha256.toLowerCase(),
        path: makeRepositoryPath(task.file, data.sha256)
      });
    } else {
      task.reject(new Error(data && data.error ? data.error : "Worker не вернул результат проверки."));
    }
    this.pump();
  }

  disable() {
    if (this.failed) return;
    this.failed = true;
    const unavailable = () => {
      const error = new Error("Фоновый поток проверки недоступен.");
      error.code = WORKER_UNAVAILABLE;
      return error;
    };
    for (const slot of this.workers) {
      if (slot.busy) slot.busy.reject(unavailable());
      slot.busy = null;
      slot.worker.terminate();
    }
    this.workers = [];
    for (const task of this.queue.splice(0)) task.reject(unavailable());
  }
}

const imageValidationPool = new ImageValidationPool(VALIDATION_CONCURRENCY);

function inspectCandidate(file) {
  const prepared = file && file.pulsePrepared;
  if (prepared && Number.isInteger(prepared.width) && Number.isInteger(prepared.height) &&
      prepared.width >= 128 && prepared.height >= 128 &&
      prepared.width <= 16384 && prepared.height <= 16384 &&
      prepared.width * prepared.height <= MAX_PIXELS &&
      /^[a-f0-9]{64}$/i.test(String(prepared.sha256 || ""))) {
    return Promise.resolve({
      file,
      width: prepared.width,
      height: prepared.height,
      sha256: prepared.sha256.toLowerCase(),
      path: makeRepositoryPath(file, prepared.sha256)
    });
  }
  return imageValidationPool.validate(file);
}

async function addFiles(fileList, sourceProvider = { provider: "local", intake: "user_selected_local_files" }) {
  if (state.busy) return 0;
  const incoming = Array.from(fileList || []);
  if (!incoming.length) return 0;

  state.busy = true;
  updateButtons();
  let accepted = 0;
  let skipped = 0;
  const issues = [];
  const candidates = [];
  let reservedBytes = state.totalBytes;
  const remainingSlots = MAX_FILES - state.files.length;

  for (const file of incoming) {
    if (candidates.length >= remainingSlots) {
      if (issues.length < 5) issues.push("Достигнут лимит в " + MAX_FILES + " файлов для этого устройства.");
      skipped += 1;
      continue;
    }
    const extension = String(file.name || "").split(".").pop().toLowerCase();
    if (!ALLOWED.has(extension) || file.size <= 0 || file.size > MAX_FILE_BYTES) {
      skipped += 1;
      if (issues.length < 5) issues.push(!ALLOWED.has(extension)
        ? "Формат не поддерживается: " + file.name
        : file.size <= 0 ? "Файл пустой: " + file.name : "Файл больше 8 MiB: " + file.name);
      continue;
    }
    if (reservedBytes + file.size > MAX_TOTAL_BYTES) {
      skipped += 1;
      if (issues.length < 5) issues.push("Партия превысит лимит " + formatBytes(MAX_TOTAL_BYTES) + ": " + file.name);
      continue;
    }
    candidates.push(file);
    reservedBytes += file.size;
  }

  setStatus("scanStatus", candidates.length
    ? "Проверяю изображения параллельно: 0 / " + candidates.length + "…"
    : "Нет файлов, подходящих под ограничения этого устройства.", candidates.length ? "" : "warn");

  try {
    const inspected = new Array(candidates.length);
    let cursor = 0;
    let completed = 0;
    const worker = async () => {
      while (cursor < candidates.length) {
        const index = cursor++;
        try {
          inspected[index] = await inspectCandidate(candidates[index]);
        } catch (error) {
          inspected[index] = { error: error && error.message ? error.message : "Не удалось проверить файл." };
        }
        completed += 1;
        setStatus("scanStatus", "Проверка изображений: " + completed + " / " + candidates.length + "…");
      }
    };
    const workerCount = Math.min(VALIDATION_CONCURRENCY, candidates.length);
    await Promise.all(Array.from({ length: workerCount }, () => worker()));

    for (let index = 0; index < inspected.length; index += 1) {
      const item = inspected[index];
      if (!item || item.error) {
        skipped += 1;
        if (issues.length < 5) issues.push(item && item.error ? item.error : "Не удалось проверить файл.");
        continue;
      }
      if (state.hashes.has(item.sha256)) {
        state.duplicates += 1;
        skipped += 1;
        continue;
      }
      item.source = typeof sourceProvider === "function" ? sourceProvider(item.file) : sourceProvider;
      item.previewUrl = URL.createObjectURL(item.file);
      state.files.push(item);
      state.hashes.add(item.sha256);
      state.totalBytes += item.file.size;
      accepted += 1;
    }

    if (accepted) {
      setStatus("scanStatus", "Готово: добавлено " + accepted + ", пропущено " + skipped +
        ". SHA-256 и размеры проверены.", issues.length ? "warn" : "good");
    } else if (skipped) {
      setStatus("scanStatus", "Новых подходящих изображений нет. " +
        (issues[0] || "Повторяющиеся изображения пропущены автоматически."), "warn");
    }
    if (issues.length) {
      setStatus("scanStatus", "Добавлено " + accepted + ", пропущено " + skipped + ". " + issues.join(" "), accepted ? "warn" : "error");
    }
  } finally {
    state.busy = false;
    renderFiles();
  }
  return accepted;
}

function clearToken() {
  $("githubToken").value = "";
  updateButtons();
  setStatus("publishStatus", "Токен очищен из памяти страницы.");
}

async function publish() {
  if (state.busy || !state.files.length) return false;
  const token = $("githubToken").value;
  state.busy = true;
  $("resultBox").classList.add("hidden");
  updateButtons();
  setProgress(0, 1, "Подготовка");
  setStatus("publishStatus", "Проверяю токен и готовлю один атомарный commit…");
  try {
    const info = detectDesktop();
    const result = await publishLaptopBatch({
      repository: REPOSITORY,
      branch: BRANCH,
      token,
      uploadConcurrency: MOBILE_MODE ? 2 : 4,
      files: state.files.map(item => ({
        file: item.file,
        path: item.path,
        sha256: item.sha256,
        width: item.width,
        height: item.height,
        source: item.source || { provider: "local", intake: "user_selected_local_files" }
      })),
      source: {
        intake: state.files.every(item => item.source && item.source.provider === "huggingface") ? "huggingface_hub_dataset" : "desktop_browser_queue",
        provider: state.files.every(item => item.source && item.source.provider === "huggingface") ? "huggingface" : state.files.some(item => item.source && item.source.provider === "huggingface") ? "mixed" : "local",
        platform: state.platform,
        browser: browserName(info.userAgent)
      },
      onProgress: (done, steps, label, details = {}) => {
        const transferred = Number(details.bytesUploaded) || 0;
        const totalBytes = Number(details.totalBytes) || state.totalBytes;
        setProgress(transferred, totalBytes, "Отправлено: " + formatBytes(transferred) + " / " + formatBytes(totalBytes));
        setStatus("publishStatus",
          "GitHub получает изображения: " + formatBytes(transferred) + " из " +
          formatBytes(totalBytes) + " · " + done + " / " + steps + " шагов.");
      }
    });
    setProgress(1, 1, "Загрузка завершена");
    setStatus("publishStatus", "Готово. Создан один commit; попыток обновления ветки: " + result.attempts + ".", "good");
    const box = $("resultBox");
    box.replaceChildren();
    const strong = document.createElement("strong");
    strong.textContent = "Набор успешно опубликован";
    const details = document.createElement("div");
    details.textContent = result.imageCount + " изображений · " + formatBytes(result.totalBytes) + " · commit " + result.commitSha.slice(0, 8);
    const link = document.createElement("a");
    link.href = result.url;
    link.target = "_blank";
    link.rel = "noopener";
    link.textContent = "Открыть папку набора в GitHub ↗";
    box.append(strong, details, link);
    box.classList.remove("hidden");
    const sourceKinds = new Set(state.files.map(item => item.source && item.source.provider || "local"));
    const sourceLabel = sourceKinds.size === 1 && sourceKinds.has("huggingface") ? "Hugging Face" :
      sourceKinds.size > 1 ? "Смешанный набор" : "Локальные файлы";
    window.dispatchEvent(new CustomEvent("pulse:batch-published", { detail: {
      imageCount: result.imageCount, totalBytes: result.totalBytes,
      commitSha: result.commitSha, url: result.url, source: sourceLabel
    }}));
    clearFiles();
    return { success: true, imageCount: result.imageCount, commitSha: result.commitSha, url: result.url };
  } catch (error) {
    setStatus("publishStatus", error && error.message ? error.message : "Не удалось опубликовать данные.", "error");
    return false;
  } finally {
    state.busy = false;
    updateButtons();
  }
}

function initialize() {
  const device = DEVICE_INFO;
  state.platform = device.platform;
  if (!device.ok) {
    $("deviceNotice").classList.remove("hidden");
    $("deviceNoticeTitle").textContent = device.mobile ? "Мобильный режим включён" : "Включён компактный режим";
    $("deviceNoticeText").textContent = "Автосбор из Hugging Face и отправка в GitHub доступны. Для стабильной работы партия ограничена " +
      MAX_FILES + " файлами и " + formatBytes(MAX_TOTAL_BYTES) + ". Выбор целой папки доступен на компьютере.";
    $("deviceBadge").textContent = device.mobile ? "МОБИЛЬНЫЙ РЕЖИМ" : "КОМПАКТНЫЙ РЕЖИМ";
    $("deviceDot").classList.add("good");
    $("pickFolderBtn").classList.add("hidden");
    $("fileCountLimitLabel").textContent = "до " + MAX_FILES + " файлов за раз";
  } else {
    $("deviceBadge").textContent = "DESKTOP / LAPTOP";
    $("deviceDot").classList.add("good");
  }

  $("pickFilesBtn").addEventListener("click", () => $("fileInput").click());
  $("pickFolderBtn").addEventListener("click", () => $("folderInput").click());
  $("fileInput").addEventListener("change", event => {
    addFiles(event.target.files);
    event.target.value = "";
  });
  $("folderInput").addEventListener("change", event => {
    addFiles(event.target.files);
    event.target.value = "";
  });
  const hfBatchSelect = $("hfBatchSize");
  for (const option of hfBatchSelect.options) {
    if (Number(option.value) > MAX_FILES) option.disabled = true;
  }
  if (Number(hfBatchSelect.value) > MAX_FILES) hfBatchSelect.value = String(MAX_FILES);

  mountHuggingFaceIntake({
    maxParallelShards: MOBILE_MODE ? 1 : 3,
    addFiles: (files, sourceProvider) => addFiles(files, sourceProvider),
    publishBatch: () => publish(),
    validatePublisher: () => normalizeGitHubToken($("githubToken").value),
    pendingCount: () => state.files.length,
    onRunState: active => {
      state.automationBusy = Boolean(active);
      updateButtons();
    }
  });

  $("githubToken").addEventListener("input", updateButtons);
  $("clearTokenBtn").addEventListener("click", clearToken);
  $("clearQueueBtn").addEventListener("click", clearFiles);
  $("publishBtn").addEventListener("click", publish);

  const dropZone = $("dropZone");
  dropZone.addEventListener("dragover", event => {
    event.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", event => {
    event.preventDefault();
    dropZone.classList.remove("dragover");
    if (!state.automationBusy) addFiles(event.dataTransfer && event.dataTransfer.files);
  });

  window.addEventListener("beforeunload", () => {
    for (const item of state.files) URL.revokeObjectURL(item.previewUrl);
  });
  setStatus("scanStatus", MOBILE_MODE ? "Компактный режим: выбери отдельные изображения или запусти сбор из Hugging Face." : "Компьютерный режим: выбери изображения или папку с ноутбука.", "good");
  updateButtons();
}

initialize();