import { publishLaptopBatch, normalizeGitHubToken } from "./pulse-laptop-github-publisher.mjs";
import { mountHuggingFaceIntake } from "./pulse-huggingface-intake.mjs";

const REPOSITORY = "brawlstarsssss4567-crypto/pulse-hud";
const BRANCH = "pulse-black-hole-foundation";
const MAX_FILES = 32;
const MAX_FILE_BYTES = 8 * 1024 * 1024;
const MAX_TOTAL_BYTES = 48 * 1024 * 1024;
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
  return { ok: !mobile && desktop, platform: String(platform).slice(0, 80), userAgent: ua };
}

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
  $("pickFolderBtn").disabled = locked;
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

async function inspectFile(file) {
  const extension = String(file.name || "").split(".").pop().toLowerCase();
  if (!ALLOWED.has(extension)) throw new Error("Формат не поддерживается: " + file.name);
  if (file.size <= 0) throw new Error("Файл пустой: " + file.name);
  if (file.size > MAX_FILE_BYTES) throw new Error("Файл больше 8 MiB: " + file.name);
  if (state.totalBytes + file.size > MAX_TOTAL_BYTES) throw new Error("Партия превысит 48 MiB: " + file.name);
  if (state.files.length >= MAX_FILES) throw new Error("В партии максимум 32 изображения.");

  let bitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch (_) {
    throw new Error("Изображение повреждено или не читается: " + file.name);
  }
  const width = bitmap.width;
  const height = bitmap.height;
  bitmap.close();
  if (width < 128 || height < 128) throw new Error("Слишком маленькое изображение (минимум 128×128): " + file.name);
  if (width > 16384 || height > 16384) throw new Error("Слишком большое разрешение: " + file.name);
  if (!crypto.subtle || typeof crypto.subtle.digest !== "function") {
    throw new Error("Для проверки SHA-256 нужен современный браузер с HTTPS.");
  }

  const bytes = await file.arrayBuffer();
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const sha256 = Array.from(new Uint8Array(digest), value => value.toString(16).padStart(2, "0")).join("");
  if (state.hashes.has(sha256)) {
    state.duplicates++;
    return null;
  }
  return {
    file,
    width,
    height,
    sha256,
    path: makeRepositoryPath(file, sha256),
    previewUrl: URL.createObjectURL(file)
  };
}

async function addFiles(fileList, sourceProvider = { provider: "local", intake: "user_selected_local_files" }) {
  if (state.busy) return;
  const files = Array.from(fileList || []);
  if (!files.length) return;
  state.busy = true;
  updateButtons();
  let accepted = 0;
  let skipped = 0;
  const issues = [];
  setStatus("scanStatus", "Проверяю изображения и считаю SHA-256…");
  try {
    for (const file of files) {
      if (state.files.length >= MAX_FILES) {
        issues.push("Достигнут лимит в 32 файла.");
        break;
      }
      try {
        const item = await inspectFile(file);
        if (!item) {
          skipped++;
          continue;
        }
        item.source = typeof sourceProvider === "function" ? sourceProvider(file) : sourceProvider;
        state.files.push(item);
        state.hashes.add(item.sha256);
        state.totalBytes += file.size;
        accepted++;
        renderFiles();
      } catch (error) {
        skipped++;
        if (issues.length < 5) issues.push(error.message);
      }
    }
    if (accepted) {
      setStatus("scanStatus", "Готово: добавлено " + accepted + ", пропущено " + skipped + ". Набор проверен локально.", "good");
    } else if (skipped) {
      setStatus("scanStatus", "Подходящих новых изображений нет. " + (issues[0] || "Повторяющиеся изображения пропущены автоматически."), "warn");
    }
    if (issues.length) setStatus("scanStatus", "Добавлено " + accepted + ", пропущено " + skipped + ". " + issues.join(" "), accepted ? "warn" : "error");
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
      onProgress: (done, total, label) => {
        setProgress(done, total, "Отправляю: " + label);
        setStatus("publishStatus", "GitHub получает данные. " + done + " из " + total + " объектов.");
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
  const device = detectDesktop();
  const ua = navigator.userAgent || "";
  state.platform = device.platform;
  if (!device.ok) {
    $("appRoot").classList.add("hidden");
    $("deviceBlocked").classList.remove("hidden");
    $("deviceBadge").textContent = "НУЖЕН НОУТБУК";
    $("deviceDot").classList.add("bad");
    return;
  }
  $("deviceBadge").textContent = "DESKTOP / LAPTOP";
  $("deviceDot").classList.add("good");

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
  mountHuggingFaceIntake({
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
  setStatus("scanStatus", "Настольный браузер подтверждён. Выбери изображения или папку с ноутбука.", "good");
  updateButtons();
}

initialize();