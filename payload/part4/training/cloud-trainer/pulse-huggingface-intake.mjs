import { PulseWebDatasetLoader, formatHubError } from "./pulse-webdataset-loader.mjs";

const MAX_IMPORT = 32;
const MAX_UPLOAD_RETRIES = 3;
const DEFAULT_INTERVAL_MS = 1200;
const $ = id => document.getElementById(id);

function setStatus(message, kind = "") {
  const node = $("hfStatus");
  node.textContent = message;
  node.className = "status" + (kind ? " " + kind : "");
}
function setProgress(done, total, label) {
  const percent = total ? Math.min(100, Math.round(done / total * 100)) : 0;
  $("hfProgressBar").style.width = percent + "%";
  $("hfProgressPercent").textContent = percent + "%";
  $("hfProgressText").textContent = label;
}
function validateDatasetId(value) {
  const id = String(value || "").trim();
  if (!/^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(id)) {
    throw new Error("ID датасета должен быть в формате owner/dataset-name.");
  }
  return id;
}
function extensionOf(path) {
  const match = /\.([a-z0-9]+)$/i.exec(String(path || ""));
  const ext = match ? match[1].toLowerCase() : "";
  if (!["png", "jpg", "jpeg", "webp", "bmp"].includes(ext)) {
    throw new Error("Формат файла из Hugging Face не поддерживается: " + String(path || ""));
  }
  return ext;
}
function sourceForSample(sample, dataset, revision, license) {
  return {
    provider: "huggingface",
    intake: "huggingface_hub_dataset",
    dataset,
    revision,
    license,
    shard: String(sample.shardPath || "").slice(0, 300),
    member: String(sample.memberPath || "").slice(0, 300)
  };
}
async function toUploadFile(sample, dataset, revision, license) {
  if (!(sample.blob instanceof Blob) || sample.blob.size <= 0) {
    throw new Error("Hugging Face вернул пустое изображение.");
  }
  if (sample.blob.size > 8 * 1024 * 1024) {
    throw new Error("Изображение превышает лимит 8 MiB.");
  }
  let bitmap;
  try {
    bitmap = await createImageBitmap(sample.blob);
  } catch (_) {
    throw new Error("Не удалось декодировать изображение " + (sample.name || sample.memberPath || ""));
  }
  const width = bitmap.width;
  const height = bitmap.height;
  bitmap.close();
  if (width < 128 || height < 128) {
    throw new Error("Изображение меньше минимального размера 128×128.");
  }
  if (width > 16384 || height > 16384) {
    throw new Error("Разрешение изображения превышает 16 384 px.");
  }
  const ext = extensionOf(sample.memberPath || sample.name);
  const digest = String(sample.sha256 || "").toLowerCase();
  if (!/^[a-f0-9]{64}$/.test(digest)) {
    throw new Error("Для изображения не удалось получить SHA-256.");
  }
  const name = "hf-" + digest.slice(0, 16) + "." + ext;
  const mime = sample.mime || sample.blob.type || "image/" + (ext === "jpg" ? "jpeg" : ext);
  const file = new File([sample.blob], name, { type: mime, lastModified: Date.now() });
  file.pulseSource = sourceForSample(sample, dataset, revision, license);
  file.pulsePrepared = { width, height, sha256: digest };
  return file;
}
function abortError() {
  return new DOMException("Операция остановлена пользователем.", "AbortError");
}
function wait(ms, signal) {
  if (!ms) return Promise.resolve();
  return new Promise(resolve => {
    if (signal && signal.aborted) return resolve();
    const timer = setTimeout(done, ms);
    function done() {
      clearTimeout(timer);
      if (signal) signal.removeEventListener("abort", done);
      resolve();
    }
    if (signal) signal.addEventListener("abort", done, { once: true });
  });
}
function remainingShards(loader) {
  const used = loader.usedShards || new Set();
  return (loader.files || []).filter(file => !used.has(file.path)).length;
}

export async function runContinuousHuggingFaceIntake({
  loader,
  batchSize = 24,
  addFiles,
  publishBatch,
  signal,
  seenHashes = new Set(),
  prepareSample = toUploadFile,
  onStatus = () => {},
  onProgress = () => {},
  onBatchPublished = () => {},
  waitImpl = wait,
  intervalMs = DEFAULT_INTERVAL_MS,
  maxUploadRetries = MAX_UPLOAD_RETRIES,
  maxNetworkRetries = 3
} = {}) {
  if (!loader || typeof loader.sample !== "function" || !Array.isArray(loader.files)) {
    throw new TypeError("Hugging Face loader не подключён.");
  }
  if (String(loader.license || "").toLowerCase() !== "cc0-1.0") {
    throw new Error("Автоматическая публикация разрешена только для датасета с лицензией CC0-1.0.");
  }
  if (typeof addFiles !== "function" || typeof publishBatch !== "function") {
    throw new TypeError("Не настроена автоматическая публикация GitHub.");
  }

  const limit = Math.max(1, Math.min(MAX_IMPORT, Number(batchSize) || 24));
  const stats = { imagesPublished: 0, batchesPublished: 0, duplicates: 0, rejected: 0, networkRetries: 0 };
  let pendingImages = 0;
  let networkFailures = 0;

  async function commitPending() {
    if (!pendingImages) return;
    const batchSizeNow = pendingImages;
    let publication = false;
    for (let attempt = 1; attempt <= maxUploadRetries; attempt++) {
      onStatus("Партия подготовлена: " + batchSizeNow + " изображений. Автоматически отправляю в GitHub · попытка " +
        attempt + "/" + maxUploadRetries + ".");
      publication = await publishBatch();
      if (publication) break;
      if (attempt < maxUploadRetries && !(signal && signal.aborted)) {
        await waitImpl(Math.min(10000, 1500 * attempt), signal);
      }
    }
    if (!publication && signal && signal.aborted) throw abortError();
    if (!publication) {
      throw new Error("GitHub не подтвердил публикацию партии. Файлы оставлены в очереди; нажми запуск повторно после проверки токена и доступа.");
    }
    const publishedCount = Number(publication.imageCount) || batchSizeNow;
    stats.imagesPublished += publishedCount;
    stats.batchesPublished++;
    pendingImages = 0;
    onBatchPublished({ ...stats, imageCount: publishedCount, batchNumber: stats.batchesPublished });
    onProgress({
      stage: "published",
      current: loader.stats.usedShards,
      total: loader.files.length,
      images: stats.imagesPublished
    });
  }

  while (!(signal && signal.aborted)) {
    const leftBefore = remainingShards(loader);
    if (!leftBefore) break;
    const bytesBefore = Number(loader.stats && loader.stats.sessionBytes) || 0;
    let samples;

    try {
      samples = await loader.sample({
        limit: Math.max(1, limit - pendingImages),
        signal,
        onProgress: progress => {
          if (progress.stage === "shard") {
            onStatus("Сканирую TAR-фрагменты " + progress.current + "/" + progress.total +
              " · " + progress.path + " · осталось фрагментов: " + leftBefore +
              " · партия: " + pendingImages + "/" + limit);
          }
          onProgress(progress);
        }
      });
      networkFailures = 0;
    } catch (error) {
      if ((signal && signal.aborted) || error.name === "AbortError") {
        await commitPending();
        break;
      }
      const bytesAfter = Number(loader.stats && loader.stats.sessionBytes) || 0;
      const leftAfter = remainingShards(loader);
      if (!leftAfter) break;

      if (bytesAfter === bytesBefore) {
        networkFailures++;
        stats.networkRetries++;
        if (networkFailures >= maxNetworkRetries) {
          await commitPending();
          throw new Error("Не удаётся получить данные с Hugging Face после нескольких попыток: " + formatHubError(error));
        }
        const pause = Math.min(12000, 1500 * (2 ** (networkFailures - 1)));
        onStatus("Сеть Hugging Face временно недоступна. Повтор через " +
          (pause / 1000).toFixed(1) + " с · попытка " + networkFailures + "/" + maxNetworkRetries + ".");
        await waitImpl(pause, signal);
        continue;
      }

      onStatus("В просмотренных TAR-фрагментах пока нет подходящих изображений. Продолжаю поиск · просмотрено " +
        loader.stats.usedShards + "/" + loader.files.length + ".");
      if (leftAfter === leftBefore) {
        await commitPending();
        throw new Error("Загрузчик не продвинулся по датасету. " + formatHubError(error));
      }
      continue;
    }

    if (signal && signal.aborted) {
      await commitPending();
      break;
    }
    if (!Array.isArray(samples) || !samples.length) {
      continue;
    }

    const files = [];
    const sampleHashes = [];
    for (const sample of samples) {
      if (signal && signal.aborted) break;
      const hash = String(sample.sha256 || "").toLowerCase();
      if (hash && seenHashes.has(hash)) {
        stats.duplicates++;
        continue;
      }
      try {
        const file = await prepareSample(sample, loader.dataset, loader.revision, loader.license);
        if (!file) {
          stats.rejected++;
          continue;
        }
        files.push(file);
        if (hash) sampleHashes.push(hash);
      } catch (_) {
        stats.rejected++;
      }
    }

    if (files.length) {
      const accepted = Number(await addFiles(files, file => file.pulseSource)) || 0;
      if (accepted > 0) {
        pendingImages += accepted;
        for (const hash of sampleHashes) seenHashes.add(hash);
      }
    }

    const shouldPublish = pendingImages >= limit ||
      remainingShards(loader) === 0 ||
      Boolean(signal && signal.aborted);
    if (shouldPublish) {
      await commitPending();
    } else if (pendingImages > 0) {
      onStatus("В общей партии " + pendingImages + "/" + limit +
        " изображений. Продолжаю собирать следующую порцию, затем автоматически отправлю всё в GitHub.");
    }

    if (remainingShards(loader) > 0 && !(signal && signal.aborted)) {
      await waitImpl(intervalMs, signal);
    }
  }

  await commitPending();
  const stopped = Boolean(signal && signal.aborted);
  return {
    ...stats,
    stopped,
    exhausted: !stopped && remainingShards(loader) === 0,
    shardsUsed: Number(loader.stats && loader.stats.usedShards) || 0,
    shardCount: loader.files.length
  };
}

export function mountHuggingFaceIntake({
  addFiles,
  publishBatch,
  validatePublisher,
  onRunState = () => {},
  pendingCount = () => 0,
  maxParallelShards = 3
} = {}) {
  const requiredIds = ["hfDatasetId", "hfToken", "hfStartBtn", "hfStopBtn",
    "hfStatus", "hfMeta", "hfProgressBar", "hfProgressPercent", "hfProgressText", "hfBatchSize"];
  if (requiredIds.some(id => !$(id)) || typeof addFiles !== "function" ||
      typeof publishBatch !== "function" || typeof validatePublisher !== "function") return;

  const state = {
    loader: null,
    dataset: "",
    revision: "",
    license: "",
    busy: false,
    controller: null,
    seenHashes: new Set()
  };

  function updateButtons() {
    $("hfStartBtn").disabled = state.busy;
    $("hfStopBtn").disabled = !state.busy;
    $("hfDatasetId").disabled = state.busy;
    $("hfToken").disabled = state.busy;
    $("hfBatchSize").disabled = state.busy;
  }

  async function connect(signal) {
    const dataset = validateDatasetId($("hfDatasetId").value);
    if (state.loader && state.dataset === dataset &&
        String(state.loader.stats && state.loader.stats.usedShards) !== String(state.loader.files.length)) {
      return state.loader;
    }

    setStatus("Подключаюсь к Hugging Face и фиксирую ревизию датасета…");
    const loader = new PulseWebDatasetLoader({ maxParallelShards });
    const result = await loader.connect({
      dataset,
      token: $("hfToken").value.trim(),
      signal
    });
    state.loader = loader;
    state.dataset = result.dataset;
    state.revision = result.revision;
    state.license = String(result.license || "").toLowerCase();
    if (state.license !== "cc0-1.0") {
      throw new Error("Датасет найден, но лицензия не CC0-1.0. Автоматическая отправка в обучающий репозиторий заблокирована.");
    }
    $("hfMeta").textContent =
      result.dataset + " · revision " + result.revision.slice(0, 12) +
      " · " + result.shardCount + " TAR · CC0-1.0 · " +
      (result.totalBytes / 1024 / 1024).toFixed(1) + " MiB";
    return loader;
  }

  async function start() {
    if (state.busy) return;
    try {
      validateDatasetId($("hfDatasetId").value);
      validatePublisher();
    } catch (error) {
      setStatus(error.message, "error");
      return;
    }

    state.busy = true;
    state.controller = new AbortController();
    onRunState(true);
    updateButtons();
    setProgress(0, 1, "Запуск непрерывного цикла");
    setStatus("Один запуск: подключение → загрузка → проверка → GitHub → следующая партия.");

    try {
      const loader = await connect(state.controller.signal);
      if (state.controller.signal.aborted) throw abortError();
      setStatus("Датасет подключён. Запускаю непрерывную загрузку и автоматическую публикацию каждой партии.", "good");
      if (Number(pendingCount()) > 0) {
        setStatus("Нашёл неопубликованную партию из предыдущей попытки. Сначала безопасно отправляю её в GitHub.");
        const pending = await publishBatch();
        if (!pending) throw new Error("Не удалось отправить предыдущую партию. Исправь доступ GitHub и повтори запуск.");
      }
      const result = await runContinuousHuggingFaceIntake({
        loader,
        batchSize: $("hfBatchSize").value,
        addFiles,
        publishBatch,
        signal: state.controller.signal,
        seenHashes: state.seenHashes,
        onStatus: message => setStatus(message),
        onProgress: progress => {
          if (progress.stage === "published") {
            setProgress(progress.current, progress.total,
              "Опубликовано " + (progress.images || 0) + " изображений · TAR " +
              progress.current + "/" + progress.total);
          } else if (progress.stage === "shard") {
            const total = loader.files.length;
            setProgress(loader.stats.usedShards, total,
              "Просмотрено TAR " + loader.stats.usedShards + "/" + total);
          }
        },
        onBatchPublished: batch => {
          $("hfMeta").textContent = state.dataset + " · " + state.revision.slice(0, 12) +
            " · опубликовано партий: " + batch.batchesPublished +
            " · изображений: " + batch.imagesPublished +
            " · просмотрено TAR: " + loader.stats.usedShards + "/" + loader.files.length;
          setStatus("Партия №" + batch.batchNumber + " отправлена в GitHub. Уже опубликовано " +
            batch.imagesPublished + " изображений. Продолжаю автоматически.", "good");
        }
      });
      if (result.stopped) {
        setStatus("Остановлено. Все начатые операции завершены безопасно. В GitHub отправлено " +
          result.imagesPublished + " изображений за эту сессию.", "warn");
      } else if (result.exhausted) {
        setProgress(result.shardsUsed, result.shardCount, "Датасет просмотрен полностью");
        setStatus("Готово: доступные TAR-фрагменты датасета закончились. Отправлено " +
          result.imagesPublished + " изображений в " + result.batchesPublished +
          " GitHub-коммитах. Дубликатов пропущено: " + result.duplicates + ".", "good");
      }
    } catch (error) {
      if (error.name === "AbortError") {
        setStatus("Остановлено пользователем. Уже начатый GitHub-коммит завершён безопасно.", "warn");
      } else {
        setStatus(error.message || "Автоматический цикл остановлен из-за ошибки.", "error");
      }
    } finally {
      state.busy = false;
      state.controller = null;
      onRunState(false);
      updateButtons();
    }
  }

  $("hfStartBtn").addEventListener("click", start);
  $("hfStopBtn").addEventListener("click", () => {
    if (state.controller) {
      setStatus("Получен запрос остановки. Текущая публикация в GitHub будет завершена безопасно.", "warn");
      state.controller.abort();
    }
  });
  $("hfDatasetId").addEventListener("input", () => {
    if (state.dataset && $("hfDatasetId").value.trim() !== state.dataset) {
      state.loader = null;
      state.dataset = "";
      state.revision = "";
      state.license = "";
      state.seenHashes.clear();
      $("hfMeta").textContent = "ID датасета изменён. Следующий запуск подключит новый датасет.";
    }
  });
  updateButtons();
}
