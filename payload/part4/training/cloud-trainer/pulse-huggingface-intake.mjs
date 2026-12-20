import { PulseWebDatasetLoader, formatHubError } from "./pulse-webdataset-loader.mjs";

const MAX_IMPORT = 32;
const MAX_ROUNDS = 6;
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
  return file;
}

export function mountHuggingFaceIntake({ addFiles } = {}) {
  const requiredIds = ["hfDatasetId", "hfToken", "hfConnectBtn", "hfAutoLoadBtn", "hfStopBtn",
    "hfStatus", "hfMeta", "hfProgressBar", "hfProgressPercent", "hfProgressText", "hfBatchSize"];
  if (requiredIds.some(id => !$(id)) || typeof addFiles !== "function") return;

  const state = {
    loader: null,
    dataset: "",
    revision: "",
    license: "",
    busy: false,
    controller: null
  };

  function updateButtons() {
    $("hfConnectBtn").disabled = state.busy;
    $("hfAutoLoadBtn").disabled = state.busy || !state.loader || state.license !== "cc0-1.0";
    $("hfStopBtn").disabled = !state.busy;
    $("hfDatasetId").disabled = state.busy;
    $("hfToken").disabled = state.busy;
    $("hfBatchSize").disabled = state.busy;
  }

  async function connect() {
    if (state.busy) return false;
    let dataset;
    try {
      dataset = validateDatasetId($("hfDatasetId").value);
    } catch (error) {
      setStatus(error.message, "error");
      return false;
    }

    state.busy = true;
    state.controller = new AbortController();
    updateButtons();
    $("hfMeta").textContent = "Проверяю датасет и список TAR-фрагментов…";
    setStatus("Подключаюсь к Hugging Face Hub и фиксирую неизменяемую ревизию…");
    setProgress(0, 1, "Подключение");
    try {
      const loader = new PulseWebDatasetLoader();
      const result = await loader.connect({
        dataset,
        token: $("hfToken").value.trim(),
        signal: state.controller.signal
      });
      state.loader = loader;
      state.dataset = result.dataset;
      state.revision = result.revision;
      state.license = String(result.license || "").toLowerCase();
      $("hfMeta").textContent =
        result.dataset + " · revision " + result.revision.slice(0, 12) +
        " · " + result.shardCount + " TAR · " +
        (result.license || "лицензия не указана") + " · " +
        (result.totalBytes / 1024 / 1024).toFixed(1) + " MiB";
      setProgress(1, 1, "Датасет подключён");
      if (state.license === "cc0-1.0") {
        setStatus("Датасет подключён. Можно автоматически получить изображения; публикация потребует отдельного подтверждения кнопкой GitHub.", "good");
      } else {
        setStatus("Датасет найден, но лицензия не подтверждена как CC0-1.0. Автоперенос в обучающий репозиторий заблокирован.", "warn");
      }
      return true;
    } catch (error) {
      state.loader = null;
      state.dataset = "";
      state.revision = "";
      state.license = "";
      $("hfMeta").textContent = "Проверь ID, доступ и структуру датасета.";
      setStatus(formatHubError(error), "error");
      return false;
    } finally {
      state.busy = false;
      state.controller = null;
      updateButtons();
    }
  }

  async function autoLoad() {
    if (state.busy) return;
    const requestedDataset = String($("hfDatasetId").value || "").trim();
    if (!state.loader || requestedDataset !== state.dataset) {
      const connected = await connect();
      if (!connected) return;
    }
    if (state.license !== "cc0-1.0") {
      setStatus("Для автоматического переноса нужен датасет с подтверждённой лицензией CC0-1.0.", "warn");
      return;
    }

    const requested = Math.max(1, Math.min(MAX_IMPORT, Number($("hfBatchSize").value) || 24));
    let imported = 0;
    let inspected = 0;
    let skipped = 0;
    let lastError = "";
    state.busy = true;
    state.controller = new AbortController();
    updateButtons();
    setProgress(0, requested, "Подготавливаю автозагрузку");
    setStatus("Автоматически просматриваю TAR-фрагменты. На диск ноутбука архивы не сохраняются.");

    try {
      for (let round = 1; round <= MAX_ROUNDS && imported < requested; round++) {
        if (state.controller.signal.aborted) throw new DOMException("Операция остановлена.", "AbortError");
        let samples = [];
        try {
          samples = await state.loader.sample({
            limit: Math.min(32, requested - imported),
            signal: state.controller.signal,
            onProgress: progress => {
              if (progress.stage === "shard") {
                setStatus("Раунд " + round + "/" + MAX_ROUNDS + ": читаю TAR " +
                  progress.current + "/" + progress.total + " · " + progress.path);
              }
            }
          });
        } catch (error) {
          if (state.controller.signal.aborted || error.name === "AbortError") throw error;
          lastError = formatHubError(error);
          skipped++;
          continue;
        }

        inspected += samples.length;
        const files = [];
        for (const sample of samples) {
          if (imported + files.length >= requested) break;
          try {
            files.push(await toUploadFile(sample, state.dataset, state.revision, state.license));
          } catch (error) {
            skipped++;
            if (!lastError) lastError = error.message;
          }
        }

        if (files.length) {
          const accepted = await addFiles(files, file => file.pulseSource);
          imported += Number(accepted) || 0;
          setProgress(imported, requested, "Добавлено " + imported + " / " + requested);
        }
      }

      if (imported > 0) {
        setStatus("Готово: " + imported + " изображений из " + state.dataset +
          " добавлено в общую очередь. Теперь отдельно нажми «Проверить и отправить в GitHub». " +
          (skipped ? "Пропущено: " + skipped + "." : ""), "good");
      } else {
        setStatus("Новых изображений не добавлено. " +
          (lastError || "В просмотренных TAR-фрагментах не найдено подходящих изображений.") +
          " Попробуй другую партию или проверь структуру датасета.", "warn");
      }
      if (imported < requested && imported > 0) {
        $("hfMeta").textContent = state.dataset + " · " + state.revision.slice(0, 12) +
          " · проверено " + inspected + " · в очередь " + imported +
          " · просмотрено TAR: " + state.loader.stats.usedShards;
      } else {
        $("hfMeta").textContent = state.dataset + " · " + state.revision.slice(0, 12) +
          " · в очередь " + imported + " · просмотрено TAR: " + state.loader.stats.usedShards;
      }
    } catch (error) {
      if (error.name === "AbortError") {
        setStatus("Автозагрузка остановлена. Уже добавленные изображения остались в очереди.", "warn");
      } else {
        setStatus(error.message || "Не удалось получить изображения с Hugging Face.", "error");
      }
    } finally {
      state.busy = false;
      state.controller = null;
      updateButtons();
    }
  }

  $("hfConnectBtn").addEventListener("click", connect);
  $("hfAutoLoadBtn").addEventListener("click", autoLoad);
  $("hfStopBtn").addEventListener("click", () => {
    if (state.controller) state.controller.abort();
  });
  $("hfDatasetId").addEventListener("input", () => {
    if (state.dataset && $("hfDatasetId").value.trim() !== state.dataset) {
      state.loader = null;
      state.dataset = "";
      state.revision = "";
      state.license = "";
      $("hfMeta").textContent = "Датасет изменён. Подключи его заново.";
    }
    updateButtons();
  });
  updateButtons();
}
