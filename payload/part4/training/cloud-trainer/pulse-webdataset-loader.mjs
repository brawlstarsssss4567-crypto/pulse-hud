const HUB_MODULE_URL = "https://cdn.jsdelivr.net/npm/@huggingface/hub@2.18.1/+esm";
import { scanTarWindow } from "./pulse-webdataset-core.mjs";

const MAX_WINDOW_BYTES = 2 * 1024 * 1024;
const MAX_IMAGE_BYTES = 2 * 1024 * 1024;
const MAX_BATCH_BYTES = 12 * 1024 * 1024;
const MAX_SHARDS_PER_BATCH = 6;
const MAX_PARALLEL_SHARDS = 3;
const MAX_IMAGES_PER_BATCH = 32;

function randomInt(max) {
  if (max <= 1) return 0;
  const values = new Uint32Array(1);
  crypto.getRandomValues(values);
  return values[0] % max;
}
function shuffle(items) {
  const values = items.slice();
  for (let i = values.length - 1; i > 0; i--) {
    const j = randomInt(i + 1);
    [values[i], values[j]] = [values[j], values[i]];
  }
  return values;
}
function licenseFromCard(card) {
  if (!card) return "";
  if (typeof card === "string") {
    try { card = JSON.parse(card); } catch (_) { return ""; }
  }
  const value = card && (card.license || card.license_id);
  return typeof value === "string" ? value.toLowerCase() : "";
}
function mimeFor(path) {
  const ext = path.split(".").pop().toLowerCase();
  return ext === "jpg" || ext === "jpeg" ? "image/jpeg" :
    ext === "webp" ? "image/webp" : ext === "bmp" ? "image/bmp" : "image/png";
}
async function digestHex(blob) {
  const bytes = await blob.arrayBuffer();
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(hash), value => value.toString(16).padStart(2, "0")).join("");
}
function safeError(error) {
  const message = error && error.message ? error.message : String(error);
  if (/401|403|gated|private/i.test(message)) return "Hugging Face отклонил доступ. Проверь токен и права доступа к датасету.";
  if (/404|EntryNotFound/i.test(message)) return "Не найден TAR-файл в указанной ревизии датасета.";
  if (/network|fetch|load failed|failed to fetch/i.test(message)) return "Сеть или CDN Hugging Face недоступны. Повтори попытку позже.";
  return message.slice(0, 360);
}

export class PulseWebDatasetLoader {
  constructor({ hubApi = null, maxParallelShards = MAX_PARALLEL_SHARDS } = {}) {
    this.hubApi = hubApi;
    this.maxParallelShards = Number.isSafeInteger(maxParallelShards)
      ? Math.max(1, Math.min(MAX_PARALLEL_SHARDS, maxParallelShards))
      : MAX_PARALLEL_SHARDS;
    this.dataset = "";
    this.revision = "";
    this.token = "";
    this.files = [];
    this.license = "";
    this.usedMembers = new Set();
    this.usedShards = new Set();
    this.connected = false;
    this.sessionBytes = 0;
  }

  async getHubApi() {
    if (!this.hubApi) this.hubApi = await import(HUB_MODULE_URL);
    return this.hubApi;
  }

  async connect({ dataset, token = "", signal } = {}) {
    if (typeof dataset !== "string" || !/^[\w.-]+\/[\w.-]+$/.test(dataset.trim())) {
      throw new Error("ID датасета должен иметь формат owner/dataset-name.");
    }
    this.dataset = dataset.trim();
    this.token = typeof token === "string" ? token.trim() : "";
    const hub = await this.getHubApi();
    const options = { name: this.dataset, revision: "main", additionalFields: ["sha", "cardData", "tags"] };
    if (this.token) options.accessToken = this.token;
    if (signal && signal.aborted) throw new DOMException("Операция отменена.", "AbortError");

    const info = await hub.datasetInfo(options);
    if (!info || !info.sha) throw new Error("Hugging Face не вернул неизменяемую ревизию датасета.");
    this.revision = info.sha;
    this.license = licenseFromCard(info.cardData);
    const repo = { type: "dataset", name: this.dataset };
    const files = [];
    for await (const item of hub.listFiles({
      repo, recursive: true, revision: this.revision,
      ...(this.token ? { accessToken: this.token } : {})
    })) {
      if (item.type === "file" && /(^|\/)shard-\d+\.tar$/i.test(item.path) && item.size > 0) {
        files.push({ path: item.path, size: item.size });
      }
      if (signal && signal.aborted) throw new DOMException("Операция отменена.", "AbortError");
    }
    files.sort((a, b) => a.path.localeCompare(b.path, undefined, { numeric: true }));
    if (!files.length) throw new Error("В репозитории не найдены TAR-файлы формата shard-00000.tar. Проверь структуру датасета.");
    this.files = files;
    this.usedMembers.clear();
    this.usedShards.clear();
    this.sessionBytes = 0;
    this.connected = true;
    return {
      dataset: this.dataset,
      revision: this.revision,
      license: this.license,
      shardCount: files.length,
      totalBytes: files.reduce((sum, item) => sum + item.size, 0)
    };
  }

  async readWindow(file, offset, signal) {
    if (signal && signal.aborted) throw new DOMException("Операция отменена.", "AbortError");
    const repo = { type: "dataset", name: this.dataset };
    const hub = await this.getHubApi();
    const blob = await hub.downloadFile({
      repo,
      path: file.path,
      revision: this.revision,
      ...(this.token ? { accessToken: this.token } : {}),
      parallelDownloads: false
    });
    if (!blob) throw new Error("Hugging Face не вернул файл " + file.path);
    const start = Math.max(0, Math.min(offset, Math.max(0, blob.size - 512)));
    const alignedStart = Math.floor(start / 512) * 512;
    const end = Math.min(blob.size, alignedStart + MAX_WINDOW_BYTES);
    const bytes = new Uint8Array(await blob.slice(alignedStart, end).arrayBuffer());
    this.sessionBytes += bytes.byteLength;
    return { blob, bytes, offset: alignedStart };
  }

  async sample({ limit = 24, signal, onProgress } = {}) {
    if (!this.connected) throw new Error("Сначала подключи датасет.");
    const target = Math.max(1, Math.min(MAX_IMAGES_PER_BATCH, Number(limit) || 24));
    const shards = shuffle(this.files.filter(item => !this.usedShards.has(item.path)))
      .slice(0, MAX_SHARDS_PER_BATCH);
    const candidates = [];
    let batchBytes = 0;
    let reservedCandidates = 0;
    let reservedBytes = 0;
    let shardCursor = 0;
    let scanned = 0;

    const inspectShard = async file => {
      const maxStart = Math.max(0, file.size - MAX_WINDOW_BYTES);
      const offsets = maxStart > 0
        ? [randomInt(Math.floor(maxStart / 512) + 1) * 512, 0]
        : [0];
      let shardFound = false;

      for (const offset of offsets) {
        if (signal && signal.aborted) throw new DOMException("Операция отменена.", "AbortError");
        if (candidates.length + reservedCandidates >= target ||
            batchBytes + reservedBytes >= MAX_BATCH_BYTES) break;

        let window;
        try {
          window = await this.readWindow(file, offset, signal);
        } catch (error) {
          if (signal && signal.aborted) throw error;
          continue;
        }

        const entries = scanTarWindow(window.bytes, window.offset, {
          maxImageBytes: MAX_IMAGE_BYTES,
          maxEntries: target * 3
        });
        for (const entry of entries) {
          if (candidates.length + reservedCandidates >= target ||
              batchBytes + reservedBytes >= MAX_BATCH_BYTES) break;
          const memberKey = file.path + "::" + entry.path;
          if (this.usedMembers.has(memberKey) || candidates.some(item => item.key === memberKey)) continue;
          if (entry.size > MAX_BATCH_BYTES - batchBytes - reservedBytes) continue;

          reservedCandidates += 1;
          reservedBytes += entry.size;
          const beforeCount = candidates.length;
          try {
            let imageBytes;
            if (entry.completeInWindow) {
              const localStart = entry.dataStart - window.offset;
              imageBytes = window.bytes.slice(localStart, localStart + entry.size);
            } else {
              const payload = await window.blob.slice(entry.dataStart, entry.dataEnd).arrayBuffer();
              imageBytes = new Uint8Array(payload);
              this.sessionBytes += imageBytes.byteLength;
            }
            if (imageBytes.byteLength !== entry.size) continue;
            const blob = new Blob([imageBytes], { type: mimeFor(entry.path) });
            const sha256 = await digestHex(blob);
            candidates.push({
              key: memberKey,
              name: entry.path.split("/").pop(),
              memberPath: entry.path,
              shardPath: file.path,
              size: entry.size,
              sha256,
              blob,
              mime: blob.type,
              source: { dataset: this.dataset, revision: this.revision, shard: file.path, member: entry.path }
            });
            this.usedMembers.add(memberKey);
            batchBytes += imageBytes.byteLength;
          } finally {
            reservedCandidates -= 1;
            reservedBytes -= entry.size;
          }
          if (candidates.length > beforeCount) shardFound = true;
        }
        if (shardFound) break;
      }
      this.usedShards.add(file.path);
    };

    const worker = async () => {
      while (shardCursor < shards.length) {
        if (signal && signal.aborted) throw new DOMException("Операция отменена.", "AbortError");
        if (candidates.length + reservedCandidates >= target ||
            batchBytes + reservedBytes >= MAX_BATCH_BYTES) return;
        const index = shardCursor++;
        const file = shards[index];
        scanned += 1;
        if (onProgress) onProgress({
          stage: "shard",
          current: scanned,
          total: shards.length,
          path: file.path,
          parallel: this.maxParallelShards
        });
        await inspectShard(file);
      }
    };

    const workerCount = Math.min(this.maxParallelShards, shards.length);
    await Promise.all(Array.from({ length: workerCount }, () => worker()));
    if (signal && signal.aborted) throw new DOMException("Операция отменена.", "AbortError");
    if (!candidates.length) {
      throw new Error("В выбранных TAR-окнах пока нет целых изображений. Следующие TAR-фрагменты будут проверяться параллельно; весь архив не скачивается.");
    }
    if (onProgress) onProgress({
      stage: "done",
      current: candidates.length,
      total: target,
      bytes: batchBytes,
      shardsScanned: scanned
    });
    return candidates;
  }

  get stats() {
    return {
      shardCount: this.files.length,
      usedShards: this.usedShards.size,
      sessionBytes: this.sessionBytes,
      revision: this.revision
    };
  }
}

export function formatHubError(error) {
  return safeError(error);
}
