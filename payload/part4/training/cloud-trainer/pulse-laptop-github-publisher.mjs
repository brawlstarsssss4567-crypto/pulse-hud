const API_ROOT = "https://api.github.com";
const MAX_FILES = 32;
const MAX_FILE_BYTES = 8 * 1024 * 1024;
const MAX_BATCH_BYTES = 48 * 1024 * 1024;
const MAX_MANIFEST_BYTES = 256 * 1024;
const MAX_REF_RETRIES = 4;
const MAX_UPLOAD_CONCURRENCY = 4;
const ALLOWED_EXTENSIONS = new Set(["png", "jpg", "jpeg", "webp", "bmp"]);

export function normalizeGitHubToken(value) {
  if (typeof value !== "string" || !value.trim()) {
    throw new Error("Введи GitHub Fine-grained token с правом Contents: Read and write.");
  }
  const token = Array.from(value).filter(character => {
    const code = character.codePointAt(0);
    return code > 0x20 && code !== 0x7f &&
      code !== 0x200b && code !== 0x200c && code !== 0x200d && code !== 0xfeff;
  }).join("");
  const prefix = token.startsWith("github_pat_") ? "github_pat_" :
    token.startsWith("ghp_") ? "ghp_" : "";
  if (!prefix || token.length <= prefix.length ||
      !/^[A-Za-z0-9_]+$/.test(token.slice(prefix.length))) {
    throw new Error("Токен GitHub распознан неверно. Нужен полный github_pat_... без кавычек.");
  }
  return token;
}

function validateRepository(repository, branch) {
  const parts = typeof repository === "string" ? repository.split("/") : [];
  if (parts.length !== 2 || parts.some(part => !/^[A-Za-z0-9_.-]+$/.test(part))) {
    throw new TypeError("Неверный репозиторий GitHub.");
  }
  if (typeof branch !== "string" || !branch.trim() || branch.includes("..") ||
      branch.startsWith("/") || branch.endsWith("/") || !/^[A-Za-z0-9._/-]+$/.test(branch)) {
    throw new TypeError("Неверное имя ветки GitHub.");
  }
}

function validateImagePath(value) {
  if (typeof value !== "string") throw new TypeError("У файла отсутствует путь.");
  const parts = value.replace(/\\/g, "/").split("/");
  if (parts.length < 2 || parts[0] !== "images" ||
      parts.some(part => !part || part === "." || part === ".." ||
        !/^[A-Za-z0-9._-]+$/.test(part))) {
    throw new TypeError("Небезопасный путь файла: " + value);
  }
  const extension = parts[parts.length - 1].split(".").pop().toLowerCase();
  if (!ALLOWED_EXTENSIONS.has(extension)) throw new TypeError("Разрешены только PNG, JPG, WEBP и BMP.");
  return parts.join("/");
}

function encodeBase64(bytes) {
  let binary = "";
  for (let offset = 0; offset < bytes.length; offset += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(offset, Math.min(bytes.length, offset + 0x8000)));
  }
  return btoa(binary);
}

function encodeUtf8Base64(value) {
  return encodeBase64(new TextEncoder().encode(value));
}

function headers(token) {
  return {
    Accept: "application/vnd.github+json",
    Authorization: "Bearer " + token,
    "X-GitHub-Api-Version": "2022-11-28",
    "Content-Type": "application/json"
  };
}

function githubError(status, detail) {
  const message = String(detail || "");
  if (status === 401) return "GitHub не принял токен. Проверь, не отозван ли он.";
  if (status === 403 && /rate limit|abuse detection/i.test(message)) return "GitHub временно ограничил число запросов. Повтори отправку чуть позже.";
  if (status === 403) return "Нет прав на запись. В токене включи Contents: Read and write и доступ именно к pulse-hud.";
  if (status === 404) return "GitHub не нашёл репозиторий или ветку. Проверь доступ токена.";
  if (status === 409) return "GitHub сообщил о конфликте версии ветки. Сайт автоматически обновит состояние и повторит публикацию.";
  if (status === 422 && /protected|required status|review|ruleset/i.test(message)) return "Ветка защищена правилами GitHub и не принимает прямые коммиты.";
  if (status === 422) return "GitHub отклонил содержимое запроса. Проверь ограничения репозитория и имена файлов.";
  if (status === 413) return "GitHub отклонил слишком большой запрос. Уменьши размер партии.";
  if (status >= 500) return "GitHub временно недоступен. Ни один частичный коммит не был создан; повтори отправку.";
  return "Ошибка GitHub HTTP " + status + (message ? ": " + message : ".");
}

async function request({ fetchImpl, token, url, method, body }) {
  let response;
  try {
    response = await fetchImpl(url, {
      method: method || "GET",
      headers: headers(token),
      ...(body === undefined ? {} : { body: JSON.stringify(body) })
    });
  } catch (_) {
    throw new Error("Не удалось связаться с GitHub. Проверь интернет и повтори отправку.");
  }
  let payload = {};
  try { payload = await response.json(); } catch (_) {}
  if (!response.ok) {
    const error = new Error(githubError(response.status, payload.message));
    error.status = response.status;
    error.githubMessage = payload.message || "";
    throw error;
  }
  return payload;
}

async function createBlob({ repository, token, content, fetchImpl }) {
  const result = await request({
    fetchImpl, token, method: "POST",
    url: API_ROOT + "/repos/" + repository + "/git/blobs",
    body: { content, encoding: "base64" }
  });
  if (typeof result.sha !== "string") throw new Error("GitHub не вернул идентификатор файла.");
  return result.sha;
}

function encodeBranch(branch) {
  return branch.split("/").map(encodeURIComponent).join("/");
}

async function commitAtomically({ repository, branch, token, blobs, message, fetchImpl }) {
  const refUrl = API_ROOT + "/repos/" + repository + "/git/ref/heads/" + encodeBranch(branch);
  const updateUrl = API_ROOT + "/repos/" + repository + "/git/refs/heads/" + encodeBranch(branch);
  for (let attempt = 1; attempt <= MAX_REF_RETRIES; attempt++) {
    const ref = await request({ fetchImpl, token, url: refUrl });
    const parentSha = ref.object && ref.object.sha;
    if (typeof parentSha !== "string") throw new Error("GitHub не вернул текущий commit ветки.");
    const parent = await request({
      fetchImpl, token,
      url: API_ROOT + "/repos/" + repository + "/git/commits/" + parentSha
    });
    const baseTree = parent.tree && parent.tree.sha;
    if (typeof baseTree !== "string") throw new Error("GitHub не вернул дерево ветки.");
    const tree = await request({
      fetchImpl, token, method: "POST",
      url: API_ROOT + "/repos/" + repository + "/git/trees",
      body: {
        base_tree: baseTree,
        tree: blobs.map(item => ({ path: item.path, mode: "100644", type: "blob", sha: item.sha }))
      }
    });
    if (typeof tree.sha !== "string") throw new Error("GitHub не создал дерево файлов.");
    const commit = await request({
      fetchImpl, token, method: "POST",
      url: API_ROOT + "/repos/" + repository + "/git/commits",
      body: { message, tree: tree.sha, parents: [parentSha] }
    });
    if (typeof commit.sha !== "string") throw new Error("GitHub не создал commit.");
    try {
      await request({
        fetchImpl, token, method: "PATCH", url: updateUrl,
        body: { sha: commit.sha, force: false }
      });
      return { commitSha: commit.sha, attempts: attempt };
    } catch (error) {
      if (error.status !== 409 && error.status !== 422) throw error;
      const latest = await request({ fetchImpl, token, url: refUrl });
      const latestSha = latest.object && latest.object.sha;
      if (typeof latestSha !== "string" || latestSha === parentSha) {
        if (error.status === 422) {
          throw new Error("GitHub не разрешил обновить ветку. Вероятно, включена защита ветки или правила обязательного PR.");
        }
        throw error;
      }
      if (attempt === MAX_REF_RETRIES) {
        throw new Error("Ветка часто обновляется параллельно. Частичных файловых коммитов нет — нажми отправку ещё раз.");
      }
    }
  }
  throw new Error("Не удалось обновить ветку после нескольких безопасных попыток.");
}


async function mapWithConcurrency(items, concurrency, mapper) {
  const results = new Array(items.length);
  let cursor = 0;
  let firstError = null;
  const worker = async () => {
    while (!firstError) {
      const index = cursor++;
      if (index >= items.length) return;
      try {
        results[index] = await mapper(items[index], index);
      } catch (error) {
        firstError = firstError || error;
      }
    }
  };
  const count = Math.min(Math.max(1, concurrency), items.length);
  await Promise.all(Array.from({ length: count }, () => worker()));
  if (firstError) throw firstError;
  return results;
}

function sanitizeSourceMetadata(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  const allowed = ["provider", "intake", "dataset", "revision", "license", "shard", "member"];
  const clean = {};
  for (const key of allowed) {
    if (typeof value[key] === "string" && value[key].length) clean[key] = value[key].slice(0, 300);
  }
  return Object.keys(clean).length ? clean : null;
}

function safeBatchId(now) {
  const stamp = now.toISOString().replace(/[:.]/g, "-");
  const suffix = Math.random().toString(36).slice(2, 9);
  return (stamp + "-" + suffix).replace(/[^A-Za-z0-9_-]/g, "-");
}

export async function publishLaptopBatch({
  repository,
  branch,
  token,
  files,
  batchId,
  source = {},
  fetchImpl = globalThis.fetch,
  now = new Date(),
  onProgress = () => {},
  uploadConcurrency = MAX_UPLOAD_CONCURRENCY
} = {}) {
  const cleanToken = normalizeGitHubToken(token);
  validateRepository(repository, branch);
  if (typeof fetchImpl !== "function") throw new Error("Браузер не поддерживает сетевые запросы.");
  if (!Array.isArray(files) || files.length < 1 || files.length > MAX_FILES) {
    throw new RangeError("В одной партии должно быть от 1 до 32 изображений.");
  }
  const id = batchId || safeBatchId(now);
  if (typeof id !== "string" || !/^[A-Za-z0-9_-]{6,80}$/.test(id)) {
    throw new TypeError("Неверный идентификатор партии.");
  }

  let totalBytes = 0;
  const paths = new Set();
  const hashes = new Set();
  const prepared = [];
  for (const item of files) {
    const file = item && item.file;
    if (!file || typeof file.arrayBuffer !== "function" || !Number.isSafeInteger(file.size) || file.size <= 0) {
      throw new TypeError("Файл не удалось прочитать.");
    }
    if (file.size > MAX_FILE_BYTES) throw new RangeError("Файл " + (file.name || "") + " превышает лимит 8 MiB.");
    totalBytes += file.size;
    if (totalBytes > MAX_BATCH_BYTES) throw new RangeError("Партия превышает 48 MiB. Раздели данные на несколько наборов.");
    const path = validateImagePath(item.path);
    if (paths.has(path)) throw new TypeError("В партии повторяется путь: " + path);
    paths.add(path);
    if (typeof item.sha256 !== "string" || !/^[a-f0-9]{64}$/i.test(item.sha256)) {
      throw new TypeError("Не удалось проверить SHA-256 файла: " + (file.name || path));
    }
    const hash = item.sha256.toLowerCase();
    if (hashes.has(hash)) throw new TypeError("В партии обнаружены повторяющиеся изображения.");
    hashes.add(hash);
    if (!Number.isInteger(item.width) || !Number.isInteger(item.height) ||
        item.width < 128 || item.height < 128) {
      throw new TypeError("Не прошла проверка размеров изображения: " + (file.name || path));
    }
    const itemSource = sanitizeSourceMetadata(item.source);
    if (itemSource && itemSource.provider === "huggingface") {
      if (itemSource.license !== "cc0-1.0") {
        throw new Error("Публикация изображений Hugging Face разрешена только после подтверждения CC0-1.0.");
      }
      if (!/^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(itemSource.dataset || "") ||
          !/^[a-f0-9]{40}$/i.test(itemSource.revision || "")) {
        throw new Error("Не удалось подтвердить ID и неизменяемую ревизию датасета Hugging Face.");
      }
    }
    prepared.push({ file, path, sha256: hash, width: item.width, height: item.height, source: itemSource });
  }

  const providers = new Set(prepared.map(item => item.source && item.source.provider || "local"));
  const inbox = providers.size === 1 && providers.has("huggingface")
    ? "huggingface-inbox"
    : "laptop-inbox";
  const root = "payload/part4/training/" + inbox + "/" + id;
  const blobs = [];
  const samples = new Array(prepared.length);
  const totalSteps = prepared.length + 2;
  let completedImages = 0;
  let uploadedBytes = 0;
  const concurrency = Number.isSafeInteger(uploadConcurrency)
    ? Math.max(1, Math.min(MAX_UPLOAD_CONCURRENCY, uploadConcurrency))
    : MAX_UPLOAD_CONCURRENCY;
  const imageBlobs = await mapWithConcurrency(prepared, concurrency, async (item, index) => {
    const bytes = new Uint8Array(await item.file.arrayBuffer());
    if (bytes.byteLength !== item.file.size) throw new Error("Размер файла изменился во время чтения: " + item.file.name);
    const sha = await createBlob({
      repository, token: cleanToken, content: encodeBase64(bytes), fetchImpl
    });
    samples[index] = {
      path: item.path,
      original_name: String(item.file.name || item.path).slice(0, 180),
      mime_type: String(item.file.type || "application/octet-stream"),
      bytes: item.file.size,
      width: item.width,
      height: item.height,
      sha256: item.sha256,
      ...(item.source ? { source: item.source } : {})
    };
    completedImages += 1;
    uploadedBytes += item.file.size;
    onProgress(completedImages, totalSteps, item.file.name || item.path, {
      phase: "images",
      bytesUploaded: uploadedBytes,
      totalBytes
    });
    return { path: root + "/" + item.path, sha };
  });
  blobs.push(...imageBlobs);

  const manifest = {
    schema_version: 1,
    project: "PULSE: Black Hole",
    model_line: "PULSE DLSS v5 Astra",
    dataset_kind: "image_training_batch",
    training_track: "vision_sr",
    split: "train",
    created_at: now.toISOString(),
    source: {
      intake: String(source.intake || "user_selected_local_files").slice(0, 80),
      provider: String(source.provider || "local").slice(0, 40),
      device_class: "desktop_browser",
      device_gate: "browser-side desktop check; not hardware attestation",
      platform: String(source.platform || "desktop").slice(0, 80),
      browser: String(source.browser || "unknown").slice(0, 80)
    },
    count: samples.length,
    total_bytes: totalBytes,
    duplicate_policy: "sha256 content duplicates are removed before publication",
    samples
  };
  const manifestText = JSON.stringify(manifest, null, 2);
  if (new TextEncoder().encode(manifestText).byteLength > MAX_MANIFEST_BYTES) {
    throw new RangeError("Манифест превысил лимит 256 KiB.");
  }
  const manifestSha = await createBlob({
    repository, token: cleanToken, content: encodeUtf8Base64(manifestText), fetchImpl
  });
  blobs.push({ path: root + "/pulse_laptop_manifest.json", sha: manifestSha });
  onProgress(prepared.length + 1, totalSteps, "Манифест набора", { phase: "manifest", bytesUploaded: totalBytes, totalBytes });

  const attribution = [
    "PULSE Laptop Trainer — local training image batch",
    "Project: PULSE: Black Hole / PULSE DLSS v5 Astra",
    "Source: files selected on a desktop browser or retrieved from the declared Hugging Face dataset.",
    "Each sample manifest entry records its provider, dataset revision and source shard when available.",
    "The uploader does not certify ownership or license status beyond the declared dataset card.",
    "Verify the rights and permitted use of every image before training or redistribution.",
    "Validation and test data must remain independent from this train-only intake."
  ].join("\n") + "\n";
  const attributionSha = await createBlob({
    repository, token: cleanToken, content: encodeUtf8Base64(attribution), fetchImpl
  });
  blobs.push({ path: root + "/ATTRIBUTION.txt", sha: attributionSha });
  onProgress(prepared.length + 2, totalSteps, "Файл описания прав", { phase: "complete", bytesUploaded: totalBytes, totalBytes });

  const committed = await commitAtomically({
    repository,
    branch,
    token: cleanToken,
    blobs,
    message: "data: ingest PULSE DLSS v5 Astra " + inbox + " batch (" + samples.length + " images)",
    fetchImpl
  });
  return {
    root,
    url: "https://github.com/" + repository + "/tree/" + branch + "/" + root,
    commitSha: committed.commitSha,
    attempts: committed.attempts,
    imageCount: samples.length,
    fileCount: blobs.length,
    totalBytes
  };
}