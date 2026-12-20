const API_ROOT = "https://api.github.com";
const MAX_REPORT_BYTES = 256 * 1024;
const MAX_TRAINING_FILE_BYTES = 8 * 1024 * 1024;
const MAX_TRAINING_BATCH_BYTES = 48 * 1024 * 1024;
const MAX_TRAINING_IMAGES = 32;
const MAX_REF_RETRIES = 4;

export function normalizeGitHubToken(value) {
  if (typeof value !== "string" || !value.trim()) {
    throw new Error("Add a GitHub Fine-grained token with Contents: Read and write.");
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
    throw new Error("GitHub token распознан неверно. Скопируй полный токен github_pat_... без кавычек.");
  }
  return token;
}

function validateRepository(repository, branch) {
  const parts = typeof repository === "string" ? repository.split("/") : [];
  if (parts.length !== 2 || parts.some(part => !/^[A-Za-z0-9_.-]+$/.test(part))) {
    throw new TypeError("GitHub repository должен иметь формат owner/repository.");
  }
  if (typeof branch !== "string" || !branch.trim() || branch.includes("..") ||
      branch.startsWith("/") || branch.endsWith("/") || !/^[A-Za-z0-9._/-]+$/.test(branch)) {
    throw new TypeError("Укажи существующую ветку GitHub без недопустимых символов.");
  }
}

function encodeBase64Bytes(bytes) {
  let binary = "";
  for (let offset = 0; offset < bytes.length; offset += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(offset, Math.min(bytes.length, offset + 0x8000)));
  }
  return btoa(binary);
}

function encodeBase64Utf8(value) {
  return encodeBase64Bytes(new TextEncoder().encode(value));
}

function makeHeaders(token) {
  return {
    Accept: "application/vnd.github+json",
    Authorization: "Bearer " + token,
    "X-GitHub-Api-Version": "2022-11-28",
    "Content-Type": "application/json"
  };
}

async function githubRequest({ fetchImpl, token, url, method = "GET", body }) {
  const response = await fetchImpl(url, {
    method,
    headers: makeHeaders(token),
    ...(body === undefined ? {} : { body: JSON.stringify(body) })
  });
  let result = {};
  try { result = await response.json(); } catch (_) {}
  if (!response.ok) {
    const message = result.message || "";
    const error = new Error(githubError(response.status, message));
    error.status = response.status;
    error.githubMessage = message;
    throw error;
  }
  return result;
}

function githubError(status, detail = "") {
  const reason = detail ? " Ответ GitHub: " + detail : "";
  if (status === 401) return "GitHub не принял токен: он недействителен или отозван." + reason;
  if (status === 403) return "GitHub запретил запись. Проверь Repository access и Contents: Read and write." + reason;
  if (status === 404) return "Репозиторий или ветка не найдены либо недоступны этому токену." + reason;
  if (status === 409 || status === 422) return "Ветка GitHub изменилась во время публикации или защищена правилами. Сайт попробует обновить её состояние." + reason;
  if (status === 429) return "GitHub ограничил частоту запросов. Повтори отправку позже." + reason;
  return "Запрос GitHub завершился с HTTP " + status + "." + reason;
}

function encodedBranchPath(branch) {
  return branch.split("/").map(encodeURIComponent).join("/");
}

async function createBlob({ repository, token, content, fetchImpl }) {
  const result = await githubRequest({
    fetchImpl, token, method: "POST",
    url: API_ROOT + "/repos/" + repository + "/git/blobs",
    body: { content, encoding: "base64" }
  });
  if (typeof result.sha !== "string") throw new Error("GitHub не вернул SHA созданного файла.");
  return result.sha;
}

async function commitTreeAtomically({ repository, branch, token, entries, message, fetchImpl }) {
  const refUrl = API_ROOT + "/repos/" + repository + "/git/ref/heads/" + encodedBranchPath(branch);
  const updateRefUrl = API_ROOT + "/repos/" + repository + "/git/refs/heads/" + encodedBranchPath(branch);
  let lastRace = null;

  for (let attempt = 1; attempt <= MAX_REF_RETRIES; attempt++) {
    const ref = await githubRequest({ fetchImpl, token, url: refUrl });
    const parentSha = ref.object && ref.object.sha;
    if (typeof parentSha !== "string") throw new Error("GitHub не вернул текущий commit ветки.");

    const parent = await githubRequest({
      fetchImpl, token,
      url: API_ROOT + "/repos/" + repository + "/git/commits/" + parentSha
    });
    const baseTree = parent.tree && parent.tree.sha;
    if (typeof baseTree !== "string") throw new Error("GitHub не вернул дерево текущего commit.");

    const tree = await githubRequest({
      fetchImpl, token, method: "POST",
      url: API_ROOT + "/repos/" + repository + "/git/trees",
      body: {
        base_tree: baseTree,
        tree: entries.map(entry => ({
          path: entry.path,
          mode: "100644",
          type: "blob",
          sha: entry.sha
        }))
      }
    });
    if (typeof tree.sha !== "string") throw new Error("GitHub не создал дерево файлов.");

    const commit = await githubRequest({
      fetchImpl, token, method: "POST",
      url: API_ROOT + "/repos/" + repository + "/git/commits",
      body: { message, tree: tree.sha, parents: [parentSha] }
    });
    if (typeof commit.sha !== "string") throw new Error("GitHub не создал commit.");

    try {
      await githubRequest({
        fetchImpl, token, method: "PATCH",
        url: updateRefUrl,
        body: { sha: commit.sha, force: false }
      });
      return { commitSha: commit.sha, parentSha, attempts: attempt };
    } catch (error) {
      if (error.status !== 409 && error.status !== 422) throw error;
      const latest = await githubRequest({ fetchImpl, token, url: refUrl });
      const latestSha = latest.object && latest.object.sha;
      if (typeof latestSha !== "string" || latestSha === parentSha) throw error;
      lastRace = error;
      if (attempt === MAX_REF_RETRIES) break;
    }
  }

  throw new Error("Ветка GitHub продолжает изменяться из-за параллельных commit. Не потеряны уже созданные файлы: они находятся в Git object storage; нажми публикацию ещё раз. " +
    (lastRace && lastRace.message ? lastRace.message : ""));
}

function makeUploadRoot(manifest, now) {
  const firstHash = Array.isArray(manifest.samples) && manifest.samples[0] &&
    typeof manifest.samples[0].sha256 === "string" ? manifest.samples[0].sha256.slice(0, 10) : "dataset";
  const stamp = now.toISOString().replace(/[:.]/g, "-");
  return "payload/part4/training/web-uploads/" + stamp + "-" + firstHash;
}

function validateTrainPath(value) {
  if (typeof value !== "string") throw new TypeError("В manifest отсутствует путь train-файла.");
  const parts = value.replace(/\\/g, "/").split("/");
  if (parts[0] !== "train" || parts.length < 2 ||
      parts.some(part => !part || part === "." || part === ".." || !/^[A-Za-z0-9._-]+$/.test(part))) {
    throw new TypeError("Небезопасный путь обучающего файла: " + value);
  }
  return parts.join("/");
}

async function publishEntries({ repository, branch, token, entries, message, fetchImpl, onProgress }) {
  const blobs = [];
  for (let index = 0; index < entries.length; index++) {
    const entry = entries[index];
    const sha = await createBlob({ repository, token, content: entry.content, fetchImpl });
    blobs.push({ path: entry.path, sha });
    if (onProgress) onProgress(index + 1, entries.length, entry.label || entry.path);
  }
  const committed = await commitTreeAtomically({
    repository, branch, token, entries: blobs, message, fetchImpl
  });
  return { blobs, commitSha: committed.commitSha, attempts: committed.attempts };
}

export async function publishTrainingData({
  repository,
  branch,
  token,
  manifest,
  samples,
  fetchImpl = globalThis.fetch,
  now = new Date(),
  onProgress = () => {}
} = {}) {
  const cleanToken = normalizeGitHubToken(token);
  validateRepository(repository, branch);
  if (!manifest || manifest.format !== "pulse.recursive-learning.dataset.v5" ||
      !Array.isArray(manifest.samples)) {
    throw new TypeError("Подготовь корректный PULSE training manifest перед отправкой.");
  }
  if (!Array.isArray(samples) || samples.length < 5 || samples.length > MAX_TRAINING_IMAGES ||
      samples.length !== manifest.samples.length) {
    throw new RangeError("Для публикации требуется от 5 до 32 совпадающих train-изображений и manifest.");
  }
  if (typeof fetchImpl !== "function") throw new Error("Fetch API недоступен в этом браузере.");

  let totalBytes = 0;
  const paths = [];
  for (let index = 0; index < samples.length; index++) {
    const blob = samples[index] && samples[index].blob;
    if (!blob || typeof blob.arrayBuffer !== "function" || !Number.isSafeInteger(blob.size)) {
      throw new TypeError("Обучающий элемент " + (index + 1) + " не содержит Blob.");
    }
    if (blob.size > MAX_TRAINING_FILE_BYTES) {
      throw new RangeError("Файл " + (index + 1) + " превышает лимит 8 MiB.");
    }
    totalBytes += blob.size;
    if (totalBytes > MAX_TRAINING_BATCH_BYTES) {
      throw new RangeError("Подготовленный набор превышает 48 MiB. Уменьши выборку и повтори отправку.");
    }
    paths.push(validateTrainPath(manifest.samples[index].path));
  }

  const root = makeUploadRoot(manifest, now);
  const entries = [];
  for (let index = 0; index < samples.length; index++) {
    const item = samples[index];
    const bytes = new Uint8Array(await item.blob.arrayBuffer());
    if (bytes.byteLength !== item.blob.size) {
      throw new Error("Размер изображения изменился во время чтения: " + (item.name || paths[index]));
    }
    entries.push({
      path: root + "/" + paths[index],
      content: encodeBase64Bytes(bytes),
      label: item.name || paths[index]
    });
  }

  const manifestText = JSON.stringify(manifest, null, 2);
  const manifestBytes = new TextEncoder().encode(manifestText);
  if (manifestBytes.byteLength > MAX_REPORT_BYTES) {
    throw new RangeError("Manifest превышает безопасный лимит 256 KiB.");
  }
  entries.push({
    path: root + "/pulse_training_manifest.json",
    content: encodeBase64Bytes(manifestBytes),
    label: "pulse_training_manifest.json"
  });

  const attribution = [
    "PULSE Recursive Learning v4 — train-only dataset sample",
    "Dataset: " + (manifest.source && manifest.source.repo_id || "unknown"),
    "Revision: " + (manifest.source && manifest.source.immutable_revision || "unknown"),
    "License: " + (manifest.source && manifest.source.license || "not specified"),
    "This is a selected training sample, not a full audited dataset.",
    "Validation and test data must remain independent."
  ].join("\n") + "\n";
  entries.push({
    path: root + "/ATTRIBUTION.txt",
    content: encodeBase64Utf8(attribution),
    label: "ATTRIBUTION.txt"
  });

  const committed = await publishEntries({
    repository, branch, token: cleanToken, entries,
    message: "data: publish PULSE training dataset (" + samples.length + " images)",
    fetchImpl,
    onProgress: (done, total, name) => onProgress(done, total + 1, name)
  });
  onProgress(entries.length + 1, entries.length + 1, "Один атомарный commit создан в ветке " + branch);

  return {
    root,
    files: entries.map(entry => ({ path: entry.path })),
    count: entries.length,
    imageCount: samples.length,
    totalBytes,
    commitSha: committed.commitSha,
    attempts: committed.attempts,
    url: "https://github.com/" + repository + "/tree/" + branch + "/" + root
  };
}

export async function publishExperimentReport({
  repository,
  branch,
  token,
  manifest,
  fetchImpl = globalThis.fetch,
  now = new Date()
} = {}) {
  const cleanToken = normalizeGitHubToken(token);
  validateRepository(repository, branch);
  if (!manifest || typeof manifest !== "object" || Array.isArray(manifest) ||
      manifest.format !== "pulse.recursive-learning.dataset.v5") {
    throw new TypeError("Unsupported PULSE Recursive Learning manifest.");
  }
  if (typeof fetchImpl !== "function") throw new Error("Fetch API is unavailable in this browser.");

  const report = {
    report_schema_version: 1,
    project: "PULSE: Black Hole",
    architecture: "PULSE Recursive Learning Architecture v4",
    report_kind: "browser_data_preparation",
    recorded_at: now.toISOString(),
    training_started: false,
    measured_metrics: null,
    note: "Metadata only. No raw image data, model weights, API tokens, signing keys or APKs are included.",
    manifest
  };
  const encodedText = JSON.stringify(report, null, 2);
  if (new TextEncoder().encode(encodedText).byteLength > MAX_REPORT_BYTES) {
    throw new RangeError("The GitHub report exceeds the 256 KiB safety limit.");
  }

  const firstHash = Array.isArray(manifest.samples) && manifest.samples[0] &&
    typeof manifest.samples[0].sha256 === "string" ? manifest.samples[0].sha256.slice(0, 12) : "metadata";
  const stamp = now.toISOString().replace(/[:.]/g, "-");
  const path = "payload/part4/training/web-runs/" + stamp + "-" + firstHash + ".json";
  const committed = await publishEntries({
    repository, branch, token: cleanToken,
    entries: [{ path, content: encodeBase64Utf8(encodedText), label: path }],
    message: "experiment: publish PULSE Recursive Learning data-preparation report",
    fetchImpl
  });
  return {
    path,
    commitSha: committed.commitSha,
    attempts: committed.attempts,
    url: "https://github.com/" + repository + "/blob/" + branch + "/" + path
  };
}
