const API_ROOT = "https://api.github.com";
const MAX_REPORT_BYTES = 256 * 1024;
const MAX_TRAINING_FILE_BYTES = 8 * 1024 * 1024;
const MAX_TRAINING_BATCH_BYTES = 30 * 1024 * 1024;
const MAX_TRAINING_IMAGES = 32;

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

function githubError(status, detail = "") {
  const reason = detail ? " Ответ GitHub: " + detail : "";
  if (status === 401) return "GitHub не принял токен: он недействителен или отозван." + reason;
  if (status === 403) return "GitHub запретил запись. Проверь Repository access и Contents: Read and write." + reason;
  if (status === 404) return "Репозиторий или ветка не найдены либо недоступны этому токену." + reason;
  if (status === 409 || status === 422) return "GitHub отклонил commit. Проверь имя ветки и ограничения репозитория." + reason;
  if (status === 429) return "GitHub ограничил частоту запросов. Повтори отправку позже." + reason;
  return "Запрос GitHub завершился с HTTP " + status + "." + reason;
}

async function putContent({ repository, branch, token, path, message, content, fetchImpl }) {
  const urlPath = path.split("/").map(encodeURIComponent).join("/");
  const response = await fetchImpl(API_ROOT + "/repos/" + repository + "/contents/" + urlPath, {
    method: "PUT",
    headers: {
      Accept: "application/vnd.github+json",
      Authorization: "Bearer " + token,
      "X-GitHub-Api-Version": "2022-11-28",
      "Content-Type": "application/json"
    },
    body: JSON.stringify({ message, content, branch })
  });
  let result = {};
  try { result = await response.json(); } catch (_) {}
  if (!response.ok) throw new Error(githubError(response.status, result.message || ""));
  if (!result.commit || typeof result.commit.sha !== "string" ||
      !result.content || typeof result.content.path !== "string") {
    throw new Error("GitHub не вернул подтверждение commit. Проверь результат в репозитории перед повтором.");
  }
  return {
    path: result.content.path,
    commitSha: result.commit.sha,
    url: result.content.html_url || result.commit.html_url || ""
  };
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
      throw new RangeError("Подготовленный набор превышает 30 MiB. Уменьши выборку и повтори отправку.");
    }
    paths.push(validateTrainPath(manifest.samples[index].path));
  }

  const root = makeUploadRoot(manifest, now);
  const completed = [];
  const totalFiles = samples.length + 2;
  try {
    for (let index = 0; index < samples.length; index++) {
      const item = samples[index];
      const bytes = new Uint8Array(await item.blob.arrayBuffer());
      if (bytes.byteLength !== item.blob.size) {
        throw new Error("Размер изображения изменился во время чтения: " + (item.name || paths[index]));
      }
      const result = await putContent({
        repository, branch, token: cleanToken,
        path: root + "/" + paths[index],
        message: "data: publish PULSE training sample " + String(index + 1).padStart(4, "0"),
        content: encodeBase64Bytes(bytes), fetchImpl
      });
      completed.push(result);
      onProgress(completed.length, totalFiles, item.name || paths[index]);
    }

    const manifestText = JSON.stringify(manifest, null, 2);
    const manifestBytes = new TextEncoder().encode(manifestText);
    if (manifestBytes.byteLength > MAX_REPORT_BYTES) {
      throw new RangeError("Manifest превышает безопасный лимит 256 KiB.");
    }
    const manifestResult = await putContent({
      repository, branch, token: cleanToken,
      path: root + "/pulse_training_manifest.json",
      message: "data: publish PULSE training manifest",
      content: encodeBase64Bytes(manifestBytes), fetchImpl
    });
    completed.push(manifestResult);
    onProgress(completed.length, totalFiles, "pulse_training_manifest.json");

    const attribution = [
      "PULSE Recursive Learning v4 — train-only dataset sample",
      "Dataset: " + (manifest.source && manifest.source.repo_id || "unknown"),
      "Revision: " + (manifest.source && manifest.source.immutable_revision || "unknown"),
      "License: " + (manifest.source && manifest.source.license || "not specified"),
      "This is a selected training sample, not a full audited dataset.",
      "Validation and test data must remain independent."
    ].join("\n") + "\n";
    const attributionResult = await putContent({
      repository, branch, token: cleanToken,
      path: root + "/ATTRIBUTION.txt",
      message: "data: publish PULSE dataset attribution",
      content: encodeBase64Utf8(attribution), fetchImpl
    });
    completed.push(attributionResult);
    onProgress(completed.length, totalFiles, "ATTRIBUTION.txt");
  } catch (error) {
    if (completed.length) {
      throw new Error("GitHub уже сохранил " + completed.length + " файлов; отправка остановилась на ошибке: " + error.message);
    }
    throw error;
  }

  return {
    root,
    files: completed,
    count: completed.length,
    imageCount: samples.length,
    totalBytes,
    commitSha: completed[completed.length - 1].commitSha,
    url: completed[completed.length - 1].url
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
  return putContent({
    repository, branch, token: cleanToken, path,
    message: "experiment: publish PULSE Recursive Learning data-preparation report",
    content: encodeBase64Utf8(encodedText), fetchImpl
  });
}
