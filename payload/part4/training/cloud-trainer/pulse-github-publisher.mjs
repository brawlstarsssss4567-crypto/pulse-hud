const API_ROOT = "https://api.github.com";
const MAX_REPORT_BYTES = 256 * 1024;

function encodeBase64Utf8(value) {
  const bytes = new TextEncoder().encode(value);
  let binary = "";
  for (let offset = 0; offset < bytes.length; offset += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(offset, Math.min(bytes.length, offset + 0x8000)));
  }
  return btoa(binary);
}

function validateInputs(repository, branch, token, manifest) {
  if (typeof repository !== "string" || !/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(repository)) {
    throw new TypeError("GitHub repository must use owner/repository format.");
  }
  if (typeof branch !== "string" || !branch.trim() || branch.includes("..") ||
      branch.startsWith("/") || branch.endsWith("/") || !/^[A-Za-z0-9._/-]+$/.test(branch)) {
    throw new TypeError("A valid GitHub branch name is required.");
  }
  if (typeof token !== "string" || !token.trim()) {
    throw new Error("Add a GitHub Fine-grained token with Contents: Read and write.");
  }
  if (!manifest || typeof manifest !== "object" || Array.isArray(manifest) ||
      manifest.format !== "pulse.recursive-learning.dataset.v5") {
    throw new TypeError("Unsupported PULSE Recursive Learning manifest.");
  }
}

function githubError(status) {
  if (status === 401) return "GitHub token is invalid or expired.";
  if (status === 403) return "GitHub denied access. Check repository access and Contents: Read and write permission.";
  if (status === 404) return "Repository or target branch was not found or is not accessible to this token.";
  if (status === 409 || status === 422) return "GitHub rejected the report commit. Check branch protection and retry.";
  if (status === 429) return "GitHub API rate limit reached. Retry later.";
  return "GitHub API request failed with HTTP " + status + ".";
}

export async function publishExperimentReport({
  repository,
  branch,
  token,
  manifest,
  fetchImpl = globalThis.fetch,
  now = new Date()
} = {}) {
  validateInputs(repository, branch, token, manifest);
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
  const bytes = new TextEncoder().encode(encodedText);
  if (bytes.byteLength > MAX_REPORT_BYTES) throw new RangeError("The GitHub report exceeds the 256 KiB safety limit.");

  const firstHash = Array.isArray(manifest.samples) && manifest.samples[0] &&
    typeof manifest.samples[0].sha256 === "string" ? manifest.samples[0].sha256.slice(0, 12) : "metadata";
  const stamp = now.toISOString().replace(/[:.]/g, "-");
  const path = "payload/part4/training/web-runs/" + stamp + "-" + firstHash + ".json";
  const urlPath = path.split("/").map(encodeURIComponent).join("/");
  const response = await fetchImpl(API_ROOT + "/repos/" + repository +
    "/contents/" + urlPath, {
    method: "PUT",
    headers: {
      Accept: "application/vnd.github+json",
      Authorization: "Bearer " + token.trim(),
      "X-GitHub-Api-Version": "2022-11-28",
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      message: "experiment: publish PULSE Recursive Learning data-preparation report",
      content: encodeBase64Utf8(encodedText),
      branch
    })
  });

  let result = {};
  try { result = await response.json(); } catch (_) {}
  if (!response.ok) throw new Error(githubError(response.status));
  if (!result.commit || typeof result.commit.sha !== "string" ||
      !result.content || typeof result.content.path !== "string") {
    throw new Error("GitHub accepted no verifiable commit response.");
  }
  return {
    path: result.content.path,
    commitSha: result.commit.sha,
    url: result.content.html_url || result.commit.html_url || ""
  };
}
