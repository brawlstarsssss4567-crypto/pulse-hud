import test from "node:test";
import { publishExperimentReport, publishTrainingData, normalizeGitHubToken } from "./pulse-github-publisher.mjs";

function makeGitHubGitDataMock({ raceFirstRefUpdate = false } = {}) {
  const state = {
    head: "a".repeat(40),
    calls: [],
    blobs: [],
    trees: [],
    commits: [],
    patchAttempts: 0,
    refReads: 0
  };
  const response = (ok, status, data) => ({
    ok, status, async json() { return data; }
  });
  const fetchImpl = async (url, options = {}) => {
    const method = options.method || "GET";
    const body = options.body ? JSON.parse(options.body) : null;
    state.calls.push({ url, method, body, options });
    if (url.endsWith("/git/ref/heads/pulse-black-hole-foundation") && method === "GET") {
      state.refReads++;
      return response(true, 200, { object: { sha: state.head } });
    }
    if (url.endsWith("/git/refs/heads/pulse-black-hole-foundation") && method === "PATCH") {
      state.patchAttempts++;
      if (raceFirstRefUpdate && state.patchAttempts === 1) {
        state.head = "c".repeat(40);
        return response(false, 422, { message: "is at a newer commit than expected" });
      }
      state.head = body.sha;
      return response(true, 200, { object: { sha: state.head } });
    }
    if (url.endsWith("/git/blobs") && method === "POST") {
      state.blobs.push(body);
      return response(true, 201, { sha: "blob-" + state.blobs.length });
    }
    if (url.endsWith("/git/trees") && method === "POST") {
      state.trees.push(body);
      return response(true, 201, { sha: "tree-" + state.trees.length });
    }
    if (url.endsWith("/git/commits") && method === "POST") {
      state.commits.push(body);
      return response(true, 201, { sha: "commit-" + state.commits.length });
    }
    if (url.includes("/git/commits/") && method === "GET") {
      const sha = url.split("/git/commits/")[1];
      return response(true, 200, { tree: { sha: "tree-for-" + sha } });
    }
    throw new Error("Unexpected GitHub mock request: " + method + " " + url);
  };
  return { state, fetchImpl };
}

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import {
  buildTarArchive,
  parseTarHeader,
  scanTarWindow,
  trainingImagePath,
  PULSE_TAR_BLOCK_SIZE
} from "./pulse-webdataset-core.mjs";

test("PULSE TAR writer and scanner round-trip PNG members", async () => {
  const image = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 1, 2, 3, 4]);
  const archive = await buildTarArchive([{ path: "train/sample.png", data: image }]);
  const bytes = new Uint8Array(await archive.arrayBuffer());
  const header = parseTarHeader(bytes, 0);
  assert.equal(header.path, "train/sample.png");
  assert.equal(header.size, image.length);
  assert.equal(header.regular, true);
  const found = scanTarWindow(bytes, 0);
  assert.equal(found.length, 1);
  assert.equal(found[0].completeInWindow, true);
  assert.deepEqual(bytes.slice(found[0].dataStart, found[0].dataEnd), image);
});

test("scanner can start at an aligned window inside a TAR archive", async () => {
  const first = new Uint8Array(700).fill(7);
  const second = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const archive = await buildTarArchive([
    { path: "train/first.bin", data: first },
    { path: "train/second.png", data: second }
  ]);
  const bytes = new Uint8Array(await archive.arrayBuffer());
  const secondHeaderOffset = PULSE_TAR_BLOCK_SIZE + Math.ceil(first.length / PULSE_TAR_BLOCK_SIZE) * PULSE_TAR_BLOCK_SIZE;
  const found = scanTarWindow(bytes.slice(secondHeaderOffset, secondHeaderOffset + 1024), secondHeaderOffset);
  assert.equal(found.length, 1);
  assert.equal(found[0].path, "train/second.png");
});

test("scanner rejects malformed checksums and non-aligned offsets", async () => {
  const archive = await buildTarArchive([{ path: "train/safe.png", data: new Uint8Array([1, 2, 3]) }]);
  const bytes = new Uint8Array(await archive.arrayBuffer());
  bytes[0] ^= 1;
  assert.equal(scanTarWindow(bytes, 0).length, 0);
  assert.throws(() => scanTarWindow(bytes, 1), /512-byte aligned/);
});

test("TAR writer rejects traversal paths", async () => {
  await assert.rejects(() => buildTarArchive([{ path: "../escape.png", data: new Uint8Array([1]) }]), /Unsafe TAR path/);
  await assert.rejects(() => buildTarArchive([{ path: "train//bad.png", data: new Uint8Array([1]) }]), /Unsafe TAR path/);
});

test("browser loader uses the pinned official Hub SDK and bounded TAR access", async () => {
  const loader = await readFile(new URL("./pulse-webdataset-loader.mjs", import.meta.url), "utf8");
  assert.match(loader, /@huggingface\/hub@2\.18\.1/);
  assert.match(loader, /datasetInfo/);
  assert.match(loader, /listFiles/);
  assert.match(loader, /downloadFile/);
  assert.match(loader, /MAX_WINDOW_BYTES/);
  assert.match(loader, /MAX_PARALLEL_SHARDS = 3/);
  assert.match(loader, /window\.blob\.slice/);
  assert.doesNotMatch(loader, /datasets-server\.huggingface\.co|\/rows\?|\/splits\?/);
});

test("Laptop Trainer offers both Hugging Face auto-intake and explicit local file selection", async () => {
  const html = await readFile(new URL("./index.html", import.meta.url), "utf8");
  const app = await readFile(new URL("./pulse-laptop-trainer.mjs", import.meta.url), "utf8");
  const hf = await readFile(new URL("./pulse-huggingface-intake.mjs", import.meta.url), "utf8");
  const loader = await readFile(new URL("./pulse-webdataset-loader.mjs", import.meta.url), "utf8");
  const publisher = await readFile(new URL("./pulse-laptop-github-publisher.mjs", import.meta.url), "utf8");
  const dashboard = await readFile(new URL("./pulse-cloud-dashboard.mjs", import.meta.url), "utf8");
  assert.match(html, /PULSE Cloud Trainer/);
  assert.match(html, /id="deviceNotice"/);
  assert.doesNotMatch(html, /id="deviceBlocked"/);
  assert.match(html, /laptop-inbox/);
  assert.match(html, /pulse-laptop-trainer\.mjs/);
  assert.match(html, /id="folderInput"/);
  assert.match(html, /id="hfDatasetId"/);
  assert.match(html, /id="hfStartBtn"/);
  assert.ok(html.includes('id="healthCheckBtn"'));
  assert.ok(html.includes('id="activityFeed"'));
  assert.ok(html.includes('pulse-cloud-dashboard.mjs'));
  assert.ok(dashboard.includes('pulse:batch-published'));
  assert.ok(dashboard.includes('https://api.github.com/'));
  assert.ok(dashboard.includes('https://huggingface.co/api/datasets/'));
  assert.ok(dashboard.includes('localStorage'));
  assert.match(html, /Запустить автоматический сбор и отправку/);
  assert.doesNotMatch(html, /id="hfConnectBtn"|id="hfAutoLoadBtn"/);
  assert.match(html, /https:\/\/cdn\.jsdelivr\.net/);
  assert.match(app, /mountHuggingFaceIntake/);
  assert.match(app, /detectDesktop/);
  assert.match(app, /MOBILE_MODE/);
  assert.match(app, /MAX_FILES = MOBILE_MODE \? 8 : 32/);
  assert.match(app, /MAX_TOTAL_BYTES = MOBILE_MODE \? 16/);
  assert.match(app, /addFiles/);
  assert.match(app, /publishLaptopBatch/);
  assert.doesNotMatch(app, /localStorage|sessionStorage|indexedDB|document\.cookie/);
  assert.match(hf, /runContinuousHuggingFaceIntake/);
  assert.match(hf, /publishBatch\(\)/);
  assert.match(hf, /hfStartBtn/);
  assert.match(hf, /CC0-1\.0/);
  assert.match(hf, /CC0-1\.0/);
  assert.match(loader, /downloadFile/);
  assert.match(publisher, /export async function publishLaptopBatch/);
  assert.match(publisher, /laptop-inbox/);
  assert.match(publisher, /huggingface-inbox/);
  assert.match(publisher, /MAX_REF_RETRIES = 4/);
});

test("Laptop Trainer separates data intake from actual neural training", async () => {
  const html = await readFile(new URL("./index.html", import.meta.url), "utf8");
  const app = await readFile(new URL("./pulse-laptop-trainer.mjs", import.meta.url), "utf8");
  const publisher = await readFile(new URL("./pulse-laptop-github-publisher.mjs", import.meta.url), "utf8");
  assert.match(html, /Этот этап собирает и доставляет набор данных/);
  assert.match(app, /userAgentData|navigator\.platform/);
  assert.match(publisher, /model_line: "PULSE DLSS v5 Astra"/);
  assert.match(publisher, /training_track: "vision_sr"/);
  assert.doesNotMatch(app, /trainSample|createModel|PSNR|localStorage|sessionStorage|indexedDB|document\.cookie/);
});


test("Hub loader connects with a pinned revision and samples an image from a TAR range", async () => {
  const { PulseWebDatasetLoader } = await import("./pulse-webdataset-loader.mjs");
  const sourceImage = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 44, 55, 66]);
  const archive = await buildTarArchive([{ path: "images/sample.png", data: sourceImage }]);
  const pinnedRevision = "a".repeat(40);
  const calls = { info: 0, list: 0, download: 0 };
  const hubApi = {
    async datasetInfo(options) {
      calls.info++;
      assert.equal(options.name, "Phips/lucid-cc0-v2");
      return { sha: pinnedRevision, cardData: { license: "cc0-1.0" } };
    },
    async *listFiles(options) {
      calls.list++;
      assert.equal(options.revision, pinnedRevision);
      yield { type: "file", path: "shard-00000.tar", size: archive.size };
    },
    async downloadFile(options) {
      calls.download++;
      assert.equal(options.revision, pinnedRevision);
      return archive;
    }
  };
  const loader = new PulseWebDatasetLoader({ hubApi });
  const connected = await loader.connect({ dataset: "Phips/lucid-cc0-v2" });
  assert.equal(connected.revision, pinnedRevision);
  assert.equal(connected.license, "cc0-1.0");
  assert.equal(connected.shardCount, 1);
  const samples = await loader.sample({ limit: 1 });
  assert.equal(samples.length, 1);
  assert.equal(samples[0].memberPath, "images/sample.png");
  assert.equal(samples[0].sha256.length, 64);
  assert.deepEqual(new Uint8Array(await samples[0].blob.arrayBuffer()), sourceImage);
  assert.equal(calls.info, 1);
  assert.equal(calls.list, 1);
  assert.equal(calls.download, 1);
});


test("Hub loader scans independent TAR shards concurrently without exceeding the batch limit", async () => {
  const { PulseWebDatasetLoader } = await import("./pulse-webdataset-loader.mjs");
  const archives = await Promise.all([0, 1, 2].map(index =>
    buildTarArchive([{ path: "images/scene-" + index + ".png", data: new Uint8Array([137, 80, 78, 71, 13, 10, 26, index + 1]) }])
  ));
  const pinnedRevision = "c".repeat(40);
  let activeDownloads = 0;
  let maxActiveDownloads = 0;
  const hubApi = {
    async datasetInfo() {
      return { sha: pinnedRevision, cardData: { license: "cc0-1.0" } };
    },
    async *listFiles() {
      for (let index = 0; index < archives.length; index += 1) {
        yield { type: "file", path: "shard-" + String(index).padStart(5, "0") + ".tar", size: archives[index].size };
      }
    },
    async downloadFile(options) {
      const index = Number(options.path.match(/shard-(\d+)/)[1]);
      activeDownloads += 1;
      maxActiveDownloads = Math.max(maxActiveDownloads, activeDownloads);
      await new Promise(resolve => setTimeout(resolve, 8));
      activeDownloads -= 1;
      return archives[index];
    }
  };
  const loader = new PulseWebDatasetLoader({ hubApi });
  await loader.connect({ dataset: "pulse-lab/parallel-scenes" });
  const samples = await loader.sample({ limit: 3 });
  assert.equal(samples.length, 3);
  assert.ok(maxActiveDownloads > 1, "TAR downloads should overlap");
  assert.ok(maxActiveDownloads <= 3, "the loader must respect its concurrency cap");
  assert.equal(loader.stats.usedShards, 3);
});


test("Hub loader supports a memory-safe single-shard compact mode", async () => {
  const { PulseWebDatasetLoader } = await import("./pulse-webdataset-loader.mjs");
  const archives = await Promise.all([0, 1, 2].map(index =>
    buildTarArchive([{ path: "images/compact-" + index + ".png", data: new Uint8Array([137, 80, 78, 71, 13, 10, 26, index + 1]) }])
  ));
  let active = 0;
  let maxActive = 0;
  const hubApi = {
    async datasetInfo() { return { sha: "e".repeat(40), cardData: { license: "cc0-1.0" } }; },
    async *listFiles() {
      for (let index = 0; index < archives.length; index += 1) {
        yield { type: "file", path: "shard-" + String(index).padStart(5, "0") + ".tar", size: archives[index].size };
      }
    },
    async downloadFile(options) {
      const index = Number(options.path.match(/shard-(\d+)/)[1]);
      active += 1;
      maxActive = Math.max(maxActive, active);
      await new Promise(resolve => setTimeout(resolve, 5));
      active -= 1;
      return archives[index];
    }
  };
  const loader = new PulseWebDatasetLoader({ hubApi, maxParallelShards: 1 });
  await loader.connect({ dataset: "pulse-lab/compact-scenes" });
  const samples = await loader.sample({ limit: 3 });
  assert.equal(samples.length, 3);
  assert.equal(maxActive, 1);
  assert.equal(loader.stats.usedShards, 3);
});

test("training archive paths preserve safe source image extensions", () => {
  assert.equal(trainingImagePath(1, "images/tree.jpeg"), "train/0001.jpeg");
  assert.equal(trainingImagePath(12, "nested/forest.WEBP"), "train/0012.webp");
  assert.throws(() => trainingImagePath(1, "image.gif"), /Unsupported training image extension/);
  assert.throws(() => trainingImagePath(0, "image.png"), /positive safe integer/);
});

test("Recursive Learning v4 manifest contract includes all three tracks and independent quality gates", async () => {
  const app = await readFile(new URL("./pulse-cloud-trainer-v2.mjs", import.meta.url), "utf8");
  assert.match(app, /pulse\.recursive-learning\.dataset\.v5/);
  assert.match(app, /rtx_neural_denoise/);
  assert.match(app, /motion_framegen/);
  assert.match(app, /ActiveLearningReplaySampler/);
  assert.match(app, /independent_test_scenes_required:\s*100/);
  assert.match(app, /minimum_psnr_gain_db:\s*0\.05/);
  assert.match(app, /production_minimum_psnr_db:\s*35\.0/);
  assert.match(app, /runAutomatic/);
});

test("one-click workflow publisher creates a metadata-only Git commit on the requested branch", async () => {
  const token = "github_pat_test_secret";
  const manifest = {
    format: "pulse.recursive-learning.dataset.v5",
    samples: [{ sha256: "a".repeat(64), source: { dataset: "Phips/lucid-cc0-v2" } }]
  };
  const mock = makeGitHubGitDataMock();
  const result = await publishExperimentReport({
    repository: "brawlstarsssss4567-crypto/pulse-hud",
    branch: "pulse-black-hole-foundation",
    token,
    manifest,
    now: new Date("2026-12-20T12:00:00.000Z"),
    fetchImpl: mock.fetchImpl
  });
  const { state } = mock;
  assert.equal(state.blobs.length, 1);
  assert.equal(state.trees.length, 1);
  assert.equal(state.commits.length, 1);
  assert.equal(state.patchAttempts, 1);
  assert.equal(state.calls.every(call => call.options.headers.Authorization === "Bearer " + token), true);
  assert.equal(state.commits[0].parents[0], "a".repeat(40));
  const report = JSON.parse(Buffer.from(state.blobs[0].content, "base64").toString("utf8"));
  assert.equal(report.training_started, false);
  assert.equal(report.manifest.format, "pulse.recursive-learning.dataset.v5");
  assert.match(report.note, /No raw image data/);
  assert.match(result.path, /web-runs/);
  assert.equal(result.commitSha, "commit-1");
  assert.equal(result.attempts, 1);
});

test("GitHub token sanitizer removes pasted whitespace and rejects non-ASCII token content", () => {
  assert.equal(normalizeGitHubToken(" \ngithub_pat_test_secret\u200b "), "github_pat_test_secret");
  assert.throws(() => normalizeGitHubToken("github_pat_секрет"), /распознан неверно/);
  assert.throws(() => normalizeGitHubToken(""), /Fine-grained token|GitHub token/);
});

test("prepared training data publisher batches images and metadata into one atomic Git commit", async () => {
  const samples = Array.from({ length: 5 }, (_, index) => ({
    name: "sample-" + index + ".png",
    blob: new Blob([new Uint8Array([index, 10, 20, 30])], { type: "image/png" })
  }));
  const manifest = {
    format: "pulse.recursive-learning.dataset.v5",
    source: { repo_id: "Phips/lucid-cc0-v2", immutable_revision: "a".repeat(40), license: "cc0-1.0" },
    samples: samples.map((_, index) => ({
      path: "train/" + String(index + 1).padStart(4, "0") + ".png",
      sha256: String(index).repeat(64)
    }))
  };
  const mock = makeGitHubGitDataMock();
  const result = await publishTrainingData({
    repository: "brawlstarsssss4567-crypto/pulse-hud",
    branch: "pulse-black-hole-foundation",
    token: " github_pat_test_secret ",
    manifest,
    samples,
    now: new Date("2026-12-20T12:00:00.000Z"),
    fetchImpl: mock.fetchImpl
  });
  assert.equal(mock.state.blobs.length, 7);
  assert.equal(mock.state.trees.length, 1);
  assert.equal(mock.state.commits.length, 1);
  assert.equal(mock.state.patchAttempts, 1);
  assert.equal(result.imageCount, 5);
  assert.equal(result.count, 7);
  assert.equal(result.root.startsWith("payload/part4/training/web-uploads/"), true);
  assert.equal(mock.state.trees[0].tree.length, 7);
  assert.equal(mock.state.trees[0].tree[0].mode, "100644");
  assert.equal(mock.state.commits[0].parents[0], "a".repeat(40));
  assert.equal(Buffer.from(mock.state.blobs[0].content, "base64").toString("hex"), "000a141e");
  assert.match(mock.state.trees[0].tree[5].path, /pulse_training_manifest\.json/);
  const attribution = Buffer.from(mock.state.blobs[6].content, "base64").toString("utf8");
  assert.match(attribution, /CC0-1.0|cc0-1.0/);
  assert.match(attribution, /\nValidation and test data/);
  assert.equal(result.commitSha, "commit-1");
  assert.equal(result.attempts, 1);
});

test("GitHub publisher retries atomically when another commit moves the branch", async () => {
  const mock = makeGitHubGitDataMock({ raceFirstRefUpdate: true });
  const result = await publishExperimentReport({
    repository: "brawlstarsssss4567-crypto/pulse-hud",
    branch: "pulse-black-hole-foundation",
    token: "github_pat_test_secret",
    manifest: { format: "pulse.recursive-learning.dataset.v5", samples: [] },
    fetchImpl: mock.fetchImpl,
    now: new Date("2026-12-20T12:00:00.000Z")
  });
  assert.equal(mock.state.patchAttempts, 2);
  assert.equal(mock.state.refReads, 3);
  assert.equal(mock.state.commits.length, 2);
  assert.equal(mock.state.commits[0].parents[0], "a".repeat(40));
  assert.equal(mock.state.commits[1].parents[0], "c".repeat(40));
  assert.equal(result.attempts, 2);
  assert.equal(result.commitSha, "commit-2");
});

test("prepared data publisher blocks oversized batches and unsafe train paths before network writes", async () => {
  const manifest = {
    format: "pulse.recursive-learning.dataset.v5",
    samples: Array.from({ length: 8 }, (_, index) => ({ path: "train/" + (index + 1) + ".png" }))
  };
  const tooLarge = Array.from({ length: 8 }, () => ({ blob: new Blob([new Uint8Array(7 * 1024 * 1024)]) }));
  let calls = 0;
  const fetchImpl = async () => { calls++; throw new Error("network should not be called"); };
  await assert.rejects(() => publishTrainingData({
    repository: "owner/repo", branch: "main", token: "github_pat_test_secret",
    manifest, samples: tooLarge, fetchImpl
  }), /48 MiB/);
  assert.equal(calls, 0);
  manifest.samples[0].path = "../escape.png";
  const safeSize = Array.from({ length: 8 }, () => ({ blob: new Blob([new Uint8Array([1])]) }));
  await assert.rejects(() => publishTrainingData({
    repository: "owner/repo", branch: "main", token: "github_pat_test_secret",
    manifest, samples: safeSize, fetchImpl
  }), /Небезопасный путь/);
  assert.equal(calls, 0);
});

test("GitHub publisher rejects missing tokens and unsafe branch names", async () => {
  const manifest = { format: "pulse.recursive-learning.dataset.v5", samples: [] };
  await assert.rejects(() => publishExperimentReport({
    repository: "owner/repo", branch: "pulse-black-hole-foundation", token: "", manifest
  }), /Fine-grained token/);
  await assert.rejects(() => publishExperimentReport({
    repository: "owner/repo", branch: "../main", token: "github_pat_test_secret", manifest
  }), /Укажи существующую ветку GitHub/);
});


test("Cloud Trainer offloads image validation and caches its application shell", async () => {
  const html = await readFile(new URL("./index.html", import.meta.url), "utf8");
  const app = await readFile(new URL("./pulse-laptop-trainer.mjs", import.meta.url), "utf8");
  const hf = await readFile(new URL("./pulse-huggingface-intake.mjs", import.meta.url), "utf8");
  const worker = await readFile(new URL("./pulse-file-worker.mjs", import.meta.url), "utf8");
  const sw = await readFile(new URL("./pulse-cloud-sw.js", import.meta.url), "utf8");
  const runtime = await readFile(new URL("./pulse-cloud-runtime.mjs", import.meta.url), "utf8");
  const dashboard = await readFile(new URL("./pulse-cloud-dashboard.mjs", import.meta.url), "utf8");
  assert.match(html, /manifest\.webmanifest/);
  assert.match(html, /pulse-cloud-runtime\.mjs/);
  assert.match(app, /new Worker\(/);
  assert.match(app, /ImageValidationPool/);
  assert.match(app, /inspectCandidate/);
  assert.match(worker, /createImageBitmap/);
  assert.match(worker, /crypto\.subtle\.digest/);
  assert.match(hf, /pulsePrepared/);
  assert.match(sw, /caches\.open/);
  assert.match(sw, /respondWith/);
  assert.match(runtime, /serviceWorker\.register/);
  assert.match(dashboard, /setTimeout\(\(\)=>/);
});
