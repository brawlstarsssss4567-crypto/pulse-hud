import test from "node:test";
import assert from "node:assert/strict";
import { publishLaptopBatch, normalizeGitHubToken } from "./pulse-laptop-github-publisher.mjs";
import { runContinuousHuggingFaceIntake } from "./pulse-huggingface-intake.mjs";
function makeGitHubMock({ raceFirstUpdate = false } = {}) {
  const state = { head: "a".repeat(40), calls: [], blobs: [], trees: [], commits: [], patchAttempts: 0, refReads: 0 };
  const response = (ok, status, data) => ({ ok, status, async json() { return data; } });
  const fetchImpl = async (url, options = {}) => {
    const method = options.method || "GET", body = options.body ? JSON.parse(options.body) : null;
    state.calls.push({ url, method, body });
    if (url.endsWith("/git/ref/heads/pulse-black-hole-foundation") && method === "GET") { state.refReads++; return response(true, 200, { object: { sha: state.head } }); }
    if (url.endsWith("/git/refs/heads/pulse-black-hole-foundation") && method === "PATCH") {
      state.patchAttempts++;
      if (raceFirstUpdate && state.patchAttempts === 1) { state.head = "c".repeat(40); return response(false, 422, { message: "is at a newer commit than expected" }); }
      state.head = body.sha; return response(true, 200, { object: { sha: state.head } });
    }
    if (url.endsWith("/git/blobs") && method === "POST") { state.blobs.push(body); return response(true, 201, { sha: "blob-" + state.blobs.length }); }
    if (url.endsWith("/git/trees") && method === "POST") { state.trees.push(body); return response(true, 201, { sha: "tree-" + state.trees.length }); }
    if (url.endsWith("/git/commits") && method === "POST") { state.commits.push(body); return response(true, 201, { sha: "commit-" + state.commits.length }); }
    if (url.includes("/git/commits/") && method === "GET") { const sha = url.split("/git/commits/")[1]; return response(true, 200, { tree: { sha: "tree-for-" + sha } }); }
    throw new Error("Unexpected GitHub mock request: " + method + " " + url);
  };
  return { state, fetchImpl };
}
function makeImageFile(name = "scene.png", bytes = Uint8Array.from([137,80,78,71,13,10,26,10,1,2,3])) {
  return { name, type: "image/png", size: bytes.byteLength, async arrayBuffer() { return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength); } };
}
function makeItem(path = "images/train/a1-scene.png", source = null) { return { file: makeImageFile(), path, sha256: "a".repeat(64), width: 512, height: 512, ...(source ? { source } : {}) }; }
test("laptop publisher writes images, manifest and attribution under laptop-inbox in one commit", async () => {
  const { state, fetchImpl } = makeGitHubMock();
  const result = await publishLaptopBatch({ repository:"brawlstarsssss4567-crypto/pulse-hud", branch:"pulse-black-hole-foundation", token:"github_pat_exampletoken123", batchId:"desktop-test-batch-001", files:[makeItem()], fetchImpl, now:new Date("2026-12-20T12:00:00.000Z") });
  assert.match(result.root, /^payload\/part4\/training\/laptop-inbox\/desktop-test-batch-001$/);
  assert.equal(result.imageCount,1); assert.equal(result.fileCount,3); assert.equal(state.blobs.length,3); assert.equal(state.trees.length,1); assert.equal(state.commits.length,1); assert.equal(state.patchAttempts,1);
  const paths=state.trees[0].tree.map(entry=>entry.path);
  assert.ok(paths.some(path=>path.endsWith("/images/train/a1-scene.png")));
  assert.ok(paths.some(path=>path.endsWith("/pulse_laptop_manifest.json")));
  assert.ok(paths.some(path=>path.endsWith("/ATTRIBUTION.txt")));
  const manifest=Buffer.from(state.blobs[1].content,"base64").toString("utf8");
  assert.match(manifest,/PULSE DLSS v5 Astra/); assert.match(manifest,/image_training_batch/);
});

test("laptop publisher uploads image blobs with bounded concurrency and preserves manifest order", async () => {
  const { state, fetchImpl } = makeGitHubMock();
  let active = 0;
  let maxActive = 0;
  const delayedFetch = async (url, options = {}) => {
    if (url.endsWith("/git/blobs") && options.method === "POST") {
      active += 1;
      maxActive = Math.max(maxActive, active);
      await new Promise(resolve => setTimeout(resolve, 8));
      try {
        return await fetchImpl(url, options);
      } finally {
        active -= 1;
      }
    }
    return fetchImpl(url, options);
  };
  const files = Array.from({ length: 8 }, (_, index) => {
    const item = makeItem("images/train/scene-" + index + ".png");
    item.file = makeImageFile("scene-" + index + ".png", Uint8Array.from([137, 80, 78, 71, index + 1]));
    item.sha256 = index.toString(16).padStart(64, "0");
    return item;
  });
  const result = await publishLaptopBatch({
    repository: "brawlstarsssss4567-crypto/pulse-hud",
    branch: "pulse-black-hole-foundation",
    token: "github_pat_exampletoken123",
    batchId: "desktop-test-parallel-001",
    files,
    fetchImpl: delayedFetch
  });
  assert.equal(result.imageCount, 8);
  assert.ok(maxActive > 1, "several image uploads should run at the same time");
  assert.ok(maxActive <= 4, "publisher must cap concurrent GitHub requests at four");
  const manifest = JSON.parse(Buffer.from(state.blobs[8].content, "base64").toString("utf8"));
  assert.deepEqual(manifest.samples.map(sample => sample.original_name), files.map(item => item.file.name));
});


test("laptop publisher respects the lower mobile upload concurrency setting", async () => {
  const { fetchImpl } = makeGitHubMock();
  let active = 0;
  let maxActive = 0;
  const delayedFetch = async (url, options = {}) => {
    if (url.endsWith("/git/blobs") && options.method === "POST") {
      active += 1;
      maxActive = Math.max(maxActive, active);
      await new Promise(resolve => setTimeout(resolve, 6));
      try {
        return await fetchImpl(url, options);
      } finally {
        active -= 1;
      }
    }
    return fetchImpl(url, options);
  };
  const files = Array.from({ length: 6 }, (_, index) => {
    const item = makeItem("images/train/mobile-" + index + ".png");
    item.file = makeImageFile("mobile-" + index + ".png", Uint8Array.from([137, 80, 78, 71, index + 1]));
    item.sha256 = index.toString(16).padStart(64, "0");
    return item;
  });
  const result = await publishLaptopBatch({
    repository: "brawlstarsssss4567-crypto/pulse-hud",
    branch: "pulse-black-hole-foundation",
    token: "github_pat_exampletoken123",
    batchId: "desktop-test-mobile-001",
    files,
    uploadConcurrency: 2,
    fetchImpl: delayedFetch
  });
  assert.equal(result.imageCount, 6);
  assert.ok(maxActive > 1, "mobile uploader should still use bounded parallel transfers");
  assert.ok(maxActive <= 2, "mobile uploader must stay within its lower memory-safe limit");
});

test("Hugging Face provenance is written into the manifest with immutable dataset revision", async () => {
  const { state, fetchImpl } = makeGitHubMock();
  const source = {
    provider: "huggingface",
    intake: "huggingface_hub_dataset",
    dataset: "pulse-lab/cc0-webdataset",
    revision: "b".repeat(40),
    license: "cc0-1.0",
    shard: "shard-00001.tar",
    member: "images/scene-01.png"
  };
  await publishLaptopBatch({
    repository:"brawlstarsssss4567-crypto/pulse-hud",
    branch:"pulse-black-hole-foundation",
    token:"github_pat_exampletoken123",
    batchId:"desktop-test-hf-source-001",
    files:[makeItem("images/train/hf-scene.png", source)],
    source:{provider:"huggingface",intake:"huggingface_hub_dataset"},
    fetchImpl
  });
  const manifest = JSON.parse(Buffer.from(state.blobs[1].content,"base64").toString("utf8"));
  assert.equal(manifest.source.provider, "huggingface");
  assert.equal(manifest.samples[0].source.dataset, "pulse-lab/cc0-webdataset");
  assert.equal(manifest.samples[0].source.revision, "b".repeat(40));
  assert.equal(manifest.samples[0].source.license, "cc0-1.0");
  assert.equal(manifest.samples[0].source.shard, "shard-00001.tar");
  const committedPaths = state.trees[0].tree.map(entry => entry.path);
  assert.ok(committedPaths.every(filePath => filePath.startsWith("payload/part4/training/huggingface-inbox/")));
});

test("Hugging Face images without CC0 license are rejected before GitHub writes", async () => {
  const { state, fetchImpl } = makeGitHubMock();
  const source = {
    provider: "huggingface",
    intake: "huggingface_hub_dataset",
    dataset: "pulse-lab/other-dataset",
    revision: "c".repeat(40),
    license: "mit"
  };
  await assert.rejects(() => publishLaptopBatch({
    repository:"brawlstarsssss4567-crypto/pulse-hud",
    branch:"pulse-black-hole-foundation",
    token:"github_pat_exampletoken123",
    batchId:"desktop-test-hf-license-001",
    files:[makeItem("images/train/hf-scene.png", source)],
    fetchImpl
  }), /CC0-1.0/);
  assert.equal(state.calls.length, 0);
});

test("laptop publisher retries after a concurrent branch update without a partial commit", async () => {
  const { state, fetchImpl }=makeGitHubMock({raceFirstUpdate:true});
  const result=await publishLaptopBatch({repository:"brawlstarsssss4567-crypto/pulse-hud",branch:"pulse-black-hole-foundation",token:"github_pat_exampletoken123",batchId:"desktop-test-race-001",files:[makeItem()],fetchImpl,now:new Date("2026-12-20T12:00:00.000Z")});
  assert.equal(result.attempts,2); assert.equal(state.patchAttempts,2); assert.equal(state.commits.length,2); assert.equal(state.commits[1].parents[0],"c".repeat(40));
});
test("laptop publisher rejects path traversal before making GitHub writes", async () => {
  const {state,fetchImpl}=makeGitHubMock();
  await assert.rejects(()=>publishLaptopBatch({repository:"brawlstarsssss4567-crypto/pulse-hud",branch:"pulse-black-hole-foundation",token:"github_pat_exampletoken123",batchId:"desktop-test-path-001",files:[makeItem("images/../escape.png")],fetchImpl}),/Небезопасный путь/);
  assert.equal(state.calls.length,0);
});
test("laptop publisher rejects duplicate content, unsupported formats and oversized files", async () => {
  const {state,fetchImpl}=makeGitHubMock(), duplicate=makeItem("images/train/duplicate.png");
  await assert.rejects(()=>publishLaptopBatch({repository:"brawlstarsssss4567-crypto/pulse-hud",branch:"pulse-black-hole-foundation",token:"github_pat_exampletoken123",batchId:"desktop-test-duplicate-001",files:[duplicate,{...duplicate,path:"images/train/other.png"}],fetchImpl}),/повторяющиеся изображения/);
  const oversized=makeItem(); oversized.file.size=9*1024*1024;
  await assert.rejects(()=>publishLaptopBatch({repository:"brawlstarsssss4567-crypto/pulse-hud",branch:"pulse-black-hole-foundation",token:"github_pat_exampletoken123",batchId:"desktop-test-size-001",files:[oversized],fetchImpl}),/превышает лимит/);
  assert.equal(state.calls.length,0);
});
test("GitHub token normalization removes pasted spaces and rejects malformed tokens",()=>{
  assert.equal(normalizeGitHubToken(" github_pat_example token123 "),"github_pat_exampletoken123");
  assert.throws(()=>normalizeGitHubToken("not-a-token"),/распознан неверно/);
});
function makeContinuousLoader(batchSamples) {
  const files = batchSamples.map((_, index) => ({ path: "shard-" + String(index).padStart(5, "0") + ".tar" }));
  const usedShards = new Set();
  let sessionBytes = 0;
  let index = 0;
  return {
    dataset: "pulse-lab/cc0-webdataset",
    revision: "d".repeat(40),
    license: "cc0-1.0",
    files,
    usedShards,
    get stats() { return { usedShards: usedShards.size, sessionBytes }; },
    async sample() {
      if (index >= batchSamples.length) throw new Error("No more shards");
      const current = index++;
      usedShards.add(files[current].path);
      sessionBytes += 2048;
      return batchSamples[current];
    }
  };
}
function makeHfSample(index) {
  return {
    name: "scene-" + index + ".png",
    memberPath: "images/scene-" + index + ".png",
    shardPath: "shard-" + String(index).padStart(5, "0") + ".tar",
    sha256: String(index).padStart(64, "0"),
    blob: new Blob([new Uint8Array([index])], { type: "image/png" })
  };
}

test("continuous Hugging Face pipeline publishes every batch and continues without extra clicks", async () => {
  const loader = makeContinuousLoader([
    [makeHfSample(1), makeHfSample(2)],
    [makeHfSample(3)]
  ]);
  let queued = 0, commits = 0, addedTotal = 0;
  const result = await runContinuousHuggingFaceIntake({
    loader,
    batchSize: 2,
    addFiles: async files => { queued += files.length; addedTotal += files.length; return files.length; },
    publishBatch: async () => {
      assert.ok(queued > 0);
      const imageCount = queued;
      queued = 0;
      commits++;
      return { success: true, imageCount };
    },
    prepareSample: async sample => ({ name: sample.name, pulseSource: {
      provider: "huggingface", dataset: loader.dataset, revision: loader.revision
    } }),
    waitImpl: async () => {},
    intervalMs: 0
  });
  assert.equal(result.exhausted, true);
  assert.equal(result.imagesPublished, 3);
  assert.equal(result.batchesPublished, 2);
  assert.equal(commits, 2);
  assert.equal(addedTotal, 3);
  assert.equal(queued, 0);
});

test("continuous Hugging Face pipeline fills the configured batch across several TAR shards", async () => {
  const loader = makeContinuousLoader([
    [makeHfSample(11)],
    [makeHfSample(12), makeHfSample(13)]
  ]);
  let queued = 0, commits = 0, publishedSizes = [];
  const result = await runContinuousHuggingFaceIntake({
    loader,
    batchSize: 3,
    addFiles: async files => { queued += files.length; return files.length; },
    publishBatch: async () => {
      publishedSizes.push(queued);
      const imageCount = queued;
      queued = 0;
      commits++;
      return { success: true, imageCount };
    },
    prepareSample: async sample => ({ name: sample.name, pulseSource: {
      provider: "huggingface", dataset: loader.dataset, revision: loader.revision
    } }),
    waitImpl: async () => {},
    intervalMs: 0
  });
  assert.equal(result.exhausted, true);
  assert.equal(result.imagesPublished, 3);
  assert.equal(result.batchesPublished, 1);
  assert.equal(commits, 1);
  assert.deepEqual(publishedSizes, [3]);
});

test("continuous Hugging Face pipeline honors Stop after the current GitHub commit", async () => {
  const controller = new AbortController();
  const loader = makeContinuousLoader([[makeHfSample(7)], [makeHfSample(8)]]);
  let commits = 0;
  const result = await runContinuousHuggingFaceIntake({
    loader,
    batchSize: 1,
    addFiles: async files => files.length,
    publishBatch: async () => {
      commits++;
      controller.abort();
      return { success: true, imageCount: 1 };
    },
    prepareSample: async sample => ({ name: sample.name, pulseSource: {
      provider: "huggingface", dataset: loader.dataset, revision: loader.revision
    } }),
    signal: controller.signal,
    waitImpl: async () => {},
    intervalMs: 0
  });
  assert.equal(result.stopped, true);
  assert.equal(result.imagesPublished, 1);
  assert.equal(result.batchesPublished, 1);
  assert.equal(commits, 1);
  assert.equal(loader.usedShards.size, 1);
});

test("continuous Hugging Face pipeline blocks datasets without CC0 before reading shards", async () => {
  const loader = makeContinuousLoader([[makeHfSample(9)]]);
  loader.license = "mit";
  let reads = 0;
  const originalSample = loader.sample.bind(loader);
  loader.sample = async (...args) => { reads++; return originalSample(...args); };
  await assert.rejects(() => runContinuousHuggingFaceIntake({
    loader, addFiles: async () => 1, publishBatch: async () => true
  }), /CC0-1.0/);
  assert.equal(reads, 0);
});
