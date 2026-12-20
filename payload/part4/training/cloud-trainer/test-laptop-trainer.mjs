import test from "node:test";
import assert from "node:assert/strict";
import { publishLaptopBatch, normalizeGitHubToken } from "./pulse-laptop-github-publisher.mjs";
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
  assert.match(manifest,/PULSE DLSS v5 Astra/); assert.match(manifest,/laptop_local_training_images/);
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