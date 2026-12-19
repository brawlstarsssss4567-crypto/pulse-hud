import test from "node:test";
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
  assert.match(loader, /parallelDownloads: false/);
  assert.doesNotMatch(loader, /datasets-server\.huggingface\.co|\/rows\?|\/splits\?/);
});

test("cloud UI exports Training Core v4 data, not a fake browser-trained model", async () => {
  const html = await readFile(new URL("./index.html", import.meta.url), "utf8");
  const app = await readFile(new URL("./pulse-cloud-trainer-v2.mjs", import.meta.url), "utf8");
  assert.match(html, /pulse-cloud-trainer-v2\.mjs/);
  assert.match(html, /PULSE TRAINING CORE v4/);
  assert.match(app, /PULSEReconstructionNet/);
  assert.match(app, /version:\s*3/);
  assert.match(app, /pulse\.training\.dataset\.v4/);
  assert.doesNotMatch(app, /localStorage|sessionStorage|indexedDB|document\.cookie/);
  assert.doesNotMatch(app, /PSNR|trainSample|createModel/);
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

test("training archive paths preserve safe source image extensions", () => {
  assert.equal(trainingImagePath(1, "images/tree.jpeg"), "train/0001.jpeg");
  assert.equal(trainingImagePath(12, "nested/forest.WEBP"), "train/0012.webp");
  assert.throws(() => trainingImagePath(1, "image.gif"), /Unsupported training image extension/);
  assert.throws(() => trainingImagePath(0, "image.png"), /positive safe integer/);
});
