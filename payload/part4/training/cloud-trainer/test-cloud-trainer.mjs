import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import {
  buildTarArchive,
  parseTarHeader,
  scanTarWindow,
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
  assert.match(app, /"version": 3/);
  assert.match(app, /pulse\.training\.dataset\.v4/);
  assert.doesNotMatch(app, /localStorage|sessionStorage|indexedDB|document\.cookie/);
  assert.doesNotMatch(app, /PSNR|trainSample|createModel/);
});
