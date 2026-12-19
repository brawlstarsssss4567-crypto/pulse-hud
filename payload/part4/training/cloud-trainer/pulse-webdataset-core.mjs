const BLOCK = 512;
const DEFAULT_MAX_IMAGE_BYTES = 2 * 1024 * 1024;
const IMAGE_EXTENSIONS = /\.(png|jpe?g|webp|bmp)$/i;

function readString(bytes, start, length) {
  let end = start;
  while (end < start + length && bytes[end] !== 0) end++;
  return new TextDecoder().decode(bytes.subarray(start, end)).trim();
}
function parseOctal(bytes, start, length) {
  const raw = readString(bytes, start, length).replace(/\s/g, "");
  if (!raw) return 0;
  if (!/^[0-7]+$/.test(raw)) return null;
  const value = Number.parseInt(raw, 8);
  return Number.isSafeInteger(value) ? value : null;
}
function isZeroBlock(bytes, start) {
  for (let i = start; i < start + BLOCK; i++) if (bytes[i] !== 0) return false;
  return true;
}
export function parseTarHeader(bytes, offset = 0) {
  if (!(bytes instanceof Uint8Array) || offset < 0 || offset + BLOCK > bytes.length) return null;
  if (isZeroBlock(bytes, offset)) return { zero: true };
  const expected = parseOctal(bytes, offset + 148, 8);
  if (expected === null) return null;
  let actual = 0;
  for (let i = 0; i < BLOCK; i++) actual += i >= 148 && i < 156 ? 32 : bytes[offset + i];
  if (actual !== expected) return null;
  const size = parseOctal(bytes, offset + 124, 12);
  if (size === null || size < 0) return null;
  const name = readString(bytes, offset, 100);
  const prefix = readString(bytes, offset + 345, 155);
  const path = (prefix ? prefix + "/" : "") + name;
  if (!path || path.startsWith("/") || path.split(/[\\/]/).some(part => part === ".." || part === ".")) return null;
  const type = String.fromCharCode(bytes[offset + 156] || 48);
  const magic = readString(bytes, offset + 257, 6);
  return { path, size, type, magic, regular: type === "0" || type === "\0" };
}
export function scanTarWindow(input, absoluteOffset = 0, options = {}) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  const maxImageBytes = Number.isSafeInteger(options.maxImageBytes) ? options.maxImageBytes : DEFAULT_MAX_IMAGE_BYTES;
  const maxEntries = Number.isSafeInteger(options.maxEntries) ? options.maxEntries : 64;
  if (absoluteOffset < 0 || absoluteOffset % BLOCK !== 0) throw new RangeError("TAR window offset must be 512-byte aligned.");
  const found = [];
  let cursor = 0;
  while (cursor + BLOCK <= bytes.length && found.length < maxEntries) {
    const header = parseTarHeader(bytes, cursor);
    if (!header) { cursor += BLOCK; continue; }
    if (header.zero) break;
    const dataStart = absoluteOffset + cursor + BLOCK;
    const dataEnd = dataStart + header.size;
    if (header.regular && IMAGE_EXTENSIONS.test(header.path) && header.size > 0 && header.size <= maxImageBytes) {
      found.push({ path: header.path, size: header.size, dataStart, dataEnd, completeInWindow: dataEnd <= absoluteOffset + bytes.length });
    }
    const next = cursor + BLOCK + Math.ceil(header.size / BLOCK) * BLOCK;
    if (!Number.isSafeInteger(next) || next <= cursor) break;
    cursor = next;
  }
  return found;
}
function safeTarPath(path) {
  if (typeof path !== "string" || !path || path.startsWith("/") || path.includes("\\") ||
      path.split("/").some(part => !part || part === "." || part === "..")) {
    throw new TypeError("Unsafe TAR path: " + String(path));
  }
  if (new TextEncoder().encode(path).length > 100) throw new RangeError("TAR path exceeds the supported 100-byte USTAR name field.");
  return path;
}
function writeAscii(bytes, offset, length, value) {
  const encoded = new TextEncoder().encode(value);
  if (encoded.length > length) throw new RangeError("TAR header field is too long.");
  bytes.set(encoded, offset);
}
function writeOctal(bytes, offset, length, value) {
  const octal = Math.floor(value).toString(8).padStart(length - 1, "0");
  if (octal.length > length - 1) throw new RangeError("TAR numeric field overflow.");
  writeAscii(bytes, offset, length - 1, octal);
  bytes[offset + length - 1] = 0;
}
function makeTarHeader(path, size, mtime = 0) {
  const header = new Uint8Array(BLOCK);
  writeAscii(header, 0, 100, safeTarPath(path));
  writeOctal(header, 100, 8, 0o644);
  writeOctal(header, 108, 8, 0);
  writeOctal(header, 116, 8, 0);
  writeOctal(header, 124, 12, size);
  writeOctal(header, 136, 12, mtime);
  header.fill(32, 148, 156);
  header[156] = 48;
  writeAscii(header, 257, 6, "ustar");
  header[262] = 0;
  writeAscii(header, 263, 2, "00");
  const checksum = header.reduce((sum, byte) => sum + byte, 0);
  const text = checksum.toString(8).padStart(6, "0");
  writeAscii(header, 148, 6, text);
  header[154] = 0;
  header[155] = 32;
  return header;
}
export async function buildTarArchive(entries) {
  if (!Array.isArray(entries) || !entries.length) throw new TypeError("At least one TAR entry is required.");
  const parts = [];
  let total = 1024;
  for (const entry of entries) {
    const path = safeTarPath(entry.path);
    const data = entry.data instanceof Blob ? new Uint8Array(await entry.data.arrayBuffer()) :
      entry.data instanceof Uint8Array ? entry.data :
      entry.data instanceof ArrayBuffer ? new Uint8Array(entry.data) : null;
    if (!data) throw new TypeError("TAR entry data must be Blob, Uint8Array or ArrayBuffer.");
    const header = makeTarHeader(path, data.byteLength, entry.mtime || 0);
    const padding = (BLOCK - (data.byteLength % BLOCK)) % BLOCK;
    parts.push(header, data);
    if (padding) parts.push(new Uint8Array(padding));
    total += BLOCK + data.byteLength + padding;
  }
  parts.push(new Uint8Array(1024));
  const output = new Uint8Array(total);
  let offset = 0;
  for (const part of parts) { output.set(part, offset); offset += part.length; }
  return new Blob([output], { type: "application/x-tar" });
}
export function trainingImagePath(index, sourceName) {
  if (!Number.isSafeInteger(index) || index < 1) {
    throw new RangeError("Training sample index must be a positive safe integer.");
  }
  if (typeof sourceName !== "string" || !sourceName.trim()) {
    throw new TypeError("Source image name must be non-empty text.");
  }
  const basename = sourceName.split(/[\\/]/).pop();
  const match = /\\.([a-z0-9]+)$/i.exec(basename);
  const extension = match ? match[1].toLowerCase() : "";
  if (!["png", "jpg", "jpeg", "webp", "bmp"].includes(extension)) {
    throw new TypeError("Unsupported training image extension: " + (extension || "(none)"));
  }
  return "train/" + String(index).padStart(4, "0") + "." + extension;
}

export const PULSE_TAR_BLOCK_SIZE = BLOCK;
