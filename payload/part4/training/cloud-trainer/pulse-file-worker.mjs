const ALLOWED = new Set(["png", "jpg", "jpeg", "webp", "bmp"]);
const MAX_FILE_BYTES = 8 * 1024 * 1024;
const MAX_PIXELS = 40_000_000;

self.addEventListener("message", async event => {
  const request = event.data || {};
  const id = request.id;
  try {
    const file = request.file;
    if (!(file instanceof Blob) || typeof file.name !== "string") {
      throw new Error("Не удалось передать файл в фоновый поток.");
    }
    const extension = file.name.split(".").pop().toLowerCase();
    if (!ALLOWED.has(extension)) throw new Error("Формат не поддерживается: " + file.name);
    if (file.size <= 0) throw new Error("Файл пустой: " + file.name);
    if (file.size > MAX_FILE_BYTES) throw new Error("Файл больше 8 MiB: " + file.name);

    if (typeof createImageBitmap !== "function") {
      const unsupported = new Error("ImageBitmap недоступен в фоновом потоке.");
      unsupported.code = "WORKER_UNSUPPORTED";
      throw unsupported;
    }
    let width = 0;
    let height = 0;
    let bitmap;
    try {
      bitmap = await createImageBitmap(file);
      width = bitmap.width;
      height = bitmap.height;
    } catch (_) {
      throw new Error("Изображение повреждено или не читается: " + file.name);
    } finally {
      if (bitmap && typeof bitmap.close === "function") bitmap.close();
    }

    if (width < 128 || height < 128) {
      throw new Error("Слишком маленькое изображение (минимум 128×128): " + file.name);
    }
    if (width > 16384 || height > 16384 || width * height > MAX_PIXELS) {
      throw new Error("Слишком большое разрешение (максимум 40 Мп): " + file.name);
    }
    if (!self.crypto || !self.crypto.subtle || typeof self.crypto.subtle.digest !== "function") {
      throw new Error("Для SHA-256 нужен современный браузер с HTTPS.");
    }

    const bytes = await file.arrayBuffer();
    const digest = await self.crypto.subtle.digest("SHA-256", bytes);
    const sha256 = Array.from(new Uint8Array(digest), value => value.toString(16).padStart(2, "0")).join("");
    self.postMessage({ id, ok: true, width, height, sha256 });
  } catch (error) {
    self.postMessage({
      id,
      ok: false,
      error: error && error.message ? String(error.message).slice(0, 300) : "Не удалось проверить изображение.",
      fallback: Boolean(error && error.code === "WORKER_UNSUPPORTED")
    });
  }
});
