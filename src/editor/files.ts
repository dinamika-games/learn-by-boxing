// Files: download a text as a file, let the user pick one, and shrink a
// picture into a data URL small enough for the storage.

import { formatNumber, t } from "../i18n";

export function download(name: string, content: string, type: string): void {
  const url = URL.createObjectURL(new Blob([content], { type: `${type};charset=utf-8` }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

const MAX_FILE = 50 * 1024 * 1024;

function choose(accept: string): Promise<File | null> {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = accept;
    input.addEventListener("change", () => resolve(input.files?.[0] ?? null));
    input.addEventListener("cancel", () => resolve(null));
    input.click();
  });
}

/** Let the user pick a text file; null if they cancel. */
export async function pickFile(accept: string): Promise<{ name: string; text: string } | null> {
  const file = await choose(accept);
  if (file === null) {
    return null;
  }
  if (file.size > MAX_FILE) {
    throw new Error(t("files.too_large", { name: file.name, size: formatNumber(file.size / 1024 / 1024) }));
  }
  return { name: file.name, text: await file.text() };
}

/** Let the user pick a file, as bytes; null if they cancel. */
export async function pickBytes(accept: string): Promise<{ name: string; bytes: Uint8Array } | null> {
  const file = await choose(accept);
  if (file === null) {
    return null;
  }
  if (file.size > MAX_FILE) {
    throw new Error(t("files.too_large", { name: file.name, size: formatNumber(file.size / 1024 / 1024) }));
  }
  return { name: file.name, bytes: new Uint8Array(await file.arrayBuffer()) };
}

/** Let the user pick a picture, and shrink it to at most `size` pixels a side, as a data URL; null if they cancel. */
export async function pickImage(size = 480): Promise<string | null> {
  const file = await choose("image/*");
  if (file === null) {
    return null;
  }
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, size / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  canvas.getContext("2d")!.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  const webp = canvas.toDataURL("image/webp", 0.82);
  return webp.startsWith("data:image/webp") ? webp : canvas.toDataURL("image/jpeg", 0.85);
}
