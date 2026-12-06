// Copy the WebAssembly of ONNX Runtime next to the page, so that the game
// never fetches it from a CDN and works offline (the vision worker points
// ONNX Runtime at public/ort/).
import { copyFileSync, mkdirSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const source = join(root, "node_modules", "onnxruntime-web", "dist");
const target = join(root, "public", "ort");
mkdirSync(target, { recursive: true });
// NOTE: All the builds: the plain one for the CPU, and those the WebGPU backend loads.
for (const name of readdirSync(source).filter((n) => /^ort-wasm-simd-threaded.*\.(mjs|wasm)$/.test(n))) {
  copyFileSync(join(source, name), join(target, name));
}
console.log(`Copied ONNX Runtime Web to ${target}`);
