import { readFileSync } from "node:fs";
import { join } from "node:path";
import { PNG } from "pngjs";
import * as ort from "onnxruntime-web";
import type { Frame } from "../src/vision/pose";

export const root = join(__dirname, "..");
export const dataPath = (name: string) => join(root, "test", "data", name);
export const modelPath = (name: string) => join(root, "public", "models", name);

export function loadFrame(name: string, timestamp = 0): Frame {
  const png = PNG.sync.read(readFileSync(dataPath(name)));
  return { rgba: png.data, width: png.width, height: png.height, timestamp };
}

export async function session(name: string): Promise<ort.InferenceSession> {
  ort.env.wasm.numThreads = 1;
  return ort.InferenceSession.create(readFileSync(modelPath(name)));
}
