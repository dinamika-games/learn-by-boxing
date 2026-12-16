// YOLOX-Body-Head-Hand (nano), which finds the hands on every frame, fast,
// for pointing at the buttons; see
// public/models/yolox/yolox_n_body_head_hand.json.
//
// The frame sits in the top-left corner of the input, padded at the bottom and
// the right with 114, in BGR, not normalized. The output has a row per anchor
// point (strides 8, 16 and 32, row-major): cx, cy, w, h (grid-relative),
// objectness, p(body), p(head), p(hand), the sigmoid already applied.

import type { Frame } from "./pose";

export const YOLOX_WIDTH = 320;
export const YOLOX_HEIGHT = 256;
export const YOLOX_PAD_VALUE = 114;
export const YOLOX_STRIDES = [8, 16, 32] as const;
export const YOLOX_ROW = 8;

export enum YoloxClass {
  Body = 0,
  Head = 1,
  Hand = 2,
}

export interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface Detection {
  box: Box;
  score: number;
}

export function anchorCount(width = YOLOX_WIDTH, height = YOLOX_HEIGHT): number {
  return YOLOX_STRIDES.reduce((n, s) => n + (width / s) * (height / s), 0);
}

/** Fit the frame into the top-left corner of the planar BGR input (bilinear, at the pixel centers); give the scale. */
export function yoloxPreprocess(frame: Frame, target: Float32Array, width = YOLOX_WIDTH, height = YOLOX_HEIGHT): number {
  const plane = width * height;
  const { rgba, width: fw, height: fh } = frame;
  const scale = Math.min(width / fw, height / fh);
  const inverse = 1 / scale;
  const contentWidth = fw * scale;
  const contentHeight = fh * scale;
  const xs0 = new Int32Array(width);
  const xs1 = new Int32Array(width);
  const fxs = new Float32Array(width);
  for (let x = 0; x < width; x++) {
    const sx = Math.min(Math.max((x + 0.5) * inverse - 0.5, 0), fw - 1);
    const x0 = Math.trunc(sx);
    xs0[x] = x0 * 4;
    xs1[x] = Math.min(x0 + 1, fw - 1) * 4;
    fxs[x] = sx - x0;
  }
  for (let y = 0; y < height; y++) {
    const insideY = y + 0.5 < contentHeight;
    const sy = Math.min(Math.max((y + 0.5) * inverse - 0.5, 0), fh - 1);
    const y0 = Math.trunc(sy);
    const y1 = Math.min(y0 + 1, fh - 1);
    const fy = sy - y0;
    const row0 = y0 * fw * 4;
    const row1 = y1 * fw * 4;
    for (let x = 0; x < width; x++) {
      const index = y * width + x;
      if (!insideY || x + 0.5 >= contentWidth) {
        target[index] = YOLOX_PAD_VALUE;
        target[plane + index] = YOLOX_PAD_VALUE;
        target[2 * plane + index] = YOLOX_PAD_VALUE;
        continue;
      }
      const fx = fxs[x];
      for (let c = 0; c < 3; c++) {
        const p00 = rgba[row0 + xs0[x] + c];
        const p01 = rgba[row0 + xs1[x] + c];
        const p10 = rgba[row1 + xs0[x] + c];
        const p11 = rgba[row1 + xs1[x] + c];
        const p0 = p00 + (p01 - p00) * fx;
        const p1 = p10 + (p11 - p10) * fx;
        // NOTE: Trained on images loaded with OpenCV: BGR, the red goes to the last plane.
        target[(2 - c) * plane + index] = p0 + (p1 - p0) * fy;
      }
    }
  }
  return scale;
}

export function iou(a: Box, b: Box): number {
  const w = Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0));
  const h = Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));
  const inter = w * h;
  const union = (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - inter;
  return union > 0 ? inter / union : 0;
}

/** Greedily keep the best detections, dropping those which overlap them more than `threshold`. */
export function nms(candidates: Detection[], threshold: number, maxCount: number): Detection[] {
  const kept: Detection[] = [];
  for (const candidate of [...candidates].sort((a, b) => b.score - a.score)) {
    if (kept.length >= maxCount) {
      break;
    }
    if (kept.every((k) => iou(k.box, candidate.box) <= threshold)) {
      kept.push(candidate);
    }
  }
  return kept;
}

/** The detections of a class, in frame pixels, after the non-maximum suppression. */
export function yoloxDecode(
  output: Float32Array,
  scale: number,
  frameWidth: number,
  frameHeight: number,
  classIndex: YoloxClass,
  scoreThreshold: number,
  maxCount = 6,
  width = YOLOX_WIDTH,
  height = YOLOX_HEIGHT,
): Detection[] {
  const expected = anchorCount(width, height) * YOLOX_ROW;
  if (output.length !== expected) {
    throw new Error(`Expected the YOLOX output of ${expected} values, but got ${output.length}.`);
  }
  const inverse = 1 / scale;
  const clampX = (v: number) => Math.min(Math.max(v, 0), frameWidth);
  const clampY = (v: number) => Math.min(Math.max(v, 0), frameHeight);
  const candidates: Detection[] = [];
  let row = 0;
  for (const stride of YOLOX_STRIDES) {
    const gw = width / stride;
    const gh = height / stride;
    for (let gy = 0; gy < gh; gy++) {
      for (let gx = 0; gx < gw; gx++, row++) {
        const o = row * YOLOX_ROW;
        const score = output[o + 4] * output[o + 5 + classIndex];
        if (score < scoreThreshold) {
          continue;
        }
        const cx = (output[o] + gx) * stride * inverse;
        const cy = (output[o + 1] + gy) * stride * inverse;
        const w = Math.exp(output[o + 2]) * stride * inverse;
        const h = Math.exp(output[o + 3]) * stride * inverse;
        const box = { x0: clampX(cx - w / 2), y0: clampY(cy - h / 2), x1: clampX(cx + w / 2), y1: clampY(cy + h / 2) };
        if (box.x1 > box.x0 && box.y1 > box.y0) {
          candidates.push({ box, score });
        }
      }
    }
  }
  return nms(candidates, 0.45, maxCount);
}
