// RTMO, the one-stage pose estimator: finds all the persons in the picture.
// See public/models/rtmo/rtmo.json. The inference itself is injected, so that the
// same code runs in the browser and in the tests.

import { KEYPOINT_COUNT, type Frame, type Keypoint, type Pose } from "./pose";

export const RTMO_INPUT_SIZE = 416;
export const RTMO_PAD_VALUE = 114;

export class Letterbox {
  readonly scale: number;
  readonly padX: number;
  readonly padY: number;

  constructor(width: number, height: number, size: number) {
    this.scale = Math.min(size / width, size / height);
    this.padX = (size - width * this.scale) * 0.5;
    this.padY = (size - height * this.scale) * 0.5;
  }

  toFrameX(x: number): number {
    return (x - this.padX) / this.scale;
  }

  toFrameY(y: number): number {
    return (y - this.padY) / this.scale;
  }
}

/**
 * Fit the frame into the planar BGR float input of the model, keeping the
 * aspect ratio, centered and padded with 114 (bilinear, as in the training).
 */
export function rtmoPreprocess(frame: Frame, size: number, target: Float32Array): Letterbox {
  const plane = size * size;
  const box = new Letterbox(frame.width, frame.height, size);
  const { rgba, width, height } = frame;
  const inverse = 1 / box.scale;
  for (let y = 0; y < size; y++) {
    let sy = (y + 0.5 - box.padY) * inverse - 0.5;
    const insideY = sy >= -0.5 && sy <= height - 0.5;
    sy = Math.min(Math.max(sy, 0), height - 1);
    const y0 = Math.trunc(sy);
    const y1 = Math.min(y0 + 1, height - 1);
    const fy = sy - y0;
    const row0 = y0 * width * 4;
    const row1 = y1 * width * 4;
    for (let x = 0; x < size; x++) {
      const index = y * size + x;
      let sx = (x + 0.5 - box.padX) * inverse - 0.5;
      if (!insideY || sx < -0.5 || sx > width - 0.5) {
        target[index] = RTMO_PAD_VALUE;
        target[plane + index] = RTMO_PAD_VALUE;
        target[2 * plane + index] = RTMO_PAD_VALUE;
        continue;
      }
      sx = Math.min(Math.max(sx, 0), width - 1);
      const x0 = Math.trunc(sx);
      const x1 = Math.min(x0 + 1, width - 1);
      const fx = sx - x0;
      for (let c = 0; c < 3; c++) {
        const p00 = rgba[row0 + x0 * 4 + c];
        const p01 = rgba[row0 + x1 * 4 + c];
        const p10 = rgba[row1 + x0 * 4 + c];
        const p11 = rgba[row1 + x1 * 4 + c];
        const p0 = p00 + (p01 - p00) * fx;
        const p1 = p10 + (p11 - p10) * fx;
        // NOTE: MMPose loads with OpenCV, so the model expects BGR: R goes last.
        target[(2 - c) * plane + index] = p0 + (p1 - p0) * fy;
      }
    }
  }
  return box;
}

/** Decode the outputs "dets" ([1, N, 5]) and "keypoints" ([1, N, 17, 3]) into poses in frame pixels. */
export function rtmoDecode(
  dets: Float32Array,
  keypoints: Float32Array,
  box: Letterbox,
  personThreshold = 0.3,
): Pose[] {
  const persons = Math.floor(dets.length / 5);
  if (keypoints.length !== persons * KEYPOINT_COUNT * 3) {
    throw new Error(`Expected ${persons * KEYPOINT_COUNT * 3} key point values, but got ${keypoints.length}.`);
  }
  const result: Pose[] = [];
  for (let p = 0; p < persons; p++) {
    const score = dets[5 * p + 4];
    if (score < personThreshold) {
      continue;
    }
    const points: Keypoint[] = [];
    for (let k = 0; k < KEYPOINT_COUNT; k++) {
      const i = (p * KEYPOINT_COUNT + k) * 3;
      points.push({ x: box.toFrameX(keypoints[i]), y: box.toFrameY(keypoints[i + 1]), score: keypoints[i + 2] });
    }
    result.push({
      keypoints: points,
      box: {
        x0: box.toFrameX(dets[5 * p]),
        y0: box.toFrameY(dets[5 * p + 1]),
        x1: box.toFrameX(dets[5 * p + 2]),
        y1: box.toFrameY(dets[5 * p + 3]),
      },
      score,
    });
  }
  return result;
}
