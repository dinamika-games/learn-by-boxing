// RTMPose-t, the top-down pose estimator which follows the player on every
// frame in the box of their previous pose. This is exactly how the poses were
// made on which the move classifier was trained, so keep the two the same.

import { KEYPOINT_COUNT, type Frame, type Keypoint, type Pose } from "./pose";

export const RTMPOSE_WIDTH = 192;
export const RTMPOSE_HEIGHT = 256;

const MEAN = [123.675, 116.28, 103.53];
const STD = [58.395, 57.12, 57.375];

/** Run the network on the input [1, 3, 256, 192]; give simcc_x [1, 17, 384] and simcc_y [1, 17, 512]. */
export type RtmPoseRunner = (input: Float32Array) => Promise<{ simccX: Float32Array; simccY: Float32Array }>;

/** Cut the box out of the frame into the planar RGB input, normalized; nearest pixels, black outside. */
export function rtmposePreprocess(frame: Frame, cx: number, cy: number, w: number, h: number, target: Float32Array): void {
  const plane = RTMPOSE_WIDTH * RTMPOSE_HEIGHT;
  const { rgba, width, height } = frame;
  for (let y = 0; y < RTMPOSE_HEIGHT; y++) {
    const iy = Math.trunc(cy - h / 2 + ((y + 0.5) * h) / RTMPOSE_HEIGHT);
    const insideY = iy >= 0 && iy < height;
    for (let x = 0; x < RTMPOSE_WIDTH; x++) {
      const ix = Math.trunc(cx - w / 2 + ((x + 0.5) * w) / RTMPOSE_WIDTH);
      const index = y * RTMPOSE_WIDTH + x;
      if (!insideY || ix < 0 || ix >= width) {
        for (let c = 0; c < 3; c++) {
          target[c * plane + index] = (0 - MEAN[c]) / STD[c];
        }
        continue;
      }
      const pixel = (iy * width + ix) * 4;
      for (let c = 0; c < 3; c++) {
        target[c * plane + index] = (rgba[pixel + c] - MEAN[c]) / STD[c];
      }
    }
  }
}

function argMax(values: Float32Array, start: number, count: number): number {
  let best = 0;
  for (let i = 1; i < count; i++) {
    if (values[start + i] > values[start + best]) {
      best = i;
    }
  }
  return best;
}

export class RtmPoseTracker {
  /** The key points from which a pose gives the box of the next frame. */
  trackThreshold = 0.4;
  /** The key points from which a pose of RTMO gives the first box. */
  seedThreshold = 0.3;
  /** A box needs at least this many confident key points. */
  minKeypoints = 5;

  private readonly input = new Float32Array(3 * RTMPOSE_WIDTH * RTMPOSE_HEIGHT);
  private cx = Number.NaN;
  private cy = 0;
  private w = 0;
  private h = 0;

  constructor(private readonly run: RtmPoseRunner) {}

  get tracking(): boolean {
    return !Number.isNaN(this.cx);
  }

  seed(pose: Pose): boolean {
    return this.setBox(pose.keypoints, this.seedThreshold);
  }

  lose(): void {
    this.cx = Number.NaN;
  }

  async track(frame: Frame): Promise<Pose | null> {
    if (!this.tracking) {
      return null;
    }
    const { cx, cy, w, h } = this;
    rtmposePreprocess(frame, cx, cy, w, h, this.input);
    const { simccX, simccY } = await this.run(this.input);
    const binsX = RTMPOSE_WIDTH * 2;
    const binsY = RTMPOSE_HEIGHT * 2;
    const keypoints: Keypoint[] = [];
    let x0 = Number.MAX_VALUE;
    let y0 = Number.MAX_VALUE;
    let x1 = -Number.MAX_VALUE;
    let y1 = -Number.MAX_VALUE;
    let scoreSum = 0;
    for (let k = 0; k < KEYPOINT_COUNT; k++) {
      const bx = argMax(simccX, k * binsX, binsX);
      const by = argMax(simccY, k * binsY, binsY);
      const x = cx - w / 2 + ((bx / 2) * w) / RTMPOSE_WIDTH;
      const y = cy - h / 2 + ((by / 2) * h) / RTMPOSE_HEIGHT;
      const score = Math.min(simccX[k * binsX + bx], simccY[k * binsY + by]);
      keypoints.push({ x, y, score });
      scoreSum += score;
      x0 = Math.min(x0, x);
      y0 = Math.min(y0, y);
      x1 = Math.max(x1, x);
      y1 = Math.max(y1, y);
    }
    if (!this.setBox(keypoints, this.trackThreshold)) {
      return null;
    }
    return { keypoints, box: { x0, y0, x1, y1 }, score: scoreSum / KEYPOINT_COUNT };
  }

  private setBox(keypoints: readonly Keypoint[], threshold: number): boolean {
    let x0 = Number.MAX_VALUE;
    let y0 = Number.MAX_VALUE;
    let x1 = -Number.MAX_VALUE;
    let y1 = -Number.MAX_VALUE;
    let count = 0;
    for (const p of keypoints) {
      if (p.score < threshold) {
        continue;
      }
      count++;
      x0 = Math.min(x0, p.x);
      y0 = Math.min(y0, p.y);
      x1 = Math.max(x1, p.x);
      y1 = Math.max(y1, p.y);
    }
    if (count < this.minKeypoints) {
      this.cx = Number.NaN;
      return false;
    }
    let w = (x1 - x0) * 1.25;
    let h = (y1 - y0) * 1.25;
    if (w * RTMPOSE_HEIGHT > h * RTMPOSE_WIDTH) {
      h = (w * RTMPOSE_HEIGHT) / RTMPOSE_WIDTH;
    } else {
      w = (h * RTMPOSE_WIDTH) / RTMPOSE_HEIGHT;
    }
    this.cx = (x0 + x1) / 2;
    this.cy = (y0 + y1) / 2;
    this.w = w;
    this.h = h;
    return true;
  }
}
