// Turn the stream of body poses into the input of the move classifier, as its
// training computes it; the parity test checks it against the cases which the
// Python of the training made.
//
// The poses are resampled at fixed times back from now (the offsets), by
// linear interpolation, so the frame rate does not matter. Each is relative to
// the middle of the shoulders now, in units of the median torso length over
// the last two seconds. The features are the sequence (oldest first; per time,
// x and y of POINTS), then the lowest confidence of each wrist over the window.

/** The COCO key points we use: nose, shoulders, elbows, wrists, hips, knees. */
export const POINTS = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];

/** How long back the median torso length looks, in seconds. */
export const SCALE_HISTORY = 2.0;

export class MoveFeatures {
  readonly offsets: readonly number[];
  private history: { t: number; pose: Float32Array }[] = [];
  private readonly sample = new Float32Array(51);

  constructor(offsets: readonly number[]) {
    if (offsets.length === 0 || offsets[0] !== 0) {
      throw new Error("The offsets must start at 0 (now).");
    }
    this.offsets = [...offsets];
  }

  get count(): number {
    return this.offsets.length * POINTS.length * 2 + 2;
  }

  get ready(): boolean {
    return this.history.length > 0;
  }

  reset(): void {
    this.history = [];
  }

  /** Observe the pose (17 key points as x, y, score in pixels) at the time t, after all the earlier ones. */
  observe(t: number, pose: ArrayLike<number>): void {
    if (pose.length < 51) {
      throw new Error(`Expected 17 key points (51 numbers), but got ${pose.length}.`);
    }
    const h = this.history;
    if (h.length > 0 && t <= h[h.length - 1].t) {
      return;
    }
    h.push({ t, pose: Float32Array.from(Array.prototype.slice.call(pose, 0, 51)) });
    const keep = Math.max(SCALE_HISTORY, this.offsets[this.offsets.length - 1]) + 0.5;
    let drop = 0;
    while (drop < h.length - 2 && h[drop + 1].t < t - keep) {
      drop++;
    }
    h.splice(0, drop);
  }

  /** Compute the features of the newest pose; false if there are none. */
  compute(features: Float32Array): boolean {
    const h = this.history;
    if (h.length === 0) {
      return false;
    }
    if (features.length < this.count) {
      throw new Error(`Expected room for ${this.count} features, but got ${features.length}.`);
    }
    const { t: now, pose } = h[h.length - 1];
    const scale = this.bodyScale(now);
    if (!(scale > 0)) {
      return false;
    }
    const shoulderX = Math.fround((pose[15] + pose[18]) / 2);
    const shoulderY = Math.fround((pose[16] + pose[19]) / 2);
    let wristLeft = Number.POSITIVE_INFINITY;
    let wristRight = Number.POSITIVE_INFINITY;
    const sample = this.sample;
    const width = POINTS.length * 2;
    const steps = this.offsets.length;
    for (let step = 0; step < steps; step++) {
      this.interpolate(now - this.offsets[step], sample);
      const row = (steps - 1 - step) * width;
      for (let i = 0; i < POINTS.length; i++) {
        const p = POINTS[i] * 3;
        features[row + 2 * i] = (sample[p] - shoulderX) / scale;
        features[row + 2 * i + 1] = (sample[p + 1] - shoulderY) / scale;
      }
      wristLeft = Math.min(wristLeft, sample[9 * 3 + 2]);
      wristRight = Math.min(wristRight, sample[10 * 3 + 2]);
    }
    features[steps * width] = wristLeft;
    features[steps * width + 1] = wristRight;
    return true;
  }

  private bodyScale(now: number): number {
    const lengths: number[] = [];
    for (const { t, pose } of this.history) {
      if (t < now - SCALE_HISTORY) {
        continue;
      }
      const dx = (pose[15] + pose[18]) / 2 - (pose[33] + pose[36]) / 2;
      const dy = (pose[16] + pose[19]) / 2 - (pose[34] + pose[37]) / 2;
      lengths.push(Math.fround(Math.sqrt(dx * dx + dy * dy)));
    }
    lengths.sort((a, b) => a - b);
    const n = lengths.length;
    return n % 2 === 1 ? lengths[n >> 1] : (lengths[n / 2 - 1] + lengths[n / 2]) / 2;
  }

  private interpolate(at: number, result: Float32Array): void {
    const h = this.history;
    const n = h.length;
    if (n === 1 || at <= h[0].t) {
      result.set(h[0].pose);
      return;
    }
    if (at >= h[n - 1].t) {
      result.set(h[n - 1].pose);
      return;
    }
    let j = n - 2;
    while (j > 0 && h[j].t > at) {
      j--;
    }
    const a = h[j];
    const b = h[j + 1];
    const w = Math.min(Math.max((at - a.t) / Math.max(b.t - a.t, 1e-6), 0), 1);
    for (let i = 0; i < 51; i++) {
      result[i] = a.pose[i] * (1 - w) + b.pose[i] * w;
    }
  }
}
