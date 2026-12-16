// Turn the stream of body poses into the input of the move classifier, as its
// training computes it (move_features in dev/moves/ml/moves_ml.py); the parity
// test checks it against the cases which the Python of the training made.
//
// The poses are resampled at fixed times back from now (the offsets), by
// linear interpolation, so the frame rate does not matter. The spec of the
// model (its moves.json, "features") says which:
//
// * "positions": the poses at the "positions" offsets, relative to the middle
//   of the shoulders now, in units of the median torso length over the last
//   two seconds (oldest first; per time, x and y of POINTS), then the lowest
//   confidence of each wrist over them;
// * "kinematics": the same, then per arm the kinematics over the "kinematics"
//   offsets (the reach, the angle of the elbow, the directions of the arm, the
//   velocity of the wrist and its peak), the statistics of the wrists over the
//   longer "stats" offsets, and the extras (the turn of the trunk, the
//   acceleration of the wrists, the foreshortening of the arms, the distances
//   of the wrists from the face, the other wrist and the other shoulder).
//
// Everything is computed in doubles, as the Python does, and only the result
// is rounded to floats.

/** The COCO key points we use: nose, shoulders, elbows, wrists, hips, knees. */
export const POINTS = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];

/** How long back the median torso length looks, in seconds. */
export const SCALE_HISTORY = 2.0;

export interface FeatureSpec {
  kind: "positions" | "kinematics";
  positions: number[];
  kinematics?: number[];
  stats?: number[];
}

/** Left, right: shoulder, elbow, wrist. */
const ARMS = [
  [5, 7, 9],
  [6, 8, 10],
] as const;

type Window = Float64Array[]; // per step, oldest first: 51 numbers

export class MoveFeatures {
  readonly spec: FeatureSpec;
  readonly count: number;
  private history: { t: number; pose: Float64Array }[] = [];
  private readonly windows: { positions: Window; kinematics: Window; stats: Window };
  private readonly offsets: { positions: number[]; kinematics: number[]; stats: number[] };
  private out = new Float64Array(0);
  private at = 0;

  /** The spec of the features, or (as the first models) the offsets of the positions. */
  constructor(spec: FeatureSpec | readonly number[]) {
    this.spec = isOffsets(spec) ? { kind: "positions", positions: [...spec] } : spec;
    const { kind, positions } = this.spec;
    if (positions.length === 0 || Math.min(...positions) !== 0) {
      throw new Error("The offsets of the positions must include 0 (now).");
    }
    if (kind !== "positions" && kind !== "kinematics") {
      throw new Error(`Unknown kind of features: ${kind}`);
    }
    const oldestFirst = (o: readonly number[] | undefined) => [...(o ?? [])].sort((a, b) => b - a);
    this.offsets = {
      positions: oldestFirst(positions),
      kinematics: kind === "kinematics" ? oldestFirst(this.spec.kinematics) : [],
      stats: kind === "kinematics" ? oldestFirst(this.spec.stats) : [],
    };
    if (kind === "kinematics" && (this.offsets.kinematics.length < 3 || this.offsets.stats.length < 2)) {
      throw new Error("The kinematics need at least 3 offsets, the stats at least 2.");
    }
    const make = (n: number) => Array.from({ length: n }, () => new Float64Array(51));
    this.windows = {
      positions: make(this.offsets.positions.length),
      kinematics: make(this.offsets.kinematics.length),
      stats: make(this.offsets.stats.length),
    };
    const p = this.offsets.positions.length;
    const T = this.offsets.kinematics.length;
    this.count = p * POINTS.length * 2 + 2 + (kind === "kinematics" ? 2 * (11 * T + 2) + 2 * 8 + 2 * T + 2 * (7 * T - 4) : 0);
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
    h.push({ t, pose: Float64Array.from(Array.prototype.slice.call(pose, 0, 51)) });
    const span = Math.max(...this.offsets.positions, ...this.offsets.kinematics, ...this.offsets.stats);
    const keep = Math.max(SCALE_HISTORY, span) + 0.5;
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
    if (this.out.length < this.count) {
      this.out = new Float64Array(this.count);
    }
    this.at = 0;

    // the positions
    const pw = this.sampleAll(now, this.offsets.positions, this.windows.positions);
    const shoulderX = (pose[15] + pose[18]) / 2;
    const shoulderY = (pose[16] + pose[19]) / 2;
    for (const p of pw) {
      for (const i of POINTS) {
        this.push((p[3 * i] - shoulderX) / scale);
        this.push((p[3 * i + 1] - shoulderY) / scale);
      }
    }
    for (const wrist of [9, 10]) {
      let lowest = Number.POSITIVE_INFINITY;
      for (const p of pw) {
        lowest = Math.min(lowest, p[3 * wrist + 2]);
      }
      this.push(lowest);
    }

    if (this.spec.kind === "kinematics") {
      const kw = this.sampleAll(now, this.offsets.kinematics, this.windows.kinematics);
      const sw = this.sampleAll(now, this.offsets.stats, this.windows.stats);
      this.kinematics(kw, this.offsets.kinematics, scale);
      this.wristStats(sw, this.offsets.stats, scale);
      this.extras(kw, this.offsets.kinematics, scale);
    }
    if (this.at !== this.count) {
      throw new Error(`Computed ${this.at} features, but expected ${this.count}.`);
    }
    for (let i = 0; i < this.count; i++) {
      features[i] = this.out[i];
    }
    return true;
  }

  private push(value: number): void {
    this.out[this.at++] = value;
  }

  private kinematics(w: Window, offsets: number[], scale: number): void {
    const T = w.length;
    for (const [s, e, wr] of ARMS) {
      const wrist = wristTrack(w, wr, scale);
      const reach: number[] = [];
      for (const p of w) {
        const x = (p[3 * wr] - p[3 * s]) / scale;
        const y = (p[3 * wr + 1] - p[3 * s + 1]) / scale;
        this.push(x);
        this.push(y);
        reach.push(Math.hypot(x, y));
      }
      for (const r of reach) {
        this.push(r);
      }
      for (const p of w) {
        const ax = p[3 * s] - p[3 * e];
        const ay = p[3 * s + 1] - p[3 * e + 1];
        const bx = p[3 * wr] - p[3 * e];
        const by = p[3 * wr + 1] - p[3 * e + 1];
        this.push((ax * bx + ay * by) / Math.max(Math.hypot(ax, ay) * Math.hypot(bx, by), 1e-6));
      }
      for (const p of w) {
        this.pushUnit(p[3 * wr] - p[3 * e], p[3 * wr + 1] - p[3 * e + 1]);
      }
      for (const p of w) {
        this.pushUnit(p[3 * e] - p[3 * s], p[3 * e + 1] - p[3 * s + 1]);
      }
      const speeds: number[] = [];
      for (let i = 0; i + 1 < T; i++) {
        const dt = offsets[i] - offsets[i + 1];
        const vx = (wrist[2 * i + 2] - wrist[2 * i]) / dt;
        const vy = (wrist[2 * i + 3] - wrist[2 * i + 1]) / dt;
        this.push(vx);
        this.push(vy);
        speeds.push(Math.hypot(vx, vy));
      }
      let peak = 0;
      for (let i = 0; i < speeds.length; i++) {
        this.push(speeds[i]);
        if (speeds[i] > speeds[peak]) {
          peak = i;
        }
      }
      this.push(speeds[peak]);
      this.push(peak);
      this.push(wrist[2 * T - 2] - wrist[0]);
      this.push(wrist[2 * T - 1] - wrist[1]);
      this.push(Math.max(...reach) - Math.min(...reach));
    }
  }

  private wristStats(w: Window, offsets: number[], scale: number): void {
    const T = w.length;
    for (const [, , wr] of ARMS) {
      const wrist = wristTrack(w, wr, scale);
      let sum = 0;
      let peak = Number.NEGATIVE_INFINITY;
      for (let i = 0; i + 1 < T; i++) {
        const speed = Math.hypot(wrist[2 * i + 2] - wrist[2 * i], wrist[2 * i + 3] - wrist[2 * i + 1]) / (offsets[i] - offsets[i + 1]);
        sum += speed;
        peak = Math.max(peak, speed);
      }
      this.push(sum / (T - 1));
      this.push(peak);
      const stats = [0, 1].map((c) => {
        let lo = Number.POSITIVE_INFINITY;
        let hi = Number.NEGATIVE_INFINITY;
        let mean = 0;
        for (let i = 0; i < T; i++) {
          const v = wrist[2 * i + c];
          lo = Math.min(lo, v);
          hi = Math.max(hi, v);
          mean += v;
        }
        mean /= T;
        let variance = 0;
        for (let i = 0; i < T; i++) {
          variance += (wrist[2 * i + c] - mean) ** 2;
        }
        return { lo, hi, std: Math.sqrt(variance / T) };
      });
      this.push(stats[0].lo);
      this.push(stats[1].lo);
      this.push(stats[0].hi);
      this.push(stats[1].hi);
      this.push(stats[0].std);
      this.push(stats[1].std);
    }
  }

  private extras(w: Window, offsets: number[], scale: number): void {
    const T = w.length;
    const width = w.map((p) => Math.max(Math.hypot(p[15] - p[18], p[16] - p[19]), 1e-6));
    for (let i = 0; i < T; i++) {
      this.push(width[i] / scale);
    }
    for (let i = 0; i < T; i++) {
      const p = w[i];
      this.push(width[i] / Math.max(Math.hypot(p[33] - p[36], p[34] - p[37]), 1e-6));
    }
    for (let side = 0; side < 2; side++) {
      const [s, e, wr] = ARMS[side];
      const [os, , owr] = ARMS[1 - side];
      const wrist = wristTrack(w, wr, scale);
      const v: number[] = [];
      for (let i = 0; i + 1 < T; i++) {
        const dt = offsets[i] - offsets[i + 1];
        v.push((wrist[2 * i + 2] - wrist[2 * i]) / dt, (wrist[2 * i + 3] - wrist[2 * i + 1]) / dt);
      }
      let peak = Number.NEGATIVE_INFINITY;
      for (let i = 0; i + 2 < T; i++) {
        const dt = offsets[i + 1] - offsets[i + 2];
        const ax = (v[2 * i + 2] - v[2 * i]) / dt;
        const ay = (v[2 * i + 3] - v[2 * i + 1]) / dt;
        this.push(ax);
        this.push(ay);
        peak = Math.max(peak, Math.hypot(ax, ay));
      }
      this.push(peak);
      const arm = w.map(
        (p, i) => (Math.hypot(p[3 * e] - p[3 * s], p[3 * e + 1] - p[3 * s + 1]) + Math.hypot(p[3 * wr] - p[3 * e], p[3 * wr + 1] - p[3 * e + 1])) / width[i],
      );
      for (const a of arm) {
        this.push(a);
      }
      for (let i = 0; i + 1 < T; i++) {
        this.push(arm[i + 1] - arm[i]);
      }
      for (const other of [0, owr, os]) {
        for (const p of w) {
          this.push(Math.hypot(p[3 * wr] - p[3 * other], p[3 * wr + 1] - p[3 * other + 1]) / scale);
        }
      }
    }
  }

  private pushUnit(x: number, y: number): void {
    const n = Math.max(Math.hypot(x, y), 1e-6);
    this.push(x / n);
    this.push(y / n);
  }

  private sampleAll(now: number, offsets: number[], window: Window): Window {
    offsets.forEach((offset, i) => this.interpolate(now - offset, window[i]));
    return window;
  }

  private bodyScale(now: number): number {
    const lengths: number[] = [];
    for (const { t, pose } of this.history) {
      if (t < now - SCALE_HISTORY) {
        continue;
      }
      const dx = (pose[15] + pose[18]) / 2 - (pose[33] + pose[36]) / 2;
      const dy = (pose[16] + pose[19]) / 2 - (pose[34] + pose[37]) / 2;
      lengths.push(Math.sqrt(dx * dx + dy * dy));
    }
    lengths.sort((a, b) => a - b);
    const n = lengths.length;
    return n % 2 === 1 ? lengths[n >> 1] : (lengths[n / 2 - 1] + lengths[n / 2]) / 2;
  }

  private interpolate(at: number, result: Float64Array): void {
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

function isOffsets(spec: FeatureSpec | readonly number[]): spec is readonly number[] {
  return Array.isArray(spec);
}

/** Per step, x and y of the wrist relative to the middle of the shoulders at that step, in body scales. */
function wristTrack(w: Window, wrist: number, scale: number): number[] {
  const out: number[] = [];
  for (const p of w) {
    out.push((p[3 * wrist] - (p[15] + p[18]) / 2) / scale, (p[3 * wrist + 1] - (p[16] + p[19]) / 2) / scale);
  }
  return out;
}
