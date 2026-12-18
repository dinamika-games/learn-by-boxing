// The body pose: the 17 COCO key points. Pure TypeScript, no browser
// dependencies, so that the tests run it in Node.

export const KEYPOINT_COUNT = 17;

export enum BodyPart {
  Nose = 0,
  LeftEye = 1,
  RightEye = 2,
  LeftEar = 3,
  RightEar = 4,
  LeftShoulder = 5,
  RightShoulder = 6,
  LeftElbow = 7,
  RightElbow = 8,
  LeftWrist = 9,
  RightWrist = 10,
  LeftHip = 11,
  RightHip = 12,
  LeftKnee = 13,
  RightKnee = 14,
  LeftAnkle = 15,
  RightAnkle = 16,
}

/** A frame of the camera: RGBA8 row by row (as canvas ImageData gives it), not mirrored. */
export interface Frame {
  readonly rgba: Uint8ClampedArray | Uint8Array;
  readonly width: number;
  readonly height: number;
  /** The capture time in seconds. */
  readonly timestamp: number;
}

export interface Keypoint {
  readonly x: number;
  readonly y: number;
  readonly score: number;
}

export interface Box {
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
}

export interface Pose {
  readonly keypoints: Keypoint[];
  readonly box: Box;
  readonly score: number;
}

const HEAD_PARTS = [BodyPart.Nose, BodyPart.LeftEye, BodyPart.RightEye, BodyPart.LeftEar, BodyPart.RightEar];

/** The middle of the confident key points of the head, or null. */
export function headOf(pose: Pose, threshold: number): { x: number; y: number } | null {
  let sx = 0;
  let sy = 0;
  let n = 0;
  for (const part of HEAD_PARTS) {
    const k = pose.keypoints[part];
    if (k.score >= threshold) {
      sx += k.x;
      sy += k.y;
      n++;
    }
  }
  return n === 0 ? null : { x: sx / n, y: sy / n };
}

/** The unit of length of the player: the shoulders, else the ears or the eyes scaled to it. */
export function unitOf(pose: Pose, threshold: number): number | null {
  const distance = (a: BodyPart, b: BodyPart): number | null => {
    const p = pose.keypoints[a];
    const q = pose.keypoints[b];
    if (p.score < threshold || q.score < threshold) {
      return null;
    }
    const d = Math.hypot(p.x - q.x, p.y - q.y);
    return d > 1 ? d : null;
  };
  const shoulders = distance(BodyPart.LeftShoulder, BodyPart.RightShoulder);
  if (shoulders !== null) {
    return shoulders;
  }
  const ears = distance(BodyPart.LeftEar, BodyPart.RightEar);
  if (ears !== null) {
    return ears * 2.2;
  }
  const eyes = distance(BodyPart.LeftEye, BodyPart.RightEye);
  return eyes !== null ? eyes * 4.4 : null;
}

/** A stretch of the picture across, in pixels of the frame: where a player stands. */
export interface Region {
  readonly x0: number;
  readonly x1: number;
}

/**
 * Where each player stands, in the pixels of the frame (not mirrored): one player has the whole picture; of two, the
 * first stands on the left of the mirrored picture (as the players see themselves), which is the right half of the
 * frame, and the second on the right.
 */
export function playerRegion(player: number, players: number, frameWidth: number): Region {
  if (players < 2) {
    return { x0: 0, x1: frameWidth };
  }
  const half = frameWidth / 2;
  return player === 0 ? { x0: half, x1: frameWidth } : { x0: 0, x1: half };
}

/**
 * Pick the player among the persons: the biggest (closest), penalized a
 * little by the distance from the middle of the picture. With a region (one of
 * two players), only the persons whose head is in it, by the distance from its
 * middle.
 */
export function pickPlayer(poses: readonly Pose[], threshold: number, frameWidth: number, region?: Region): Pose | null {
  let best: Pose | null = null;
  let bestScore = Number.NEGATIVE_INFINITY;
  const x0 = region?.x0 ?? 0;
  const width = (region?.x1 ?? frameWidth) - x0;
  const middle = x0 + 0.5 * width;
  for (const pose of poses) {
    const head = headOf(pose, threshold);
    const unit = unitOf(pose, threshold);
    if (head === null || unit === null) {
      continue;
    }
    if (region !== undefined && (head.x < region.x0 || head.x >= region.x1)) {
      continue;
    }
    const offCenter = Math.abs(head.x - middle) / width;
    const score = unit * (1 - 0.5 * offCenter);
    if (score > bestScore) {
      bestScore = score;
      best = pose;
    }
  }
  return best;
}

/**
 * Whether a pose still stands in its region: the middle of its shoulders (else its head) is in it, or out of it by
 * less than the margin (a fraction of the width of the region). A player of two who strays farther into the half of
 * the other is lost, so that the two never follow the same person.
 */
export function inRegion(pose: Pose, region: Region, threshold: number, margin = 0.1): boolean {
  const l = pose.keypoints[BodyPart.LeftShoulder];
  const r = pose.keypoints[BodyPart.RightShoulder];
  let x: number;
  if (l.score >= threshold && r.score >= threshold) {
    x = (l.x + r.x) / 2;
  } else {
    const head = headOf(pose, threshold);
    if (head === null) {
      return true;
    }
    x = head.x;
  }
  const slack = margin * (region.x1 - region.x0);
  return x >= region.x0 - slack && x < region.x1 + slack;
}

/** The pose as 51 numbers: x, y and score of each key point, as the move classifier reads it. */
export function poseNumbers(pose: Pose, target: Float32Array = new Float32Array(51)): Float32Array {
  for (let i = 0; i < KEYPOINT_COUNT; i++) {
    const k = pose.keypoints[i];
    target[i * 3] = k.x;
    target[i * 3 + 1] = k.y;
    target[i * 3 + 2] = k.score;
  }
  return target;
}
