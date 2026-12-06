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

/**
 * Pick the player among the persons: the biggest (closest), penalized a
 * little by the distance from the middle of the picture.
 */
export function pickPlayer(poses: readonly Pose[], threshold: number, frameWidth: number): Pose | null {
  let best: Pose | null = null;
  let bestScore = Number.NEGATIVE_INFINITY;
  const middle = 0.5 * frameWidth;
  for (const pose of poses) {
    const head = headOf(pose, threshold);
    const unit = unitOf(pose, threshold);
    if (head === null || unit === null) {
      continue;
    }
    const offCenter = Math.abs(head.x - middle) / frameWidth;
    const score = unit * (1 - 0.5 * offCenter);
    if (score > bestScore) {
      bestScore = score;
      best = pose;
    }
  }
  return best;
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
