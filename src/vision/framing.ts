// Is the player where the camera sees them well? The move classifier reads the
// head, the shoulders, the arms and the hips, and measures everything in units
// of the torso (the middle of the shoulders to the middle of the hips). In the
// recordings it was trained on, the torso is 0.25–0.6 of the height of the
// picture (a kid 2.5–3 m away about 0.3, an adult 0.3–0.4), the head in the
// picture, the shoulders around its middle. Too close, the head or the hips
// leave the picture; too far, the arms are a few pixels long and jitter.

import type { Region } from "./pose";

export type Framing = "none" | "ok" | "closer" | "farther" | "center";

const SCORE = 0.3;
const NOSE = 0;
const EYES = [1, 2];
const SHOULDERS = [5, 6];
const HIPS = [11, 12];

/** The limits, as fractions of the height (the torso, the head) and of the width (across) of the picture. */
export const LIMITS = {
  /** A torso longer than this: too close. */
  longest: 0.55,
  /** Shorter than this: too far (beyond the recordings; a kid at about 4.5 m). */
  shortest: 0.2,
  /** The top of the head above the picture by more than this: too close. */
  headAbove: 0.03,
  /** The middle of the shoulders farther from the middle of the picture than this: off to the side. */
  offCenter: 0.3,
  /** The margin of the hysteresis: once off, the player must come this much (of the limit) inside it to be ok again. */
  margin: 0.1,
};

const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;

/**
 * Judge one pose (17 key points as x, y, score, in the pixels of a picture of width × height).
 * `strict` narrows the limits by the margin of the hysteresis (for a player who is not ok now).
 * With a region (one of two players, see playerRegion), the player is centered in it rather than in the picture.
 */
export function framingOf(keypoints: ArrayLike<number>, width: number, height: number, strict = false, region?: Region): Framing {
  const seen = (i: number) => keypoints[i * 3 + 2] >= SCORE;
  const x = (i: number) => keypoints[i * 3];
  const y = (i: number) => keypoints[i * 3 + 1];
  const shoulders = SHOULDERS.filter(seen);
  const head = seen(NOSE) ? [NOSE] : EYES.filter(seen);
  if (shoulders.length === 0 || head.length === 0) {
    return "none";
  }
  const m = strict ? LIMITS.margin : 0;
  const shoulderY = mean(shoulders.map(y));
  const headY = mean(head.map(y));
  // NOTE: The top of the head is about as far above the nose as the nose is above the shoulders.
  const top = headY - 0.9 * Math.max(0, shoulderY - headY);
  if (top < -LIMITS.headAbove * (1 - m) * height) {
    return "farther";
  }
  const hips = HIPS.filter(seen);
  // NOTE: The head and the shoulders, but no hips: they are below the picture.
  if (hips.length === 0) {
    return "farther";
  }
  const torso = (mean(hips.map(y)) - shoulderY) / height;
  if (torso > LIMITS.longest * (1 - m)) {
    return "farther";
  }
  if (torso < LIMITS.shortest * (1 + m)) {
    return "closer";
  }
  const x0 = region?.x0 ?? 0;
  const across = (region?.x1 ?? width) - x0;
  if (Math.abs((mean(shoulders.map(x)) - x0) / across - 0.5) > LIMITS.offCenter * (1 - m)) {
    return "center";
  }
  return "ok";
}

/** How long the players stand well before a fight which starts by itself, in seconds. */
export const STAND_HOLD = 1.5;
/** After this long in the picture, though not well (a small room, say), it starts all the same, in seconds. */
export const STAND_PATIENCE = 10;

/** Before a fight which starts by itself: whether all the players stepped back from the computer to where they box. */
export class StandingBy {
  private okSince: number | null = null;
  private seenSince: number | null = null;

  /** Take the framing of every player at the time `t`; give whether to start. */
  update(t: number, framings: readonly Framing[]): boolean {
    this.okSince = framings.every((f) => f === "ok") ? (this.okSince ?? t) : null;
    this.seenSince = framings.every((f) => f !== "none") ? (this.seenSince ?? t) : null;
    return (this.okSince !== null && t - this.okSince >= STAND_HOLD) || (this.seenSince !== null && t - this.seenSince >= STAND_PATIENCE);
  }
}

/**
 * The framing over time: it changes only after the new verdict held for a while, so that the hint does not flicker
 * at a limit, and a player who was off must come well inside it.
 */
export class FramingTracker {
  framing: Framing = "none";
  private candidate: Framing = "none";
  private since = 0;
  private readonly hold: number;

  constructor(hold = 0.6) {
    this.hold = hold;
  }

  update(t: number, keypoints: ArrayLike<number> | null, width: number, height: number, region?: Region): Framing {
    const verdict = keypoints === null ? "none" : framingOf(keypoints, width, height, this.framing !== "ok", region);
    if (verdict === this.framing) {
      this.candidate = verdict;
      return this.framing;
    }
    if (verdict !== this.candidate) {
      this.candidate = verdict;
      this.since = t;
    }
    // NOTE: The first verdict on a player shows at once; the changes after it wait.
    if (this.framing === "none" || t - this.since >= this.hold) {
      this.framing = verdict;
    }
    return this.framing;
  }

  reset(): void {
    this.framing = "none";
    this.candidate = "none";
  }
}
