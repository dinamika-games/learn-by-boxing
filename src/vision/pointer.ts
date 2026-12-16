// Pointing at the buttons with a hand, from YOLOX alone: the head tells where
// the player is and how large (its height is the unit), and the raised hand
// moves the cursor. The reach of the arm around the head maps onto the whole
// screen, so that the player never has to stretch to the edges of the camera;
// the camera picture behind the dialogues is drawn through the same reach, so
// the hand on the screen is right under the cursor. The picture is mirrored,
// as in a mirror: the hand goes right, the cursor too.

/**
 * The 1 € filter (Casiez, Roussel and Vogel, CHI 2012): a low-pass filter
 * whose cutoff rises with the speed, so that it steadies the jitter of a hand
 * held still, yet follows a quick move with little lag.
 */
export class OneEuroFilter {
  private x: number | null = null;
  private dx = 0;
  private t = 0;

  /**
   * @param minCutoff The cutoff at rest, in Hz: lower steadies more.
   * @param beta How fast the cutoff rises with the speed: higher lags less.
   * @param dCutoff The cutoff of the speed itself, in Hz.
   */
  constructor(
    public minCutoff = 1,
    public beta = 1.5,
    public dCutoff = 1,
  ) {}

  private static alpha(cutoff: number, dt: number): number {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }

  reset(): void {
    this.x = null;
    this.dx = 0;
  }

  /** Filter the value of the time `t` (seconds). */
  filter(t: number, value: number): number {
    if (this.x === null) {
      this.x = value;
      this.dx = 0;
      this.t = t;
      return value;
    }
    const dt = t - this.t;
    if (dt <= 0) {
      return this.x;
    }
    this.t = t;
    const speed = (value - this.x) / dt;
    this.dx += (speed - this.dx) * OneEuroFilter.alpha(this.dCutoff, dt);
    const cutoff = this.minCutoff + this.beta * Math.abs(this.dx);
    this.x += (value - this.x) * OneEuroFilter.alpha(cutoff, dt);
    return this.x;
  }
}

export interface Point {
  /** On the screen, from 0 (left, top) to 1 (right, bottom). */
  x: number;
  y: number;
}

interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  score: number;
}

function boxes(flat: readonly number[]): Box[] {
  const out: Box[] = [];
  for (let i = 0; i + 4 < flat.length; i += 5) {
    out.push({ x0: flat[i], y0: flat[i + 1], x1: flat[i + 2], y1: flat[i + 3], score: flat[i + 4] });
  }
  return out;
}

const cx = (b: Box) => (b.x0 + b.x1) / 2;
const cy = (b: Box) => (b.y0 + b.y1) / 2;

/** The part of the camera picture which maps onto the screen, in pixels of the frame (not mirrored). */
export interface Reach {
  x0: number;
  y0: number;
  w: number;
  h: number;
}

export class HandPointer {
  /** The reach to either side of the head, in heads. */
  reachX = 2.6;
  /** The middle of the reach, below the middle of the head, in heads. */
  reachBelow = 0.9;
  /** The width over the height of the screen: the reach has the same shape, so that the picture is not stretched. */
  aspect = 16 / 9;
  /** How much of the new reach each frame takes: the head jitters, the zoom should not. */
  reachSmoothing = 0.2;
  /** A hand counts as raised above this, below the middle of the head, in heads. */
  raisedBelow = 2.6;
  /** The hand moves at most this far between frames to stay the same, in heads. */
  gate = 1.5;
  /** Keep the head and the hand this long after they were last seen, in seconds. */
  keep = 0.4;
  /** The cursor, steadied by the 1 € filter (on the screen, from 0 to 1). */
  readonly filterX = new OneEuroFilter();
  readonly filterY = new OneEuroFilter();

  /** The reach now, smoothed; null while no head is seen. Draw the camera picture through it, and the hand sits under the cursor. */
  reach: Reach | null = null;

  private head: { box: Box; t: number } | null = null;
  private hand: { x: number; y: number; t: number } | null = null;
  private point: Point | null = null;

  /** Forget the hand (e.g., when the game starts). */
  reset(): void {
    this.filterX.reset();
    this.filterY.reset();
    this.reach = null;
    this.head = null;
    this.hand = null;
    this.point = null;
  }

  /** Take the heads and the hands of a frame (flat x0, y0, x1, y1, score); give the point on the screen, or null. */
  update(t: number, heads: readonly number[], hands: readonly number[]): Point | null {
    // NOTE: The player is the largest head: the nearest to the camera.
    const head = boxes(heads).sort((a, b) => (b.x1 - b.x0) * (b.y1 - b.y0) - (a.x1 - a.x0) * (a.y1 - a.y0))[0];
    if (head !== undefined) {
      this.head = { box: head, t };
    } else if (this.head !== null && t - this.head.t > this.keep) {
      this.head = null;
    }
    if (this.head === null) {
      this.reach = null;
      this.hand = null;
      this.point = null;
      this.filterX.reset();
      this.filterY.reset();
      return null;
    }
    const h = this.head.box;
    const unit = Math.max(1, h.y1 - h.y0);
    const headX = cx(h);
    const headY = cy(h);
    const w = 2 * this.reachX * unit;
    const target: Reach = { x0: headX - w / 2, y0: headY + this.reachBelow * unit - w / this.aspect / 2, w, h: w / this.aspect };
    const k = this.reachSmoothing;
    const r = this.reach;
    this.reach =
      r === null ? target : { x0: r.x0 + (target.x0 - r.x0) * k, y0: r.y0 + (target.y0 - r.y0) * k, w: r.w + (target.w - r.w) * k, h: r.h + (target.h - r.h) * k };

    // NOTE: A raised hand, not the face nor a hand which hangs down.
    const candidates = boxes(hands).filter((b) => {
      const x = cx(b);
      const y = cy(b);
      const onFace = x > h.x0 && x < h.x1 && y > h.y0 && y < h.y1;
      return !onFace && y < headY + this.raisedBelow * unit && Math.abs(x - headX) < (this.reachX + 1) * unit;
    });
    let chosen: Box | undefined;
    if (this.hand !== null) {
      const near = candidates
        .map((b) => ({ b, d: Math.hypot(cx(b) - this.hand!.x, cy(b) - this.hand!.y) }))
        .filter((c) => c.d < this.gate * unit)
        .sort((a, b) => a.d - b.d)[0];
      chosen = near?.b;
    }
    // NOTE: A new hand: the highest one.
    chosen ??= [...candidates].sort((a, b) => cy(a) - cy(b))[0];
    if (chosen !== undefined) {
      this.hand = { x: cx(chosen), y: cy(chosen), t };
    } else if (this.hand !== null && t - this.hand.t > this.keep) {
      this.hand = null;
    }
    if (this.hand === null) {
      this.point = null;
      this.filterX.reset();
      this.filterY.reset();
      return null;
    }

    const reach = this.reach;
    const nx = (this.hand.x - reach.x0) / reach.w;
    const ny = (this.hand.y - reach.y0) / reach.h;
    const clamp = (v: number) => Math.min(1, Math.max(0, v));
    // NOTE: Mirrored: the right of the camera picture is the left of the player.
    const aim = { x: clamp(1 - nx), y: clamp(ny) };
    this.point = { x: this.filterX.filter(t, aim.x), y: this.filterY.filter(t, aim.y) };
    return this.point;
  }
}

/**
 * Sticky buttons: the cursor snaps to the nearest button within reach and
 * stays on it until it clearly leaves; holding still on a button clicks it.
 */
export interface Target {
  /** The rectangle on the screen, in pixels. */
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export function distanceTo(target: Target, x: number, y: number): number {
  const dx = Math.max(target.left - x, 0, x - target.right);
  const dy = Math.max(target.top - y, 0, y - target.bottom);
  return Math.hypot(dx, dy);
}

export class StickyTargets<T extends object> {
  /** The cursor snaps to a button this close, in pixels. */
  magnet = 70;
  /** It lets go only this far away (more than the magnet, so that it does not flicker). */
  release = 130;
  /** Holding on a button this long clicks it, in seconds. */
  dwell = 1.1;

  stuck: T | null = null;
  /** From 0 to 1: how far the click is. */
  progress = 0;

  constructor(private readonly rectOf: (target: T) => Target) {}

  /** Follow the cursor (or null: no hand) over the targets; give the target to click now, if any. */
  update(dt: number, x: number | null, y: number | null, targets: readonly T[]): T | null {
    if (x === null || y === null) {
      this.stuck = null;
      this.progress = 0;
      return null;
    }
    const nearest = targets.map((t) => ({ t, d: distanceTo(this.rectOf(t), x, y) })).sort((a, b) => a.d - b.d)[0];
    let next = this.stuck !== null && targets.includes(this.stuck) ? this.stuck : null;
    if (next !== null) {
      const d = distanceTo(this.rectOf(next), x, y);
      // NOTE: Leave for another button only when the cursor is right on it.
      if (d > this.release || (nearest !== undefined && nearest.t !== next && nearest.d === 0 && d > 0)) {
        next = null;
      }
    }
    if (next === null && nearest !== undefined && nearest.d <= this.magnet) {
      next = nearest.t;
    }
    if (next !== this.stuck) {
      this.stuck = next;
      this.progress = 0;
    }
    if (this.stuck === null) {
      return null;
    }
    this.progress = Math.min(1, this.progress + dt / this.dwell);
    if (this.progress >= 1) {
      const clicked = this.stuck;
      this.stuck = null;
      this.progress = 0;
      return clicked;
    }
    return null;
  }
}
