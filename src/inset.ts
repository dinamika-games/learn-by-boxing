// Where the miniature of the camera goes in a fight, the flashcards and "How to box", on every screen: as big as it can,
// never over what the player reads or taps (the card, the answers, the bars, the buttons), and over the boxers only
// where there is no other room. Pure geometry, in CSS pixels; main.ts measures the screen and moves the panel.

export interface Rect {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

/** A place of the panel: its top left corner and its size. */
export interface Place {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface InsetLayout {
  /** The size of the screen. */
  width: number;
  height: number;
  /** What the panel must not cover. */
  obstacles: Rect[];
  /** Where the boxers are, if known: the panel covers them only if it has no other place. */
  figures: Rect | null;
  /** The widths to try, the biggest first; the height is the width times aspect. */
  widths: number[];
  /** The smallest width at which the players still see well how they stand: below it, rather cover the boxers. */
  useful: number;
  /** The height of the panel over its width (3/4 for a picture of 4:3). */
  aspect: number;
  /** The room kept free to the edges of the screen and around every obstacle. */
  margin: number;
}

/** The area of a place over the boxers. */
export function overFigures(place: Place, figures: Rect | null): number {
  if (figures === null) {
    return 0;
  }
  const w = Math.min(place.x + place.w, figures.right) - Math.max(place.x, figures.left);
  const h = Math.min(place.y + place.h, figures.bottom) - Math.max(place.y, figures.top);
  return Math.max(0, w) * Math.max(0, h);
}

/** Whether a place lies on the screen and off every obstacle. */
export function insetFits(place: Place, layout: InsetLayout): boolean {
  const m = layout.margin;
  if (place.x < m - 0.5 || place.y < m - 0.5 || place.x + place.w > layout.width - m + 0.5 || place.y + place.h > layout.height - m + 0.5) {
    return false;
  }
  return layout.obstacles.every(
    (o) => place.x + place.w + m <= o.left || place.x >= o.right + m || place.y + place.h + m <= o.top || place.y >= o.bottom + m,
  );
}

/** How far a place is from the closest obstacle above or beneath it: the answers may grow by that much. */
function clearance(place: Place, obstacles: Rect[]): number {
  return Math.min(
    Infinity,
    ...obstacles.filter((o) => o.left < place.x + place.w && o.right > place.x).map((o) => Math.max(o.top - place.y - place.h, place.y - o.bottom)),
  );
}

/**
 * The place of one width, along the left or the right edge of the screen (the boxers stand in the middle): the least
 * over the boxers, then the farthest from the answers, then the left one. Null if it fits nowhere.
 */
function placeOfWidth(w: number, layout: InsetLayout): Place | null {
  const m = layout.margin;
  const h = w * layout.aspect;
  // NOTE: Every 4 px, and right against every obstacle, the boxers and the edge, where the best places lie.
  const ys = new Set<number>([layout.height - m - h]);
  for (let y = m; y + h <= layout.height - m; y += 4) {
    ys.add(y);
  }
  for (const r of layout.figures === null ? layout.obstacles : [...layout.obstacles, layout.figures]) {
    ys.add(r.bottom + m);
    ys.add(r.top - m - h);
  }
  let best: Place | null = null;
  let bestOver = Infinity;
  let bestClearance = -Infinity;
  for (const x of [m, layout.width - w - m]) {
    for (const y of [...ys].sort((a, b) => a - b)) {
      const place = { x, y, w, h };
      if (!insetFits(place, layout)) {
        continue;
      }
      const over = overFigures(place, layout.figures);
      const clear = clearance(place, layout.obstacles);
      if (over < bestOver || (over === bestOver && clear > bestClearance)) {
        best = place;
        bestOver = over;
        bestClearance = clear;
      }
    }
  }
  return best;
}

/**
 * The best place of the panel: the biggest which is off the boxers, as long as it is of use; else the smallest useful
 * one, which covers the least of the boxers; else (there is not even room for that) the biggest which fits. Null if
 * none does: then the panel must not show.
 */
export function placeInset(layout: InsetLayout): Place | null {
  const useful = layout.widths.filter((w) => w >= layout.useful);
  for (const w of useful) {
    const place = placeOfWidth(w, layout);
    if (place !== null && overFigures(place, layout.figures) === 0) {
      return place;
    }
  }
  for (const w of [...useful.slice(-1), ...layout.widths.filter((w) => w < layout.useful)]) {
    const place = placeOfWidth(w, layout);
    if (place !== null) {
      return place;
    }
  }
  return null;
}

/** The panel of one fight: it stays where it is from one question to the next, unless it would be in the way. */
export class InsetPlacer {
  private current: Place | null = null;
  /** The box around everywhere each obstacle has been: the answers are higher with one question than with another. */
  private seen: Rect[] = [];

  /** Forget the place: another fight, or the screen was resized or turned. */
  reset(): void {
    this.current = null;
    this.seen = [];
  }

  /** The place for the screen as it is now; the obstacles always in the same order. */
  place(layout: InsetLayout): Place | null {
    if (this.seen.length !== layout.obstacles.length) {
      this.seen = layout.obstacles;
    }
    this.seen = layout.obstacles.map((o, i) => {
      const s = this.seen[i];
      return { left: Math.min(o.left, s.left), top: Math.min(o.top, s.top), right: Math.max(o.right, s.right), bottom: Math.max(o.bottom, s.bottom) };
    });
    // NOTE: Off all the answers so far, if that leaves a good place: the panel then does not move back and forth.
    const good = (place: Place | null) => place !== null && place.w >= layout.useful && overFigures(place, layout.figures) === 0;
    let best = placeInset({ ...layout, obstacles: this.seen });
    if (!good(best)) {
      best = placeInset(layout);
    }
    if (this.current === null || best === null || !insetFits(this.current, layout) || !this.stays(this.current, best, layout)) {
      this.current = best;
    }
    return this.current;
  }

  /** Whether the current place, which still fits, is nearly as good as the best one. */
  private stays(current: Place, best: Place, layout: InsetLayout): boolean {
    if (current.w < 0.7 * best.w || (current.w < layout.useful && best.w >= layout.useful)) {
      return false;
    }
    // NOTE: A tenth of the panel more over the boxers is not worth a move, but leaving them altogether is.
    const over = overFigures(best, layout.figures);
    return overFigures(current, layout.figures) <= (over === 0 ? 0 : over + 0.1 * best.w * best.h);
  }
}
