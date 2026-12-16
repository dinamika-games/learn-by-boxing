// Where the miniature of the camera goes on a small screen (a phone): as big as it can, never over what the player
// reads or taps (the card, the answers, the bars, the buttons), and over as little of the boxers as it can. Pure
// geometry, in CSS pixels; main.ts measures the screen and moves the panel.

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
  /** Where the boxers are, if known: the panel covers as little of it as it can. */
  figures: Rect | null;
  /** The widths to try; the height is the width times aspect. */
  widths: number[];
  /** The height of the panel over its width (3/4 for a picture of 4:3). */
  aspect: number;
  /** The room kept free to the edges of the screen and around every obstacle. */
  margin: number;
}

/** How much of the boxers a place covers, from 0 (none) to 1 (it lies wholly on them). */
function covered(place: Place, figures: Rect | null): number {
  if (figures === null) {
    return 0;
  }
  const w = Math.min(place.x + place.w, figures.right) - Math.max(place.x, figures.left);
  const h = Math.min(place.y + place.h, figures.bottom) - Math.max(place.y, figures.top);
  return w > 0 && h > 0 ? (w * h) / (place.w * place.h) : 0;
}

/**
 * How good a place is: bigger is better, but covering the boxers costs much more than size brings (a fifth of the
 * panel over the boxers loses four fifths of its worth).
 */
export function insetScore(place: Place, figures: Rect | null): number {
  return place.w * Math.max(0, 1 - 4 * covered(place, figures));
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

/**
 * The best place of the panel, along the left and the right edge of the screen (the boxers stand in the middle), or
 * null if it fits nowhere. The current place stays while it still fits and is nearly as good as the best (so that
 * the panel does not hop about as the boxers step).
 */
export function placeInset(layout: InsetLayout, current: Place | null): Place | null {
  const m = layout.margin;
  let best: Place | null = null;
  let bestScore = -1;
  for (const w of layout.widths) {
    const h = w * layout.aspect;
    // NOTE: Every 4 px, and right against every obstacle and the boxers, where the best places lie.
    const ys = new Set<number>();
    for (let y = m; y + h <= layout.height - m; y += 4) {
      ys.add(y);
    }
    for (const r of layout.figures === null ? layout.obstacles : [...layout.obstacles, layout.figures]) {
      ys.add(r.bottom + m);
      ys.add(r.top - m - h);
    }
    for (const x of [m, layout.width - w - m]) {
      for (const y of [...ys].sort((a, b) => a - b)) {
        const place = { x, y, w, h };
        if (!insetFits(place, layout)) {
          continue;
        }
        const score = insetScore(place, layout.figures);
        // NOTE: Where every place covers much of the boxers (all worth nothing), the one which covers least.
        if (score > bestScore || (score === bestScore && covered(place, layout.figures) < covered(best!, layout.figures))) {
          best = place;
          bestScore = score;
        }
      }
    }
  }
  if (current !== null && insetFits(current, layout) && insetScore(current, layout.figures) >= 0.9 * bestScore) {
    return current;
  }
  return best;
}
