import { describe, expect, it } from "vitest";
import { insetFits, placeInset, type InsetLayout, type Rect } from "../src/inset";

const rect = (left: number, top: number, right: number, bottom: number): Rect => ({ left, top, right, bottom });

/** A phone held upright: the bars at the top, the card under them, the answers at the bottom, the boxers between. */
function upright(extra: Partial<InsetLayout> = {}): InsetLayout {
  return {
    width: 390,
    height: 844,
    obstacles: [rect(10, 8, 380, 50), rect(110, 62, 280, 210), rect(10, 686, 380, 834)],
    figures: rect(60, 370, 330, 620),
    widths: [192, 160, 128, 96],
    aspect: 0.75,
    margin: 8,
    ...extra,
  };
}

const overlaps = (a: { x: number; y: number; w: number; h: number }, b: Rect) =>
  a.x < b.right && a.x + a.w > b.left && a.y < b.bottom && a.y + a.h > b.top;

describe("the miniature of the camera", () => {
  it("covers nothing the player reads or taps, and none of the boxers where there is room", () => {
    const layout = upright();
    const place = placeInset(layout, null)!;
    expect(place).not.toBeNull();
    expect(insetFits(place, layout)).toBe(true);
    for (const o of layout.obstacles) {
      expect(overlaps(place, o)).toBe(false);
    }
    expect(overlaps(place, layout.figures!)).toBe(false);
  });

  it("takes the biggest size which fits beside the card and above the boxers", () => {
    // NOTE: From the card (210, and 8 px of room) to the boxers (370) there are 152 px: 192 wide (144 high) fits.
    const place = placeInset(upright(), null)!;
    expect(place.w).toBe(192);
    expect(place.y).toBeGreaterThanOrEqual(218);
  });

  it("rather covers a little of the boxers than shrinks to nothing", () => {
    const layout = upright({ figures: rect(0, 230, 390, 680) });
    const place = placeInset(layout, null)!;
    expect(place).not.toBeNull();
    expect(insetFits(place, layout)).toBe(true);
  });

  it("covers the least of the boxers where it cannot help covering them", () => {
    // NOTE: The boxers from 300 down: the panel goes as high as it can, right under the card.
    const layout = upright({ figures: rect(0, 300, 390, 844), widths: [192] });
    expect(placeInset(layout, null)!.y).toBe(218);
  });

  it("stays where it is while it still fits and is nearly as good", () => {
    const layout = upright();
    const best = placeInset(layout, null)!;
    const moved = { ...best, y: best.y + 4 };
    expect(placeInset(layout, moved)).toBe(moved);
    // NOTE: Once it covers the card, it moves.
    const onCard = { x: 120, y: 100, w: 96, h: 72 };
    expect(placeInset(layout, onCard)).not.toBe(onCard);
  });

  it("is nowhere when nothing fits", () => {
    expect(placeInset(upright({ obstacles: [rect(0, 0, 390, 844)] }), null)).toBeNull();
  });
});
