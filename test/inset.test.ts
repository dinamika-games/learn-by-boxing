import { describe, expect, it } from "vitest";
import { InsetPlacer, insetFits, overFigures, placeInset, type InsetLayout, type Rect } from "../src/inset";

const rect = (left: number, top: number, right: number, bottom: number): Rect => ({ left, top, right, bottom });

/** The widths main.ts would try, from the biggest down in steps of 8 px. */
const widths = (biggest: number, smallest = 80) => Array.from({ length: Math.floor((biggest - smallest) / 8) + 1 }, (_, i) => biggest - 8 * i);

/** A phone held upright: the bars at the top, the card under them, the answers at the bottom, the boxers between. */
function upright(extra: Partial<InsetLayout> = {}): InsetLayout {
  return {
    width: 390,
    height: 844,
    obstacles: [rect(10, 8, 380, 50), rect(110, 62, 280, 210), rect(10, 686, 380, 834)],
    figures: rect(60, 370, 330, 620),
    widths: [192, 160, 128, 96],
    useful: 96,
    aspect: 0.75,
    margin: 8,
    ...extra,
  };
}

/**
 * A laptop or a tablet: the bars at the top, under them the answers left and right in rows of `rowHeight` around the
 * card (on an upright screen under the card), and the boxers where Arena.figuresInFight() has them.
 */
function wide(width: number, height: number, choices: 2 | 4 | 6, rowHeight: number, players: 1 | 2): InsetLayout {
  const obstacles = [rect(0.02 * width, 12, 0.98 * width, 100)];
  const landscape = width >= height;
  const top = landscape ? 100 : 330;
  const column = landscape ? 0.28 * width : 0.45 * width;
  obstacles.push(landscape ? rect(0.31 * width, 100, 0.69 * width, 300) : rect(0.1 * width, 120, 0.9 * width, 320));
  for (let row = 0; row < choices / 2; row++) {
    const y = top + row * (rowHeight + 8);
    obstacles.push(rect(0.02 * width, y, 0.02 * width + column, y + rowHeight), rect(0.98 * width - column, y, 0.98 * width, y + rowHeight));
  }
  const middle = width / 2;
  const figures = landscape
    ? rect(middle - 0.37 * height, 0.36 * height, middle + 0.35 * height, 0.955 * height)
    : rect(middle - 0.19 * height, 0.43 * height, middle + 0.18 * height, 0.735 * height);
  return { width, height, obstacles, figures, widths: widths(players === 2 ? 320 : 256), useful: players === 2 ? 192 : 144, aspect: 0.75, margin: 8 };
}

const overlaps = (a: { x: number; y: number; w: number; h: number }, b: Rect) =>
  a.x < b.right && a.x + a.w > b.left && a.y < b.bottom && a.y + a.h > b.top;

describe("the miniature of the camera", () => {
  it("covers nothing the player reads or taps, and none of the boxers where there is room", () => {
    const layout = upright();
    const place = placeInset(layout)!;
    expect(place).not.toBeNull();
    expect(insetFits(place, layout)).toBe(true);
    for (const o of layout.obstacles) {
      expect(overlaps(place, o)).toBe(false);
    }
    expect(overlaps(place, layout.figures!)).toBe(false);
  });

  it("takes the biggest size which fits beside the card and above the boxers", () => {
    // NOTE: From the card (210, and 8 px of room) to the boxers (370) there are 152 px: 192 wide (144 high) fits.
    const place = placeInset(upright())!;
    expect(place.w).toBe(192);
    expect(place.y).toBeGreaterThanOrEqual(218);
  });

  const screens: [string, number, number][] = [
    ["a laptop", 1280, 800],
    ["a small laptop", 1366, 768],
    ["a big screen", 1920, 1080],
    ["a tablet, sideways", 1180, 820],
    ["a tablet, upright", 820, 1180],
  ];
  for (const [name, width, height] of screens) {
    for (const players of [1, 2] as const) {
      for (const choices of [2, 4, 6] as const) {
        it(`covers neither the answers nor the boxers on ${name}, ${players} playing, ${choices} answers`, () => {
          const layout = wide(width, height, choices, 90, players);
          const place = placeInset(layout)!;
          expect(insetFits(place, layout)).toBe(true);
          expect(overFigures(place, layout.figures)).toBe(0);
          expect(place.w).toBeGreaterThanOrEqual(layout.useful);
        });
      }
    }
  }

  it("covers the boxers rather than the answers or than shrinking out of use, and the least of them", () => {
    for (const players of [1, 2] as const) {
      const layout = wide(1024, 768, 4, 170, players);
      // NOTE: The boxers fill the width under the answers but for 60 px.
      layout.figures = rect(60, 280, 964, 730);
      const place = placeInset(layout)!;
      expect(insetFits(place, layout)).toBe(true);
      expect(place.w).toBe(layout.useful);
      // NOTE: At the edge and at the bottom, where the least of it is over them.
      expect(place.x).toBe(8);
      expect(place.y + place.h).toBe(760);
    }
  });

  it("covers the least of the boxers where it cannot help covering them", () => {
    // NOTE: The boxers from 300 down: the panel goes as high as it can, right under the card.
    const layout = upright({ figures: rect(0, 300, 390, 844), widths: [192], useful: 192 });
    expect(placeInset(layout)!.y).toBe(218);
  });

  it("is smaller than useful only where nothing bigger is off the answers", () => {
    // NOTE: A phone held sideways: 78 px are left under the answers.
    const layout = upright({ width: 844, height: 390, obstacles: [rect(8, 8, 836, 296)], figures: rect(300, 140, 540, 375), widths: [160, 128, 96, 88, 80] });
    const place = placeInset(layout)!;
    expect(place.w).toBe(96);
    layout.obstacles = [rect(8, 8, 836, 312)];
    expect(placeInset(layout)!.w).toBe(80);
  });

  it("is nowhere when nothing fits", () => {
    expect(placeInset(upright({ obstacles: [rect(0, 0, 390, 844)] }))).toBeNull();
    expect(new InsetPlacer().place(upright({ obstacles: [rect(0, 0, 390, 844)] }))).toBeNull();
  });
});

describe("the miniature of the camera, from question to question", () => {
  it("stays while the answers change their height, once it is off the highest", () => {
    const placer = new InsetPlacer();
    placer.place(wide(1280, 800, 4, 90, 1));
    const high = wide(1280, 800, 4, 220, 1);
    const place = placer.place(high)!;
    expect(insetFits(place, high)).toBe(true);
    for (const rowHeight of [90, 150, 220, 100]) {
      expect(placer.place(wide(1280, 800, 4, rowHeight, 1))).toBe(place);
    }
  });

  it("does not move at all while the answers leave it room", () => {
    const placer = new InsetPlacer();
    const place = placer.place(wide(1280, 800, 4, 80, 1));
    expect(placer.place(wide(1280, 800, 4, 130, 1))).toBe(place);
  });

  it("moves off an answer at once, even if only onto the boxers, and off them again when there is room", () => {
    const placer = new InsetPlacer();
    const free = placer.place(wide(1024, 768, 6, 90, 2))!;
    const crowded = wide(1024, 768, 6, 160, 2);
    const place = placer.place(crowded)!;
    expect(place).not.toBe(free);
    expect(insetFits(place, crowded)).toBe(true);
    const later = wide(1024, 768, 6, 90, 2);
    expect(overFigures(placer.place(later)!, later.figures)).toBe(0);
  });

  it("is placed anew after a reset", () => {
    const placer = new InsetPlacer();
    placer.place(wide(1280, 800, 4, 90, 1));
    placer.reset();
    const layout = wide(820, 1180, 4, 90, 1);
    expect(placer.place(layout)).toEqual(placeInset(layout));
  });
});
