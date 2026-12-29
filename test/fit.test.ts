// How far the answers shrink until they fit their buttons (see fitAnswers in game/fight.ts).

import { describe, expect, it } from "vitest";
import { fitScale } from "../src/game/fight";

describe("the scale at which the answers fit", () => {
  it("leaves alone what fits", () => {
    const tried: number[] = [];
    expect(fitScale((s) => tried.push(s) > 0)).toBe(1);
    expect(tried).toEqual([1]);
  });

  it("is the largest at which they fit", () => {
    expect(fitScale((s) => 300 * s <= 230)).toBe(0.75);
    expect(fitScale((s) => 300 * s <= 285)).toBe(0.95);
  });

  it("goes down to the least, but not below", () => {
    expect(fitScale((s) => s <= 0.5)).toBe(0.5);
    const tried: number[] = [];
    expect(fitScale((s) => tried.push(s) < 0, 0.8, 0.1)).toBeNull();
    expect(tried).toEqual([1, 0.9, 0.8]);
  });
});
