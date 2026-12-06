import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { MoveFeatures } from "../src/vision/moveFeatures";
import { dataPath } from "./helpers";

describe("MoveFeatures", () => {
  it("computes the same features as the training", () => {
    const cases = JSON.parse(readFileSync(dataPath("move_features_cases.json"), "utf8"));
    const features = new MoveFeatures(cases.offsets);
    expect(features.count).toBe(cases.features[0].length);
    const got = new Float32Array(features.count);
    cases.t.forEach((t: number, frame: number) => {
      features.observe(t, Float32Array.from(cases.poses[frame]));
      expect(features.compute(got)).toBe(true);
      for (let i = 0; i < got.length; i++) {
        expect(Math.abs(Math.fround(cases.features[frame][i]) - got[i])).toBeLessThan(1e-4);
      }
    });
  });
});
