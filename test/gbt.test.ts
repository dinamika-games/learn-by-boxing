import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { GradientBoostedTrees } from "../src/vision/gbt";
import { dataPath } from "./helpers";

describe("GradientBoostedTrees", () => {
  it("agrees with XGBoost on the probe model", () => {
    const model = GradientBoostedTrees.fromJson(readFileSync(dataPath("xgboost_probe.json"), "utf8"));
    expect(model.classCount).toBe(4);
    expect(model.featureCount).toBe(8);
    const cases = JSON.parse(readFileSync(dataPath("xgboost_probe_cases.json"), "utf8"));
    const p = new Float32Array(4);
    cases.features.forEach((f: (number | null)[], i: number) => {
      model.predict(Float32Array.from(f.map((x) => (x === null ? NaN : x))), p);
      for (let c = 0; c < 4; c++) {
        expect(p[c]).toBeCloseTo(cases.probabilities[i][c], 5);
      }
    });
  });
});
