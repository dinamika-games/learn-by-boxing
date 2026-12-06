import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { MoveClassifier } from "../src/vision/moveClassifier";
import { modelPath } from "./helpers";

function load(): MoveClassifier {
  const description = JSON.parse(readFileSync(modelPath("moves/moves.json"), "utf8"));
  return MoveClassifier.fromDescription(description, readFileSync(modelPath("moves/moves_xgboost.json"), "utf8"));
}

describe("MoveClassifier", () => {
  it("loads the trained model", () => {
    const classifier = load();
    expect(classifier.classes).toContain("hook_left");
    expect(classifier.classes).toContain("uppercut_right");
  });

  it("decides a strike on the class of the most probability", () => {
    const classifier = load();
    const c = (name: string) => classifier.classes.indexOf(name);
    const probs = (values: Record<string, number>) => {
      const p = new Float32Array(classifier.classes.length);
      for (const [k, v] of Object.entries(values)) p[c(k)] = v;
      return p;
    };
    const fired: { name: string }[] = [];
    classifier.decide(0.0, probs({ straight_left: 0.6 }), fired as any);
    classifier.decide(0.05, probs({ hook_left: 0.8 }), fired as any);
    classifier.decide(0.1, probs({ hook_left: 0.9 }), fired as any);
    expect(fired).toHaveLength(0);
    classifier.decide(0.25, probs({ hook_left: 0.7 }), fired as any);
    expect(fired.map((m) => m.name)).toEqual(["hook_left"]);
  });
});
