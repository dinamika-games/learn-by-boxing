import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { GradientBoostedTrees } from "../src/vision/gbt";
import { MoveClassifier } from "../src/vision/moveClassifier";
import { MoveFeatures } from "../src/vision/moveFeatures";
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

  it("narrowed to the punches of a level, decides among them, and counts a punch held half for a kick", () => {
    // NOTE: A model which also knows kicks and ducks (as the first one did), whatever the model of the game is now.
    const classes = ["none", "straight_left", "straight_right", "hook_left", "hook_right", "uppercut_left", "uppercut_right", "kick_left", "kick_right", "duck"];
    const offsets = [0, 0.1, 0.2, 0.3];
    const featureCount = new MoveFeatures(offsets).count;
    const classifier = new MoveClassifier(classes, offsets, { classCount: classes.length, featureCount, predict: () => {} } as unknown as GradientBoostedTrees);
    const c = (name: string) => classifier.classes.indexOf(name);
    const probs = (values: Record<string, number>) => {
      const p = new Float32Array(classifier.classes.length);
      for (const [k, v] of Object.entries(values)) p[c(k)] = v;
      return p;
    };
    const run = (frames: Record<string, number>[]) => {
      const fired: { name: string }[] = [];
      frames.forEach((f, i) => classifier.decide(10 * runs + i * 0.05, probs(f), fired as any));
      runs++;
      return fired.map((m) => m.name);
    };
    let runs = 1;
    const upper: Record<string, number>[] = [
      { uppercut_left: 0.3, kick_left: 0.3 },
      { uppercut_left: 0.35, kick_left: 0.4 },
      { uppercut_left: 0.4, kick_left: 0.35 },
      { uppercut_left: 0.3, kick_left: 0.3 },
      { uppercut_left: 0.3, kick_left: 0.3 },
      {},
    ];
    // NOTE: All the moves: no class reaches 0.5, so nothing fires.
    expect(run(upper)).toEqual([]);
    classifier.setAllowed(["hook_left", "hook_right", "uppercut_left", "uppercut_right"]);
    expect(run(upper)).toEqual(["uppercut_left"]);
    // NOTE: A jab in a level of 4 answers decides between the hook and the uppercut; a duck never fires.
    expect(run([{ straight_left: 0.7, hook_left: 0.2 }, { straight_left: 0.8, hook_left: 0.15 }, {}, {}, {}, {}])).toEqual(["hook_left"]);
    expect(run([{ duck: 0.9 }, { duck: 0.9 }, {}, {}, {}, {}])).toEqual([]);
    classifier.setAllowed(null);
    expect(run([{ duck: 0.9 }, {}, {}])).toEqual(["duck"]);
  });
});
