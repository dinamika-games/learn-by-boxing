import { describe, expect, it } from "vitest";
import { mistake } from "../src/game/coach";

describe("how to box", () => {
  it("says which punch came instead, and how to tell them apart", () => {
    expect(mistake("uppercut_left", "hook_left")).toBe("That went up: LEFT UPPERCUT. For a hook, keep the elbow up and swing round from the side.");
    expect(mistake("hook_right", "straight_right")).toBe("That came round: RIGHT HOOK. For a jab, punch straight at the camera.");
  });

  it("says when only the hand was wrong", () => {
    expect(mistake("hook_right", "hook_left")).toBe("Good punch, wrong hand: use your left hand.");
    expect(mistake("straight_left", "straight_right")).toBe("Good punch, wrong hand: use your right hand.");
  });
});
