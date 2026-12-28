import { readFileSync } from "node:fs";
import { join } from "node:path";
import { strFromU8, unzipSync } from "fflate";
import { describe, expect, it } from "vitest";
import { FramingTracker, STAND_HOLD, STAND_PATIENCE, StandingBy, framingOf, type Framing } from "../src/vision/framing";
import { root } from "./helpers";

const W = 640;
const H = 480;

/** A standing player: the shoulders at `top`, the torso `torso` of the height, the middle of the shoulders at `x`. */
function player({ x = 320, top = 160, torso = 0.32 * H, hips = true, nose = true } = {}): number[] {
  const k = new Array(51).fill(0);
  const set = (i: number, px: number, py: number, score = 0.9) => {
    k[i * 3] = px;
    k[i * 3 + 1] = py;
    k[i * 3 + 2] = score;
  };
  const half = torso * 0.3;
  if (nose) set(0, x, top - torso * 0.35);
  set(1, x - 8, top - torso * 0.4);
  set(2, x + 8, top - torso * 0.4);
  set(5, x + half, top);
  set(6, x - half, top);
  set(9, x + half, top + torso * 0.3);
  set(10, x - half, top + torso * 0.3);
  if (hips) {
    set(11, x + half * 0.7, top + torso);
    set(12, x - half * 0.7, top + torso);
  }
  return k;
}

describe("framing", () => {
  it("is ok for a player of the recordings", () => {
    expect(framingOf(player(), W, H)).toBe("ok");
  });

  it("centers each of two players in their own half", () => {
    const left = { x0: W / 2, x1: W };
    expect(framingOf(player({ x: 480 }), W, H, false, left)).toBe("ok");
    expect(framingOf(player({ x: 330 }), W, H, false, left)).toBe("center");
    expect(framingOf(player({ x: 480 }), W, H)).toBe("ok");
  });

  it("asks a player who is too far to step closer", () => {
    expect(framingOf(player({ torso: 0.15 * H, top: 200 }), W, H)).toBe("closer");
  });

  it("asks a player who is too close to step back", () => {
    expect(framingOf(player({ torso: 0.6 * H, top: 150 }), W, H)).toBe("farther");
    // NOTE: The head out of the picture at the top.
    expect(framingOf(player({ top: 20 }), W, H)).toBe("farther");
    // NOTE: The hips below the picture.
    expect(framingOf(player({ hips: false }), W, H)).toBe("farther");
  });

  it("asks a player at the side to come to the middle", () => {
    expect(framingOf(player({ x: 40 }), W, H)).toBe("center");
    expect(framingOf(player({ x: 600 }), W, H)).toBe("center");
  });

  it("needs the shoulders and the head", () => {
    const k = player();
    k[5 * 3 + 2] = 0;
    k[6 * 3 + 2] = 0;
    expect(framingOf(k, W, H)).toBe("none");
  });

  it("changes only after a verdict held, with a margin to come back", () => {
    const tracker = new FramingTracker(0.6);
    expect(tracker.update(0, player(), W, H)).toBe("ok");
    const far = player({ torso: 0.19 * H, top: 200 });
    expect(tracker.update(0.1, far, W, H)).toBe("ok");
    expect(tracker.update(0.8, far, W, H)).toBe("closer");
    // NOTE: Just inside the limit is not enough to be ok again.
    const edge = player({ torso: 0.21 * H, top: 200 });
    expect(tracker.update(1.0, edge, W, H)).toBe("closer");
    expect(tracker.update(2.0, edge, W, H)).toBe("closer");
  });

  it("finds the kids of the recordings where they should be", () => {
    const zip = unzipSync(readFileSync(join(root, "test_data", "music-game-kid1-20261208-130210.zip")));
    const name = Object.keys(zip).find((n) => n.endsWith(".poses.jsonl"))!;
    const poses = strFromU8(zip[name])
      .split("\n")
      .filter((line) => line.trim() !== "")
      .map((line) => JSON.parse(line).pose as number[] | null)
      .filter((pose): pose is number[] => pose !== null);
    const ok = poses.filter((pose) => framingOf(pose, W, H) === "ok").length;
    expect(ok / poses.length).toBeGreaterThan(0.98);
  });
});

describe("standing by before a fight which starts by itself", () => {
  /** When it starts, with the framings of the players at each time (in steps of 0.1 s); null: not within a minute. */
  const start = (framings: (t: number) => Framing[]): number | null => {
    const standing = new StandingBy();
    for (let i = 0; i < 600; i++) {
      if (standing.update(i / 10, framings(i / 10))) {
        return i / 10;
      }
    }
    return null;
  };

  it("starts once the player has stood well for a moment", () => {
    expect(start(() => ["ok"])).toBeCloseTo(STAND_HOLD);
    expect(start((t) => [t < 4 ? "farther" : "ok"])).toBeCloseTo(4 + STAND_HOLD);
    expect(start((t) => [t < 1 ? "ok" : t < 3 ? "none" : "ok"])).toBeCloseTo(3 + STAND_HOLD);
  });

  it("waits for both of two players", () => {
    expect(start((t) => ["ok", t < 5 ? "none" : "ok"])).toBeCloseTo(5 + STAND_HOLD);
    expect(start(() => ["ok", "none"])).toBeNull();
  });

  it("starts after a while with a player who cannot stand well, but never without one", () => {
    expect(start(() => ["farther"])).toBeCloseTo(STAND_PATIENCE);
    expect(start(() => ["none"])).toBeNull();
  });
});
