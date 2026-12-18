import { describe, expect, it } from "vitest";
import { duelKeyLabelOf, duelKeyMap } from "../src/quiz/punches";
import { mergeStats } from "../src/quiz/quiz";
import { BodyPart, inRegion, pickPlayer, playerRegion, type Keypoint, type Pose } from "../src/vision/pose";

/** A person facing the camera, the middle of their head at x (in the pixels of the frame), `size` the shoulders apart. */
function person(x: number, size = 60): Pose {
  const keypoints: Keypoint[] = Array.from({ length: 17 }, () => ({ x, y: 200, score: 0.9 }));
  keypoints[BodyPart.LeftEye] = { x: x + size / 8, y: 100, score: 0.9 };
  keypoints[BodyPart.RightEye] = { x: x - size / 8, y: 100, score: 0.9 };
  keypoints[BodyPart.Nose] = { x, y: 110, score: 0.9 };
  keypoints[BodyPart.LeftEar] = { x: x + size / 4, y: 105, score: 0.9 };
  keypoints[BodyPart.RightEar] = { x: x - size / 4, y: 105, score: 0.9 };
  keypoints[BodyPart.LeftShoulder] = { x: x + size / 2, y: 160, score: 0.9 };
  keypoints[BodyPart.RightShoulder] = { x: x - size / 2, y: 160, score: 0.9 };
  return { keypoints, box: { x0: x - size, y0: 80, x1: x + size, y1: 400 }, score: 0.9 };
}

describe("two players", () => {
  it("each have a half of the picture: the first the left of the mirrored picture, the right of the frame", () => {
    expect(playerRegion(0, 1, 640)).toEqual({ x0: 0, x1: 640 });
    expect(playerRegion(0, 2, 640)).toEqual({ x0: 320, x1: 640 });
    expect(playerRegion(1, 2, 640)).toEqual({ x0: 0, x1: 320 });
  });

  it("are each found in their own half, even when the other is bigger", () => {
    const right = person(480, 50);
    const left = person(150, 90);
    expect(pickPlayer([left, right], 0.5, 640)).toBe(left);
    expect(pickPlayer([left, right], 0.5, 640, playerRegion(0, 2, 640))).toBe(right);
    expect(pickPlayer([left, right], 0.5, 640, playerRegion(1, 2, 640))).toBe(left);
    expect(pickPlayer([left], 0.5, 640, playerRegion(0, 2, 640))).toBeNull();
  });

  it("lose a player who strays far into the half of the other", () => {
    const region = playerRegion(0, 2, 640);
    expect(inRegion(person(480), region, 0.3)).toBe(true);
    expect(inRegion(person(300), region, 0.3)).toBe(true);
    expect(inRegion(person(250), region, 0.3)).toBe(false);
  });

  it("have keys of their own, row by row as on the screen", () => {
    const four = duelKeyMap(4);
    expect(four.KeyQ).toEqual({ player: 0, slot: 0 });
    expect(four.KeyE).toEqual({ player: 0, slot: 1 });
    expect(four.KeyD).toEqual({ player: 0, slot: 3 });
    expect(four.KeyU).toEqual({ player: 1, slot: 0 });
    expect(four.KeyL).toEqual({ player: 1, slot: 3 });
    expect(four.Numpad9).toEqual({ player: 1, slot: 1 });
    expect(four.KeyZ).toBeUndefined();
    expect(four.Digit1).toBeUndefined();
    const six = duelKeyMap(6);
    expect(six.KeyJ).toEqual({ player: 1, slot: 4 });
    expect(six.Period).toEqual({ player: 1, slot: 3 });
    expect(duelKeyLabelOf(6, 3)).toBe("C · .");
  });

  it("merge their stats of the cards: the fresher, and the more trouble", () => {
    const merged = mergeStats(
      { a: { seen: 5, correct: 4, trouble: 0.2 }, b: { seen: 1, correct: 0, trouble: 1 } },
      { a: { seen: 2, correct: 1, trouble: 1.5 } },
    );
    expect(merged.a).toEqual({ seen: 2, correct: 1, trouble: 1.5 });
    expect(merged.b).toEqual({ seen: 1, correct: 0, trouble: 1 });
  });
});
