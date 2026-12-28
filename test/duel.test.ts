// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { newCard, newId, type Deck } from "../src/content/model";
import { readSession } from "../src/content/interchange";
import type { Arena } from "../src/game/arena";
import type { Sound } from "../src/game/audio";
import { opponentOf } from "../src/game/characters";
import { Duel, type DuelResult } from "../src/game/duel";
import { duelKeyLabelOf, duelKeyMap } from "../src/quiz/punches";
import { mergeStats } from "../src/quiz/quiz";
import { progressOf } from "../src/storage";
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

/** A fight of Ana and Ben on their keys, against the computer (together) or each other; its boxers land at once. */
function box(against: "computer" | "each other", extraSeconds = 0) {
  document.body.innerHTML = '<div id="hud"></div>';
  const hud = document.getElementById("hud")!;
  const cards = ["one", "two", "three", "four"].map((answer, i) => ({ ...newCard(), id: `card-${i}`, prompt: String(i + 1), answer }));
  const level = { id: newId(), title: "Numbers", choices: 2 as const, review: false, cards };
  const deck: Deck = { id: "deck", title: "Numbers", description: "", lang: "", extraSeconds, levels: [level], translations: {}, created: 0, updated: 0 };
  const session = readSession({ name: "Saturday", input: "keys", boxers: [{ name: "Ana" }, { name: "Ben" }] });
  /** The punches thrown, by the side of the boxer. */
  const punches: string[] = [];
  const boxer = (side: string) => ({
    resetPose: () => {},
    headWorld: () => null,
    hitFlash: () => {},
    play: (move: string, landed?: () => void) => {
      if (/^(hook|uppercut|straight)/.test(move)) {
        punches.push(side);
      }
      landed?.();
    },
  });
  const arena = { player: boxer("left"), opponent: boxer("right"), setCamera: () => {}, impact: () => {}, ceremony: vi.fn() };
  const sound = new Proxy({}, { get: () => () => {} });
  const progress = [progressOf(session, "deck", 0), progressOf(session, "deck", 1)];
  const over = vi.fn<(result: DuelResult) => void>();
  const duel = new Duel(
    arena as unknown as Arena,
    sound as Sound,
    [
      { name: "Ana", session, progress: progress[0] },
      { name: "Ben", session, progress: progress[1] },
    ],
    deck,
    0,
    against === "computer" ? opponentOf(0, 1) : null,
    "keys",
    () => {},
    over,
    () => {},
  );
  duel.start();
  vi.advanceTimersByTime(2600);
  /** A player (0 or 1) punches the right answer, or the wrong one, after a moment. */
  const punch = (player: number, right: boolean, after = 100) => {
    vi.advanceTimersByTime(after);
    const prompt = Number(hud.querySelector(".prompt")!.textContent);
    const options = [...hud.querySelectorAll<HTMLElement>(".option")];
    const slot = options.findIndex((el) => (el.querySelector(".answer")!.textContent === cards[prompt - 1].answer) === right);
    window.dispatchEvent(new KeyboardEvent("keydown", { code: [["KeyQ", "KeyE"], ["KeyU", "KeyO"]][player][Number(options[slot].dataset.slot)] }));
  };
  /** On to the next question. */
  const next = () => vi.advanceTimersByTime(2400);
  const width = (side: "player" | "opponent") => parseFloat(hud.querySelector<HTMLElement>(`.bar.${side} .fill`)!.style.width);
  const seen = (player: number) => Object.values(progress[player].stats).reduce((n, stat) => n + stat.seen, 0);
  return { duel, hud, session, progress, punches, over, arena, punch, next, width, seen };
}

describe("a fight of two players", () => {
  let fight: ReturnType<typeof box>;
  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    fight.duel.dispose();
    vi.useRealTimers();
  });

  it("together: shows both names over the one boxer, and the computer's on the right", () => {
    fight = box("computer");
    expect([...fight.hud.querySelectorAll(".fighter.left .member")].map((el) => el.textContent)).toEqual(["1 Ana", "2 Ben"]);
    expect(fight.hud.querySelector(".fighter.right")!.textContent).toContain(opponentOf(0, 1).looks.name);
  });

  it("together: the first punch decides for both, whoever throws it", () => {
    fight = box("computer");
    fight.punch(1, true);
    // NOTE: Too late: the question is decided.
    fight.punch(0, false, 10);
    expect(fight.punches).toEqual(["left"]);
    expect(fight.width("opponent")).toBeLessThan(100);
    expect(fight.width("player")).toBe(100);
    expect([...fight.hud.querySelectorAll(".member.decided")].map((el) => el.textContent)).toEqual(["2 Ben"]);
    // NOTE: Only who answered keeps it in their stats.
    expect([fight.seen(0), fight.seen(1)]).toEqual([0, 1]);
    fight.next();
    expect(fight.hud.querySelector(".member.decided")).toBeNull();
  });

  it("together: a wrong punch of either hurts the boxer they share", () => {
    fight = box("computer");
    fight.punch(0, false);
    expect(fight.hud.querySelector(".banner.miss")!.textContent).toContain("Ana");
    fight.next();
    expect(fight.punches).toEqual(["right"]);
    expect(fight.width("player")).toBeCloseTo(80);
    fight.punch(1, false);
    fight.next();
    expect(fight.punches).toEqual(["right", "right"]);
    expect(fight.width("player")).toBeCloseTo(60);
    expect(fight.width("opponent")).toBe(100);
  });

  it("together: the time up hurts it too, and both keep the miss in their stats", () => {
    fight = box("computer");
    vi.advanceTimersByTime(60000);
    fight.duel.update();
    fight.next();
    expect(fight.punches).toEqual(["right"]);
    expect(fight.width("player")).toBeCloseTo(80);
    expect([fight.seen(0), fight.seen(1)]).toEqual([1, 1]);
  });

  it("together: they win, with a combo of the two, and it opens no level", () => {
    fight = box("computer");
    for (let i = 0; i < 20 && fight.arena.ceremony.mock.calls.length === 0; i++) {
      fight.punch(i % 2, true);
      fight.next();
    }
    expect(fight.arena.ceremony).toHaveBeenCalledWith(fight.arena.player);
    vi.advanceTimersByTime(5000);
    const result = fight.over.mock.calls[0][0];
    expect(result.winner).toBe(0);
    expect(result.together.misses).toBe(0);
    expect(result.together.hits).toBe(result.players[0].hits + result.players[1].hits);
    expect(result.together.bestCombo).toBe(result.together.hits);
    expect(result.players[1].hits).toBeGreaterThan(0);
    expect(fight.progress[0].opened).toBe(1);
  });

  it("together: they lose after five misses, and the time up is the miss of neither alone", () => {
    fight = box("computer");
    for (const player of [0, 1, 0, 1]) {
      fight.punch(player, false);
      fight.next();
    }
    vi.advanceTimersByTime(60000);
    fight.duel.update();
    vi.advanceTimersByTime(6000);
    expect(fight.arena.ceremony).toHaveBeenCalledWith(fight.arena.opponent);
    const result = fight.over.mock.calls[0][0];
    expect(result.winner).toBe(1);
    expect(result.together).toEqual({ hits: 0, misses: 5, bestCombo: 0 });
    expect(result.players.map((p) => p.misses)).toEqual([2, 2]);
  });

  it("sparring: waits for both, and every right answer lands on the other", () => {
    fight = box("each other");
    fight.punch(1, true);
    expect(fight.punches).toEqual([]);
    fight.punch(0, true);
    fight.next();
    expect(fight.punches).toEqual(["right", "left"]);
    expect(fight.width("player")).toBeLessThan(100);
    expect(fight.width("opponent")).toBeLessThan(100);
  });

  /** The longer of the two timings, and the slower player, for the clock. */
  const setLimits = (limits: [number, number]) => limits.forEach((limit, i) => (fight.progress[i].timing.keys = { reaction: limit / 2, limit }));
  const clock = () => {
    fight.duel.update();
    return Number(fight.hud.querySelector(".clock .seconds")!.textContent);
  };

  it.each(["computer", "each other"] as const)("against %s: gives the extra seconds of the deck on top of the longer time of the two", (against) => {
    for (const extra of [0, 6]) {
      fight = box(against, extra);
      expect(clock()).toBeCloseTo(7 + extra, 1);
      setLimits([1.2, 2]);
      vi.advanceTimersByTime(60_000);
      fight.duel.update();
      setLimits([1.2, 2]);
      fight.next();
      expect(clock()).toBeCloseTo(2 + extra, 1);
      if (extra === 0) {
        fight.duel.dispose();
      }
    }
  });

  it.each(["computer", "each other"] as const)("against %s: a punch is critical by the time without the extra seconds", (against) => {
    // NOTE: 35 % of the 7 s of the start are 2.45 s; of those with the extra seconds, 4.55 s.
    for (const [after, critical] of [[2000, true], [3000, false]] as const) {
      fight = box(against, 6);
      fight.punch(0, true, after);
      if (against === "each other") {
        fight.punch(1, false);
      }
      vi.advanceTimersByTime(0);
      expect(fight.hud.querySelector(".critical") !== null).toBe(critical);
      if (critical) {
        fight.duel.dispose();
      }
    }
  });
});
