// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { newCard, newDeck, newLevel } from "../src/content/model";
import { readSession } from "../src/content/interchange";
import type { Arena } from "../src/game/arena";
import type { Sound } from "../src/game/audio";
import { opponentOf } from "../src/game/characters";
import { Fight, whereOf } from "../src/game/fight";
import { adaptTiming, type InputMode } from "../src/quiz/timing";
import { progressOf } from "../src/storage";

/** A fight of one player, at its first question, with a saved time to answer (if given); its boxers land at once. */
function box(input: InputMode, extraSeconds: number, limit?: number) {
  document.body.innerHTML = '<div id="hud"></div>';
  const hud = document.getElementById("hud")!;
  const deck = newDeck("Numbers");
  deck.extraSeconds = extraSeconds;
  deck.levels[0].choices = 2;
  deck.levels[0].cards = ["one", "two", "three", "four"].map((answer, i) => ({ ...newCard(), prompt: String(i + 1), answer }));
  const session = readSession({ name: "Ana", input });
  const progress = progressOf(session, deck.id);
  if (limit !== undefined) {
    progress.timing[input] = { reaction: limit / 2, limit };
  }
  const boxer = { resetPose: () => {}, headWorld: () => null, hitFlash: () => {}, play: (_: string, landed?: () => void) => landed?.() };
  const arena = { player: boxer, opponent: boxer, setCamera: () => {}, impact: () => {}, ceremony: () => {} };
  const sound = new Proxy({}, { get: () => () => {} });
  const nothing = () => {};
  const fight = new Fight(arena as unknown as Arena, sound as Sound, session, progress, deck, 0, opponentOf(0, 1), nothing, nothing, nothing);
  fight.start();
  vi.advanceTimersByTime(2600);
  const clock = () => {
    fight.update();
    return Number(hud.querySelector(".clock .seconds")!.textContent);
  };
  /** Punch the right answer. */
  const punch = () => {
    const card = deck.levels[0].cards.find((c) => c.prompt === hud.querySelector(".prompt")!.textContent)!;
    const option = [...hud.querySelectorAll<HTMLElement>(".option")].find((el) => el.querySelector(".answer")!.textContent === card.answer)!;
    window.dispatchEvent(new KeyboardEvent("keydown", { code: ["KeyQ", "KeyE"][Number(option.dataset.slot)] }));
  };
  return { fight, hud, progress, clock, punch };
}

describe("the time to answer in a fight of one player", () => {
  let boxed: ReturnType<typeof box>;
  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    boxed.fight.dispose();
    vi.useRealTimers();
  });

  // NOTE: The start, the least and the most of each input (see quiz/timing.ts).
  it.each([
    ["camera", undefined, 8],
    ["camera", 2.2, 2.2],
    ["camera", 20, 20],
    ["keys", undefined, 7],
    ["keys", 1.2, 1.2],
    ["keys", 18, 18],
  ] as const)("has the extra seconds of the deck on top: %s, saved %s", (input, saved, limit) => {
    boxed = box(input, 0, saved);
    expect(boxed.clock()).toBeCloseTo(limit, 1);
    boxed.fight.dispose();
    boxed = box(input, 6, saved);
    expect(boxed.clock()).toBeCloseTo(limit + 6, 1);
  });

  it("adapts as without the extra seconds, and keeps them out of the saved timing", () => {
    boxed = box("keys", 6);
    const before = { ...boxed.progress.timing.keys };
    vi.advanceTimersByTime(1000);
    boxed.punch();
    const after = boxed.progress.timing.keys;
    expect(after.limit).toBeCloseTo(adaptTiming(before, "keys", true, 1).limit, 5);
    expect(after.limit).toBeLessThan(before.limit);
    vi.advanceTimersByTime(1100);
    expect(boxed.clock()).toBeCloseTo(after.limit + 6, 1);
    // NOTE: Too slow, after all the time: it grows from the time without the extra seconds.
    vi.advanceTimersByTime(20_000);
    boxed.fight.update();
    expect(boxed.progress.timing.keys.limit).toBeCloseTo(after.limit * 1.2, 5);
  });

  it("tells a critical punch by the time without the extra seconds", () => {
    // NOTE: 35 % of the 7 s of the start are 2.45 s; of those with the extra seconds, 4.55 s.
    boxed = box("keys", 6);
    vi.advanceTimersByTime(2000);
    boxed.punch();
    expect(boxed.hud.querySelector(".critical")).not.toBeNull();
    boxed.fight.dispose();
    boxed = box("keys", 6);
    vi.advanceTimersByTime(3000);
    boxed.punch();
    expect(boxed.hud.querySelector(".critical")).toBeNull();
  });
});

describe("what is played, under the question", () => {
  it("names the level only if the deck has several", () => {
    const deck = newDeck("Quiz");
    expect(whereOf(deck, 0)).toBe("Quiz");
    deck.levels.push(newLevel());
    expect(whereOf(deck, 1)).toBe("Quiz · LEVEL 2");
  });
});
