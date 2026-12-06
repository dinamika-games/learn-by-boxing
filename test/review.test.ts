import { describe, expect, it } from "vitest";
import { readSession } from "../src/content/interchange";
import { newCard, newDeck, newLevel, type Card } from "../src/content/model";
import { gradeOf } from "../src/game/flashcards";
import { INTERVALS, grade, nextCard, reviewCards, reviewCounts, type ReviewState } from "../src/quiz/review";
import { progressOf } from "../src/storage";

function card(prompt: string): Card {
  return { ...newCard(), prompt, answer: prompt.toUpperCase() };
}

describe("flashcards", () => {
  it("grades with the punches: uppercut good, hook ok, jab again", () => {
    expect(gradeOf("uppercut_left")).toBe("good");
    expect(gradeOf("uppercut_right")).toBe("good");
    expect(gradeOf("hook_right")).toBe("ok");
    expect(gradeOf("straight_left")).toBe("again");
    expect(gradeOf("duck")).toBeNull();
  });

  it("spaces the cards: not known soon, roughly later, well after a day, and longer each time", () => {
    const t = 1_000_000;
    const again = grade(undefined, "again", t);
    expect(again.due - t).toBe(INTERVALS.again);
    expect(again.lapses).toBe(1);
    const ok = grade(undefined, "ok", t);
    expect(ok.due - t).toBe(INTERVALS.ok);
    const good = grade(undefined, "good", t);
    expect(good.due - t).toBe(INTERVALS.good);
    const better = grade(good, "good", good.due);
    expect(better.interval).toBeGreaterThan(2 * INTERVALS.good);
    // NOTE: Not knowing it again starts it over, and makes it grow slower.
    const lapse = grade(better, "again", better.due);
    expect(lapse.interval).toBe(INTERVALS.again);
    expect(lapse.ease).toBeLessThan(better.ease);
  });

  it("asks the most overdue card first, then new ones in order, then reviews ahead; never the same twice in a row", () => {
    const [a, b, c, d] = ["a", "b", "c", "d"].map(card);
    const cards = [a, b, c, d];
    const t = 10_000_000;
    const states: Record<string, ReviewState> = {
      [a.id]: grade(undefined, "good", t - 3 * INTERVALS.good), // overdue by two days
      [b.id]: grade(undefined, "again", t - 10 * INTERVALS.again), // overdue by nine minutes
    };
    expect(nextCard(cards, states, t, null)?.id).toBe(a.id);
    expect(nextCard(cards, states, t, a.id)?.id).toBe(b.id);
    states[a.id] = grade(states[a.id], "good", t);
    states[b.id] = grade(states[b.id], "ok", t);
    expect(nextCard(cards, states, t, null)?.id).toBe(c.id);
    states[c.id] = grade(undefined, "again", t);
    states[d.id] = grade(undefined, "good", t);
    // NOTE: Nothing due, nothing new: the one due soonest (c, in a minute), unless it was just asked.
    expect(nextCard(cards, states, t, null)?.id).toBe(c.id);
    expect(nextCard(cards, states, t, c.id)?.id).toBe(b.id);
    expect(reviewCounts(cards, states, t)).toEqual({ due: 0, fresh: 0, later: 4 });
  });

  it("takes the usable cards of all the levels, each once, also when a later level repeats them", () => {
    const deck = newDeck("D");
    deck.levels = [newLevel("1", 2), newLevel("2", 4)];
    const x = card("x");
    deck.levels[0].cards = [x, newCard()];
    deck.levels[1].cards = [card("y"), x, card("x")];
    expect(reviewCards(deck).map((c) => c.prompt)).toEqual(["x", "y"]);
    expect(reviewCards(deck)[0].id).toBe(x.id);
  });

  it("keeps the progress of the flashcards in the session, and checks it when reading", () => {
    const session = readSession({ name: "P" });
    const p = progressOf(session, "deck");
    p.review["card1"] = grade(undefined, "ok", 5000);
    const back = readSession(JSON.parse(JSON.stringify(session)));
    expect(back.progress.deck.review.card1).toEqual(p.review.card1);
    const evil = readSession({ name: "P", progress: { deck: { review: { "bad id!": {}, ok: { due: "x", ease: 99 } } } } });
    expect(Object.keys(evil.progress.deck.review)).toEqual(["ok"]);
    expect(evil.progress.deck.review.ok.ease).toBe(5);
    expect(evil.progress.deck.review.ok.due).toBe(0);
  });
});
