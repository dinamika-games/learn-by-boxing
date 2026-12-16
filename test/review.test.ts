import { describe, expect, it } from "vitest";
import { readSession } from "../src/content/interchange";
import { newCard, newDeck, newLevel, type Card } from "../src/content/model";
import { gradeOf } from "../src/game/flashcards";
import { OPTIONS, countAnswer, dayOf, grade, nextCard, reviewCards, reviewCounts, startOfDay, type ReviewDay, type ReviewState } from "../src/quiz/review";
import { progressOf } from "../src/storage";

const MINUTE = 60_000;
const DAY = 24 * 60 * MINUTE;
// NOTE: Noon of a day, far from the start of a day at 4 am.
const NOON = new Date(2026, 11, 6, 12).getTime();

function card(prompt: string): Card {
  return { ...newCard(), prompt, answer: prompt.toUpperCase() };
}

function review(interval: number, dueInDays: number, ease = 2.5): ReviewState {
  return { queue: "review", step: 0, interval, due: startOfDay(dayOf(NOON) + dueInDays), ease, reps: 3, lapses: 0, last: NOON - interval * DAY };
}

describe("the flashcards, scheduled as Anki", () => {
  it("grades with the punches: uppercut Good, hook Hard, jab Again", () => {
    expect(gradeOf("uppercut_left")).toBe("good");
    expect(gradeOf("uppercut_right")).toBe("good");
    expect(gradeOf("hook_right")).toBe("hard");
    expect(gradeOf("straight_left")).toBe("again");
    expect(gradeOf("duck")).toBeNull();
  });

  it("counts the days from 4 am", () => {
    const day = dayOf(NOON);
    expect(dayOf(new Date(2026, 11, 7, 3, 59).getTime())).toBe(day);
    expect(dayOf(new Date(2026, 11, 7, 4, 0).getTime())).toBe(day + 1);
    expect(startOfDay(day)).toBe(new Date(2026, 11, 6, 4).getTime());
  });

  it("takes a new card through the learning steps of 1 and 10 minutes, and graduates it to a day", () => {
    const again = grade(undefined, "again", NOON, "c");
    expect([again.queue, again.step, again.due - NOON]).toEqual(["learning", 0, MINUTE]);
    const hard = grade(undefined, "hard", NOON, "c");
    expect(hard.due - NOON).toBe(5.5 * MINUTE);
    const good = grade(undefined, "good", NOON, "c");
    expect([good.queue, good.step, good.due - NOON]).toEqual(["learning", 1, 10 * MINUTE]);
    expect(grade(good, "hard", NOON, "c").due - NOON).toBe(10 * MINUTE);
    const graduated = grade(good, "good", NOON + 10 * MINUTE, "c");
    expect([graduated.queue, graduated.interval, graduated.due]).toEqual(["review", 1, startOfDay(dayOf(NOON) + 1)]);
  });

  it("multiplies the interval of a review by the ease on Good, by 1.2 on Hard, and relearns on Again", () => {
    const due = review(10, 0, 2.5);
    const good = grade(due, "good", NOON, "c");
    // NOTE: 25 days, fuzzed by ±3 days (Anki's fuzz).
    expect(good.interval).toBeGreaterThanOrEqual(22);
    expect(good.interval).toBeLessThanOrEqual(28);
    expect(good.ease).toBe(2.5);
    const hard = grade(due, "hard", NOON, "c");
    // NOTE: 12 days, fuzzed, and longer than before.
    expect(hard.interval).toBeGreaterThanOrEqual(11);
    expect(hard.interval).toBeLessThanOrEqual(14);
    expect(hard.ease).toBeCloseTo(2.35);
    // NOTE: A day late counts half.
    expect(grade(review(10, -4, 2.5), "good", NOON, "c").interval).toBeGreaterThanOrEqual(26);
    const lapse = grade(due, "again", NOON, "c");
    expect([lapse.queue, lapse.step, lapse.due - NOON, lapse.interval, lapse.lapses]).toEqual(["relearning", 0, 10 * MINUTE, 1, 1]);
    expect(lapse.ease).toBeCloseTo(2.3);
    const relearned = grade(lapse, "good", NOON + 10 * MINUTE, "c");
    expect([relearned.queue, relearned.interval]).toEqual(["review", 1]);
    // NOTE: The ease stays at 130% at least.
    expect(grade(review(10, 0, 1.3), "again", NOON, "c").ease).toBe(1.3);
  });

  it("asks the learning cards due first, then the reviews with the new cards among them, then learns ahead; then it is done", () => {
    const cards = ["a", "b", "c", "d", "e"].map(card);
    const [a, b, c, d, e] = cards;
    const states: Record<string, ReviewState> = {
      [a.id]: review(3, 0),
      [b.id]: review(5, -1),
      [c.id]: { ...grade(undefined, "again", NOON - 2 * MINUTE, c.id) },
    };
    // c (learning, due) first; then the reviews, the older first: b, then a; the new ones (d, e) every second card.
    expect(nextCard(cards, states, undefined, NOON, 0)?.id).toBe(c.id);
    states[c.id] = grade(states[c.id], "good", NOON, c.id); // due in 10 minutes
    expect(nextCard(cards, states, undefined, NOON, 1)?.id).toBe(b.id);
    expect(nextCard(cards, states, undefined, NOON, 2)?.id).toBe(d.id);
    expect(reviewCounts(cards, states, undefined, NOON)).toEqual({ fresh: 2, learning: 1, review: 2 });
    for (const x of [a, b]) states[x.id] = grade(states[x.id], "good", NOON, x.id);
    for (const x of [d, e]) states[x.id] = grade(grade(undefined, "good", NOON - 20 * MINUTE, x.id), "good", NOON - 10 * MINUTE, x.id);
    // Only c is left, in learning, due in 10 minutes: Anki learns ahead (20 minutes).
    expect(nextCard(cards, states, undefined, NOON, 5)?.id).toBe(c.id);
    states[c.id] = { ...states[c.id], due: NOON + 30 * MINUTE };
    expect(nextCard(cards, states, undefined, NOON, 5)).toBeNull();
  });

  it("introduces at most 20 new cards a day, in the order of the deck", () => {
    const cards = Array.from({ length: 25 }, (_, i) => card(`n${i}`));
    const day: ReviewDay = { day: dayOf(NOON), fresh: 20, reviews: 0 };
    expect(nextCard(cards, {}, day, NOON, 0)).toBeNull();
    expect(nextCard(cards, {}, { ...day, fresh: 19 }, NOON, 0)?.id).toBe(cards[0].id);
    expect(nextCard(cards, {}, day, NOON + DAY, 0)?.id).toBe(cards[0].id);
    expect(reviewCounts(cards, {}, undefined, NOON).fresh).toBe(OPTIONS.newPerDay);
    const counted = countAnswer(countAnswer(undefined, undefined, NOON), review(1, 0), NOON);
    expect(counted).toEqual({ day: dayOf(NOON), fresh: 1, reviews: 1 });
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

  it("keeps the progress in the session, checks it when reading, and reads the progress of before", () => {
    const session = readSession({ name: "P" });
    const p = progressOf(session, "deck");
    p.review["card1"] = grade(undefined, "hard", 5000, "card1");
    p.reviewDay = { day: 7, fresh: 3, reviews: 2 };
    const back = readSession(JSON.parse(JSON.stringify(session)));
    expect(back.progress.deck.review.card1).toEqual(p.review.card1);
    expect(back.progress.deck.reviewDay).toEqual(p.reviewDay);
    const evil = readSession({ name: "P", progress: { deck: { review: { "bad id!": {}, ok: { queue: "x", due: "x", ease: 99 } } } } });
    expect(Object.keys(evil.progress.deck.review)).toEqual(["ok"]);
    expect(evil.progress.deck.review.ok.ease).toBe(5);
    expect(evil.progress.deck.review.ok.due).toBe(0);
    const old = readSession({ name: "P", progress: { deck: { review: { a: { due: 9, interval: 2 * DAY, ease: 2.5 }, b: { due: 9, interval: MINUTE } } } } });
    expect([old.progress.deck.review.a.queue, old.progress.deck.review.a.interval]).toEqual(["review", 2]);
    expect(old.progress.deck.review.b.queue).toBe("learning");
  });
});
