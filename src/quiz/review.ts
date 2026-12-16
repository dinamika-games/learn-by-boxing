// The flashcards, scheduled as Anki schedules them (its default scheduler,
// SM-2, with its default options): the player sees the prompt of a card,
// recalls the answer, and grades how well they knew it: Again, Hard or Good
// (the punches: a jab, a hook, an uppercut; there is no Easy).
//
// * A new card goes through the learning steps (1 and 10 minutes): Good moves
//   it a step on, Again back to the first step, Hard repeats the step (on the
//   first step, it waits between the two). Past the last step, it graduates: it
//   is due again in a day.
// * A card in review comes back after its interval: Good multiplies it by the
//   ease of the card (250% at first; a day late counts half), Hard by 1.2 (and
//   lowers the ease by 15%), Again (a lapse) lowers the ease by 20% and sends
//   it to relearning (a step of 10 minutes), after which its interval is a day.
//   The intervals are fuzzed a little, so that the cards learned together do
//   not stay together.
// * The order (as Anki's v3 scheduler): first the learning cards that are due,
//   then the reviews due today (by due day, then at random) with the new cards
//   (in the order of the deck) mixed in among them, at most 20 new cards and 200
//   reviews a day; then, when there is nothing else, the learning cards due in
//   the next 20 minutes. Then the deck is done for now. A day starts at 4 am.

import { usable, type Card, type Deck } from "../content/model";

export type Grade = "again" | "hard" | "good";

/** What the player knows of a card (a card they have never seen has none: it is new). */
export interface ReviewState {
  queue: "learning" | "review" | "relearning";
  /** The learning step the card is at (in learning and relearning). */
  step: number;
  /** When it is due (milliseconds since 1970); a review is due at the start of its day. */
  due: number;
  /** The interval of a review, in days; in relearning, the interval it gets afterwards. */
  interval: number;
  /** The factor of the interval on Good (2.5 = 250%). */
  ease: number;
  reps: number;
  lapses: number;
  /** When it was answered last. */
  last: number;
}

/** What the player did today in a deck: for the limits of a day. */
export interface ReviewDay {
  /** The day (see dayOf). */
  day: number;
  /** The new cards seen and the reviews answered on that day. */
  fresh: number;
  reviews: number;
}

const SECOND = 1000;
const MINUTE = 60 * SECOND;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;

/** Anki's defaults. */
export const OPTIONS = {
  learnSteps: [1 * MINUTE, 10 * MINUTE],
  relearnSteps: [10 * MINUTE],
  graduatingInterval: 1,
  startingEase: 2.5,
  minimumEase: 1.3,
  hardFactor: 1.2,
  lapseFactor: 0,
  minimumLapseInterval: 1,
  maximumInterval: 36500,
  newPerDay: 20,
  reviewsPerDay: 200,
  learnAhead: 20 * MINUTE,
  /** The hour at which a new day starts. */
  rollover: 4,
};

/** The number of the day of a time, in the local time zone, a day starting at the rollover hour. */
export function dayOf(time: number): number {
  const d = new Date(time - OPTIONS.rollover * HOUR);
  return Math.floor(Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) / DAY);
}

/** When the day starts. */
export function startOfDay(day: number): number {
  const d = new Date(day * DAY);
  return new Date(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate(), OPTIONS.rollover).getTime();
}

/** A number from 0 to 1 which depends only on the text (for the fuzz and the order of the reviews). */
function hash(text: string): number {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) {
    h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  }
  return (h >>> 0) / 4294967296;
}

/** Anki's fuzz of an interval of days: none below 2.5 days, then 15%, 10% and 5% of the parts above 2.5, 7 and 20 days. */
function fuzz(interval: number, previous: number, seed: string): number {
  if (interval < 2.5) {
    return interval;
  }
  const delta =
    1 + 0.15 * Math.max(0, Math.min(interval, 7) - 2.5) + 0.1 * Math.max(0, Math.min(interval, 20) - 7) + 0.05 * Math.max(0, interval - 20);
  const lower = Math.max(2, Math.round(interval - delta), previous + 1);
  const upper = Math.max(lower, Math.round(interval + delta));
  return Math.min(OPTIONS.maximumInterval, lower + Math.floor(hash(seed) * (upper - lower + 1)));
}

/** The state of a card after the player graded it at the time now; the id seeds the fuzz. */
export function grade(state: ReviewState | undefined, answer: Grade, now: number, id: string): ReviewState {
  const s: ReviewState = state ?? { queue: "learning", step: 0, due: now, interval: 0, ease: OPTIONS.startingEase, reps: 0, lapses: 0, last: now };
  const next: ReviewState = { ...s, reps: s.reps + 1, last: now };
  const review = (interval: number): ReviewState => ({ ...next, queue: "review", step: 0, interval, due: startOfDay(dayOf(now) + interval) });

  if (s.queue === "review") {
    if (answer === "again") {
      next.lapses++;
      next.ease = Math.max(OPTIONS.minimumEase, s.ease - 0.2);
      next.interval = Math.max(OPTIONS.minimumLapseInterval, Math.round(s.interval * OPTIONS.lapseFactor));
      return { ...next, queue: "relearning", step: 0, due: now + OPTIONS.relearnSteps[0] };
    }
    const late = Math.max(0, dayOf(now) - dayOf(s.due));
    const constrain = (interval: number, above: number) => Math.min(OPTIONS.maximumInterval, Math.max(Math.round(interval), above + 1));
    const hard = constrain(s.interval * OPTIONS.hardFactor, s.interval);
    if (answer === "hard") {
      next.ease = Math.max(OPTIONS.minimumEase, s.ease - 0.15);
      return review(fuzz(hard, s.interval, `${id}:${next.reps}`));
    }
    const good = constrain((s.interval + late / 2) * s.ease, hard);
    return review(fuzz(good, hard, `${id}:${next.reps}`));
  }

  // NOTE: Learning and relearning: the steps.
  const steps = s.queue === "relearning" ? OPTIONS.relearnSteps : OPTIONS.learnSteps;
  const step = Math.min(s.step, steps.length - 1);
  switch (answer) {
    case "again":
      return { ...next, step: 0, due: now + steps[0] };
    case "hard": {
      const wait = step > 0 ? steps[step] : steps.length > 1 ? (steps[0] + steps[1]) / 2 : Math.min(steps[0] * 1.5, steps[0] + DAY);
      return { ...next, step, due: now + wait };
    }
    case "good":
      if (step + 1 < steps.length) {
        return { ...next, step: step + 1, due: now + steps[step + 1] };
      }
      return review(s.queue === "relearning" ? Math.max(1, s.interval) : OPTIONS.graduatingInterval);
  }
}

/** The counts of the day, started afresh on a new day. */
export function today(day: ReviewDay | undefined, now: number): ReviewDay {
  const d = dayOf(now);
  return day !== undefined && day.day === d ? day : { day: d, fresh: 0, reviews: 0 };
}

/** Count an answer in the limits of the day: a new card, or a review (learning steps do not count). */
export function countAnswer(day: ReviewDay | undefined, before: ReviewState | undefined, now: number): ReviewDay {
  const d = { ...today(day, now) };
  if (before === undefined) d.fresh++;
  else if (before.queue === "review") d.reviews++;
  return d;
}

/**
 * The cards of the flashcards of a deck: all the usable cards of all its levels, in order, each
 * once. A card repeated in a later level (as a level of everything does) counts once: the same
 * prompt and answer is the same card, kept under the id of its first copy.
 */
export function reviewCards(deck: Deck): Card[] {
  const seen = new Set<string>();
  const cards: Card[] = [];
  for (const level of deck.levels) {
    for (const card of level.cards) {
      const key = `${card.prompt.trim()}\u0000${card.answer.trim()}`;
      if (usable(card) && !seen.has(key)) {
        seen.add(key);
        cards.push(card);
      }
    }
  }
  return cards;
}

interface Queues {
  /** The learning cards due now, and those due within the time of learning ahead, by due time. */
  learning: Card[];
  ahead: Card[];
  /** The reviews due today (within the limit of the day), by due day and then at random. */
  reviews: Card[];
  /** The new cards of today (within the limit of the day), in the order of the deck. */
  fresh: Card[];
  /** The new cards beyond the limit of the day. */
  freshLater: number;
}

function queues(cards: readonly Card[], states: Record<string, ReviewState>, day: ReviewDay | undefined, now: number): Queues {
  const d = today(day, now);
  const learning: Card[] = [];
  const reviews: Card[] = [];
  const fresh: Card[] = [];
  for (const card of cards) {
    const s = states[card.id];
    if (s === undefined) fresh.push(card);
    else if (s.queue === "review") {
      if (dayOf(s.due) <= d.day) reviews.push(card);
    } else if (s.due <= now + OPTIONS.learnAhead) learning.push(card);
  }
  learning.sort((a, b) => states[a.id].due - states[b.id].due);
  const order = (c: Card) => dayOf(states[c.id].due) + hash(`${c.id}:${d.day}`);
  reviews.sort((a, b) => order(a) - order(b));
  const freshToday = Math.max(0, OPTIONS.newPerDay - d.fresh);
  return {
    learning: learning.filter((c) => states[c.id].due <= now),
    ahead: learning.filter((c) => states[c.id].due > now),
    reviews: reviews.slice(0, Math.max(0, OPTIONS.reviewsPerDay - d.reviews)),
    fresh: fresh.slice(0, freshToday),
    freshLater: Math.max(0, fresh.length - freshToday),
  };
}

export interface ReviewCounts {
  /** New cards to see today. */
  fresh: number;
  /** Cards in learning, due now or in the next 20 minutes. */
  learning: number;
  /** Reviews due today. */
  review: number;
}

/** The counts Anki shows: New, Learning, To Review. */
export function reviewCounts(cards: readonly Card[], states: Record<string, ReviewState>, day: ReviewDay | undefined, now: number): ReviewCounts {
  const q = queues(cards, states, day, now);
  return { fresh: q.fresh.length, learning: q.learning.length + q.ahead.length, review: q.reviews.length };
}

/**
 * The next card, or null when the deck is done for now. `answered` is how many cards were
 * answered since the player started: it spreads the new cards among the reviews.
 */
export function nextCard(cards: readonly Card[], states: Record<string, ReviewState>, day: ReviewDay | undefined, now: number, answered: number): Card | null {
  const q = queues(cards, states, day, now);
  if (q.learning.length > 0) {
    return q.learning[0];
  }
  if (q.reviews.length > 0 && q.fresh.length > 0) {
    // NOTE: As Anki: one new card every so many reviews, so that they last as long as the reviews.
    const every = Math.max(2, Math.floor((q.reviews.length + q.fresh.length) / q.fresh.length));
    return answered > 0 && answered % every === 0 ? q.fresh[0] : q.reviews[0];
  }
  return q.reviews[0] ?? q.fresh[0] ?? q.ahead[0] ?? null;
}

/** Why the deck is done for now: when the next learning card is due, and how many new cards wait for another day. */
export function doneFor(cards: readonly Card[], states: Record<string, ReviewState>, day: ReviewDay | undefined, now: number): { nextLearning: number | null; freshLater: number } {
  let nextLearning: number | null = null;
  for (const card of cards) {
    const s = states[card.id];
    if (s !== undefined && s.queue !== "review" && (nextLearning === null || s.due < nextLearning)) {
      nextLearning = s.due;
    }
  }
  return { nextLearning, freshLater: queues(cards, states, day, now).freshLater };
}
