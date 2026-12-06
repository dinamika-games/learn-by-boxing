// The flashcards (as in Anki): the player sees the prompt of a card, recalls
// its answer, and says how well they knew it. A card they did not know comes
// back within a minute, one they knew roughly within minutes, one they knew
// well after a day, and each time they know it again after longer (spaced
// repetition, after SM-2). So the cards they do not know come up most.

import { usable, type Card, type Deck } from "../content/model";

export type Grade = "again" | "ok" | "good";

/** What the player knows of a card. */
export interface ReviewState {
  /** When it is due again (milliseconds since 1970). */
  due: number;
  /** The last interval, in milliseconds. */
  interval: number;
  /** How fast the intervals grow when the player knows it well. */
  ease: number;
  /** How often the player was asked it, and how often they did not know it. */
  reps: number;
  lapses: number;
  /** When it was asked last. */
  last: number;
}

const MINUTE = 60_000;
const DAY = 24 * 60 * MINUTE;
export const INTERVALS = { again: MINUTE, ok: 10 * MINUTE, good: DAY };
const START_EASE = 2.5;
const MIN_EASE = 1.3;
const MAX_INTERVAL = 365 * DAY;

/** The state after an answer of the grade at the time now. */
export function grade(state: ReviewState | undefined, answer: Grade, now: number): ReviewState {
  const s = state ?? { due: now, interval: 0, ease: START_EASE, reps: 0, lapses: 0, last: now };
  let { interval, ease } = s;
  let lapses = s.lapses;
  switch (answer) {
    case "again":
      interval = INTERVALS.again;
      ease = Math.max(MIN_EASE, ease - 0.2);
      lapses++;
      break;
    case "ok":
      interval = Math.max(INTERVALS.ok, interval * 1.2);
      ease = Math.max(MIN_EASE, ease - 0.15);
      break;
    case "good":
      interval = Math.max(INTERVALS.good, interval * ease);
      break;
  }
  interval = Math.min(interval, MAX_INTERVAL);
  return { due: now + interval, interval, ease, reps: s.reps + 1, lapses, last: now };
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

export interface ReviewCounts {
  /** Asked before and due now. */
  due: number;
  /** Never asked. */
  fresh: number;
  /** Asked before and not due yet. */
  later: number;
}

export function reviewCounts(cards: readonly Card[], states: Record<string, ReviewState>, now: number): ReviewCounts {
  const counts = { due: 0, fresh: 0, later: 0 };
  for (const card of cards) {
    const s = states[card.id];
    if (s === undefined) counts.fresh++;
    else if (s.due <= now) counts.due++;
    else counts.later++;
  }
  return counts;
}

/**
 * The next card: the one most overdue; else a new one (in the order of the deck); else, when all
 * are learned and none is due, the one due soonest (reviewing ahead). Not the card just asked, if
 * there is any other.
 */
export function nextCard(cards: readonly Card[], states: Record<string, ReviewState>, now: number, previous: string | null): Card | null {
  const others = cards.length > 1 ? cards.filter((c) => c.id !== previous) : cards;
  let due: Card | null = null;
  let soonest: Card | null = null;
  for (const card of others) {
    const s = states[card.id];
    if (s === undefined) continue;
    if (s.due <= now && (due === null || s.due < states[due.id].due)) due = card;
    if (soonest === null || s.due < states[soonest.id].due) soonest = card;
  }
  if (due !== null) return due;
  const fresh = others.find((c) => states[c.id] === undefined);
  return fresh ?? soonest;
}
