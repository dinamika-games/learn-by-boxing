// The questions: which card comes next, and its answers to choose from: the
// right one, the wrong answers of the card itself first (they are the
// look-alikes and the typical mistakes), and then the answers of the other
// cards of the level, so that the player must know them all.

import { answerKey, type Card, type Choices } from "../content/model";

export interface Question {
  readonly card: Card;
  /** The answer of each slot (see punches.ts); null for a slot left empty (too few answers). */
  readonly options: readonly (string | null)[];
  readonly answer: number;
}

/** How well the player knows a card. */
export interface CardStat {
  seen: number;
  correct: number;
  /** The recent misses count more: decays with every right answer. */
  trouble: number;
}

export type Random = () => number;

export function shuffle<T>(items: T[], random: Random): T[] {
  for (let i = items.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
  return items;
}

export interface PoolEntry {
  card: Card;
  /** The cards of the level itself come more often than those it reviews. */
  own: boolean;
}

export class Quiz {
  private last: string[] = [];
  private readonly answers: string[];

  constructor(
    private readonly pool: readonly PoolEntry[],
    private readonly stats: Record<string, CardStat>,
    private readonly choices: Choices,
    private readonly random: Random = Math.random,
  ) {
    if (pool.length === 0) {
      throw new Error("A quiz needs at least one card.");
    }
    this.answers = pool.map((p) => p.card.answer);
  }

  /** The next question: the cards the player has trouble with come more often, the last few not at all. */
  next(): Question {
    const recent = new Set(this.last.slice(-Math.min(3, this.pool.length - 1)));
    const candidates = this.pool.filter((p) => !recent.has(p.card.id));
    const weights = candidates.map((p) => {
      const stat = this.stats[p.card.id];
      const fresh = stat === undefined || stat.seen < 2 ? 1.5 : 1;
      return (p.own ? 3 : 1) * fresh * (1 + 2 * (stat?.trouble ?? 0));
    });
    let r = this.random() * weights.reduce((a, b) => a + b, 0);
    let chosen = candidates[candidates.length - 1].card;
    for (let i = 0; i < candidates.length; i++) {
      r -= weights[i];
      if (r <= 0) {
        chosen = candidates[i].card;
        break;
      }
    }
    this.last.push(chosen.id);
    return makeQuestion(chosen, this.answers, this.choices, this.random);
  }
}

/**
 * The question of a card: its answer, its own wrong answers (as many as fit,
 * picked at random), and answers of the other cards for the rest of the slots.
 */
export function makeQuestion(card: Card, others: readonly string[], choices: Choices, random: Random = Math.random): Question {
  const taken = new Set([answerKey(card.answer), ""]);
  const distinct = (list: readonly string[]) => {
    const out: string[] = [];
    for (const html of list) {
      const key = answerKey(html);
      if (!taken.has(key)) {
        taken.add(key);
        out.push(html);
      }
    }
    return out;
  };
  const own = distinct(shuffle([...card.wrong], random));
  const rest = distinct(shuffle([...others], random));
  const wrong = [...own, ...rest].slice(0, choices - 1);
  const empty: null[] = Array(choices - 1 - wrong.length).fill(null);
  const options = shuffle<string | null>([card.answer, ...wrong, ...empty], random);
  return { card, options, answer: options.indexOf(card.answer) };
}

/** Update the stats of a card after an answer. */
export function recordAnswer(stats: Record<string, CardStat>, cardId: string, right: boolean): void {
  const stat = (stats[cardId] ??= { seen: 0, correct: 0, trouble: 0 });
  stat.seen++;
  if (right) {
    stat.correct++;
    stat.trouble = Math.max(0, stat.trouble * 0.6 - 0.1);
  } else {
    stat.trouble = Math.min(3, stat.trouble + 1);
  }
}

/**
 * The stats of a card for two players who box the same questions: as fresh as the fresher of them, and as much
 * trouble as the one who has more, so that the cards either of them misses come more often.
 */
export function mergeStat(a: CardStat | undefined, b: CardStat | undefined): CardStat | undefined {
  if (a === undefined || b === undefined) {
    return a ?? b;
  }
  return { seen: Math.min(a.seen, b.seen), correct: Math.min(a.correct, b.correct), trouble: Math.max(a.trouble, b.trouble) };
}

/** The stats of two players, merged card by card (see mergeStat). */
export function mergeStats(a: Record<string, CardStat>, b: Record<string, CardStat>): Record<string, CardStat> {
  const merged: Record<string, CardStat> = {};
  for (const id of new Set([...Object.keys(a), ...Object.keys(b)])) {
    merged[id] = mergeStat(a[id], b[id])!;
  }
  return merged;
}
