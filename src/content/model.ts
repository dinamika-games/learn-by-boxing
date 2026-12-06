// The content: decks of levels of cards. A card asks a prompt and has one
// right answer and, optionally, wrong answers of its own; the rest of the
// wrong answers come from the other cards of the level. The prompt and the
// answers are fragments of HTML, always sanitized (see sanitize.ts) before
// they are stored or shown.

/** How many answers a level offers: one per punch (see punches.ts). */
export const CHOICES = [2, 4, 6] as const;
export type Choices = (typeof CHOICES)[number];

export interface Card {
  id: string;
  /** What is asked, as sanitized HTML. */
  prompt: string;
  /** The right answer, as sanitized HTML. */
  answer: string;
  /** Wrong answers of this card (look-alikes, typical mistakes), as sanitized HTML; the rest come from the other cards. */
  wrong: string[];
}

export interface Level {
  id: string;
  title: string;
  /** How many answers to choose from: 2 (hooks), 4 (hooks and uppercuts) or 6 (hooks, uppercuts and jabs). */
  choices: Choices;
  /** Whether the level mixes in the cards of the levels before it. */
  review: boolean;
  cards: Card[];
}

export interface Deck {
  id: string;
  title: string;
  /** Plain text. */
  description: string;
  /**
   * The language of the prompts (BCP 47, e.g., "ja"), or empty. It matters for Chinese, Japanese and Korean, which share
   * characters but write some differently: it makes the browser draw them the way of the language. Else it only helps
   * the screen readers.
   */
  lang: string;
  levels: Level[];
  created: number;
  updated: number;
}

export function newId(): string {
  const random = new Uint32Array(2);
  crypto.getRandomValues(random);
  return `${Date.now().toString(36)}-${random[0].toString(36)}${random[1].toString(36)}`;
}

export function newCard(): Card {
  return { id: newId(), prompt: "", answer: "", wrong: [] };
}

export function newLevel(title = "New level", choices: Choices = 4): Level {
  return { id: newId(), title, choices, review: false, cards: [] };
}

export function newDeck(title = "New deck"): Deck {
  const now = Date.now();
  return { id: newId(), title, description: "", lang: "", levels: [newLevel("Level 1")], created: now, updated: now };
}

/** A deep copy with fresh ids (duplicating a deck, or importing one which is already there). */
export function withFreshIds(deck: Deck): Deck {
  return {
    ...deck,
    id: newId(),
    levels: deck.levels.map((level) => ({ ...level, id: newId(), cards: level.cards.map((card) => ({ ...card, id: newId(), wrong: [...card.wrong] })) })),
  };
}

/** Whether a card can be asked: it has a prompt and an answer. */
export function usable(card: Card): boolean {
  return card.prompt.trim() !== "" && card.answer.trim() !== "";
}

/** The cards a level asks: its own, and those of the levels before it, if it reviews. */
export function poolCards(deck: Deck, levelIndex: number): { card: Card; own: boolean }[] {
  const level = deck.levels[levelIndex];
  const pool: { card: Card; own: boolean }[] = level.cards.filter(usable).map((card) => ({ card, own: true }));
  if (level.review) {
    for (let i = 0; i < levelIndex; i++) {
      pool.push(...deck.levels[i].cards.filter(usable).map((card) => ({ card, own: false })));
    }
  }
  return pool;
}

/** What is wrong with a level, so that the editor can say it (empty: fine). */
export function levelProblems(deck: Deck, levelIndex: number, plainText: (html: string) => string): string[] {
  const level = deck.levels[levelIndex];
  const problems: string[] = [];
  const half = level.cards.filter((c) => !usable(c) && (c.prompt.trim() !== "" || c.answer.trim() !== ""));
  if (half.length > 0) {
    problems.push(`${half.length} card(s) lack a prompt or an answer; the fight leaves them out.`);
  }
  if (!level.cards.some(usable)) {
    problems.push("The level has no cards to ask yet.");
    return problems;
  }
  const pool = new Set(poolCards(deck, levelIndex).map((p) => answerKey(p.card.answer)));
  for (const card of level.cards.filter(usable)) {
    const right = answerKey(card.answer);
    const available = new Set([...pool, ...card.wrong.map(answerKey)]);
    available.delete(right);
    available.delete("");
    if (available.size < level.choices - 1) {
      problems.push(
        `Too few different answers for ${level.choices} choices: "${plainText(card.prompt).slice(0, 40)}" has only ${available.size} wrong one(s), and needs ${level.choices - 1}. Add cards, or wrong answers to the card.`,
      );
      break;
    }
  }
  return problems;
}

/** Two answers are the same when their HTML is the same, but for the spaces. */
export function answerKey(html: string): string {
  return html.replace(/\s+/g, " ").trim();
}
