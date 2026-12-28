// The content: decks of levels of cards. A card asks a prompt and has one
// right answer and, optionally, wrong answers of its own; the rest of the
// wrong answers come from the other cards of the level. The prompt and the
// answers are fragments of HTML, always sanitized (see sanitize.ts) before
// they are stored or shown.
//
// A deck is written in one language (its `lang`) and may carry translations
// into others: the title, the description, the titles of the levels and the
// texts of the cards, by their ids. It is shown in the language of the game
// if it has it, else in English, else in its own (see `localized`).

import { t, tn } from "../i18n";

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
  /** Seconds to read a card, on top of the time to answer which adapts to the player (see quiz/timing.ts); 0 for most decks. */
  extraSeconds: number;
  levels: Level[];
  /** The texts in other languages, by language (BCP 47, e.g., "de"); what a translation leaves out stays as written. */
  translations: Record<string, DeckTexts>;
  created: number;
  updated: number;
}

/** The texts of a deck in another language: the levels' titles and the cards' texts by their ids. */
export interface DeckTexts {
  title: string;
  /** Plain text. */
  description: string;
  levels: Record<string, string>;
  cards: Record<string, CardTexts>;
}

/** The texts of a card in another language, as sanitized HTML. */
export interface CardTexts {
  prompt: string;
  answer: string;
  wrong: string[];
}

export function newId(): string {
  const random = new Uint32Array(2);
  crypto.getRandomValues(random);
  return `${Date.now().toString(36)}-${random[0].toString(36)}${random[1].toString(36)}`;
}

export function newCard(): Card {
  return { id: newId(), prompt: "", answer: "", wrong: [] };
}

export function newLevel(title = t("model.new_level"), choices: Choices = 4): Level {
  return { id: newId(), title, choices, review: false, cards: [] };
}

export function newDeck(title = t("model.new_deck")): Deck {
  const now = Date.now();
  return { id: newId(), title, description: "", lang: "", extraSeconds: 0, levels: [newLevel(t("model.level_title", { n: 1 }))], translations: {}, created: now, updated: now };
}

/** A deep copy with fresh ids (duplicating a deck, or importing one which is already there). */
export function withFreshIds(deck: Deck): Deck {
  const ids = new Map<string, string>();
  const fresh = (old: string) => {
    const id = newId();
    ids.set(old, id);
    return id;
  };
  const levels = deck.levels.map((level) => ({
    ...level,
    id: fresh(level.id),
    cards: level.cards.map((card) => ({ ...card, id: fresh(card.id), wrong: [...card.wrong] })),
  }));
  const rekey = <T>(texts: Record<string, T>, copy: (value: T) => T) =>
    Object.fromEntries(Object.entries(texts).flatMap(([old, value]) => (ids.has(old) ? [[ids.get(old)!, copy(value)]] : [])));
  const translations = Object.fromEntries(
    Object.entries(deck.translations).map(([code, texts]) => [
      code,
      { ...texts, levels: rekey(texts.levels, (title) => title), cards: rekey(texts.cards, (card) => ({ ...card, wrong: [...card.wrong] })) },
    ]),
  );
  return { ...deck, id: newId(), levels, translations };
}

/** The empty texts of a new translation. */
export function newTranslation(): DeckTexts {
  return { title: "", description: "", levels: {}, cards: {} };
}

/** The languages a deck is in: its own first (if it says it), then its translations. */
export function deckLanguages(deck: Deck): string[] {
  return [...(deck.lang ? [deck.lang] : []), ...Object.keys(deck.translations).filter((code) => code !== deck.lang)];
}

/** The primary language of a tag ("de-CH" → "de"). */
function primary(code: string): string {
  return code.toLowerCase().split("-")[0];
}

/** Of the languages a text is in, the one to show in a game in `code`: that one if it is there, else English, else the first. */
export function pickLanguage(languages: string[], code: string): string | undefined {
  const has = (wanted: string) => languages.find((l) => primary(l) === primary(wanted));
  return has(code) ?? has("en") ?? languages[0];
}

/** The language a deck is shown in, in a game in `code`: that one if the deck has it, else English, else its own. */
export function shownLanguage(deck: Deck, code: string): string {
  return pickLanguage(deckLanguages(deck), code) ?? deck.lang;
}

/**
 * The deck as shown in a game in the language `code` (see `shownLanguage`): a copy with the texts of that language,
 * and those of its own where the translation leaves one out. It is only to show and play: never store it.
 */
export function localized(deck: Deck, code: string): Deck {
  return inLanguage(deck, shownLanguage(deck, code));
}

/** The deck in the language `chosen`, one it has: its own texts, or those of the translation and its own where it leaves one out. */
export function inLanguage(deck: Deck, chosen: string): Deck {
  const texts = chosen === deck.lang ? undefined : deck.translations[chosen];
  if (texts === undefined) {
    return deck;
  }
  const or = (translated: string | undefined, own: string) => (translated !== undefined && translated.trim() !== "" ? translated : own);
  return {
    ...deck,
    lang: chosen,
    title: or(texts.title, deck.title),
    description: or(texts.description, deck.description),
    translations: {},
    levels: deck.levels.map((level) => ({
      ...level,
      title: or(texts.levels[level.id], level.title),
      cards: level.cards.map((card) => {
        const c = texts.cards[card.id];
        if (c === undefined) {
          return card;
        }
        const wrong = c.wrong.filter((w) => w.trim() !== "");
        return { ...card, prompt: or(c.prompt, card.prompt), answer: or(c.answer, card.answer), wrong: wrong.length > 0 ? wrong : card.wrong };
      }),
    })),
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

/** Whether a deck has just one level: there is nothing to choose then, so the fight starts right from the decks. */
export function hasOneLevel(deck: Deck): boolean {
  return deck.levels.length === 1;
}

/** Whether a fight of a level has a card to ask, and enough different answers for all its punches. */
export function wellFilled(deck: Deck, levelIndex: number): boolean {
  return deck.levels[levelIndex].cards.some(usable) && tooFewAnswers(deck, levelIndex) === null;
}

/** The first card of a level with too few different answers for all the punches, and how many wrong ones it has; null if all have enough. */
function tooFewAnswers(deck: Deck, levelIndex: number): { card: Card; count: number } | null {
  const level = deck.levels[levelIndex];
  const pool = new Set(poolCards(deck, levelIndex).map((p) => answerKey(p.card.answer)));
  for (const card of level.cards.filter(usable)) {
    const available = new Set([...pool, ...card.wrong.map(answerKey)]);
    available.delete(answerKey(card.answer));
    available.delete("");
    if (available.size < level.choices - 1) {
      return { card, count: available.size };
    }
  }
  return null;
}

/** What is wrong with a level, so that the editor can say it (empty: fine). */
export function levelProblems(deck: Deck, levelIndex: number, plainText: (html: string) => string): string[] {
  const level = deck.levels[levelIndex];
  const problems: string[] = [];
  const half = level.cards.filter((c) => !usable(c) && (c.prompt.trim() !== "" || c.answer.trim() !== ""));
  if (half.length > 0) {
    problems.push(tn("model.problem.incomplete", half.length));
  }
  if (!level.cards.some(usable)) {
    problems.push(t("model.problem.no_cards"));
    return problems;
  }
  const few = tooFewAnswers(deck, levelIndex);
  if (few !== null) {
    problems.push(
      tn("model.problem.too_few_answers", few.count, { choices: level.choices, prompt: plainText(few.card.prompt).slice(0, 40), needed: level.choices - 1 }),
    );
  }
  return problems;
}

/** Two answers are the same when their HTML is the same, but for the spaces. */
export function answerKey(html: string): string {
  return html.replace(/\s+/g, " ").trim();
}
