// Everything is kept in the localStorage of the browser, under one key: the
// decks, and the sessions (so that several players can share a computer, each
// session with its own progress). A session has its own name and two boxers:
// the first boxes alone and opens the levels of a deck one after another (a
// level opens when they win the one before it); two players box each other, or
// together for the first boxer, in the levels opened so far.

import type { Deck } from "./content/model";
import type { Body } from "./game/boxerModel";
import { readDeck, readSession } from "./content/interchange";
import { t } from "./i18n";
import type { CardStat } from "./quiz/quiz";
import type { ReviewDay, ReviewState } from "./quiz/review";
import { initialTiming, type InputMode, type Timing } from "./quiz/timing";

export interface DeckProgress {
  /** How many levels are open (at least the first). */
  opened: number;
  /** The best stars (1 to 3) per won level, by level id. */
  stars: Record<string, number>;
  /** How well the player knows the cards, by card id. */
  stats: Record<string, CardStat>;
  timing: Record<InputMode, Timing>;
  /** The flashcards: what the player knows of each card, by card id (see quiz/review.ts). */
  review: Record<string, ReviewState>;
  /** The flashcards answered today, for the limits of a day. */
  reviewDay: ReviewDay;
}

/** What the player colors on their boxer. */
export interface BoxerColors {
  hair: number;
  trunks: number;
  gloves: number;
  boots: number;
}

/** A boxer of a session: their name, their figure and their colors. */
export interface SessionBoxer {
  name: string;
  body: Body;
  colors: BoxerColors;
  /** The fights this boxer won against the other of the session (sparring). */
  wins: number;
}

/**
 * How a session is played: one player against the boxers of the levels; the two boxers against each other ("sparring");
 * or two players together, for the first boxer, against the boxers of the levels ("first": the first punch decides).
 */
export type PlayMode = "single" | "sparring" | "first";

export interface Session {
  id: string;
  /** The name of the session (not of a boxer). */
  name: string;
  created: number;
  updated: number;
  /** The deck played last. */
  deckId: string | null;
  input: InputMode;
  /** The first boxer (who also boxes alone) and the second (who joins for two players). */
  boxers: [SessionBoxer, SessionBoxer];
  /** Whether the second boxer was picked yet (on the first sparring). */
  paired: boolean;
  /** How the session was played last. */
  mode: PlayMode;
  /** Whether the player went through "How to box" (it opens by itself once, with the camera). */
  coached: boolean;
  /** The levels opened per deck, and what the first boxer knows of the cards. */
  progress: Record<string, DeckProgress>;
  /** What the second boxer knows of the cards, and their timing, per deck (the levels are those of `progress`). */
  progress2: Record<string, DeckProgress>;
  totals: { fights: number; wins: number; punches: number; hits: number };
}

export interface Store {
  app: "learn-by-boxing";
  version: 1;
  lastSessionId: string | null;
  sessions: Session[];
  decks: Deck[];
  /** The files of the library which were installed once (so that a deck deleted stays deleted). */
  installed: string[];
}

export const STORAGE_KEY = "learn-by-boxing";

/** The storage, injectable for the tests. */
export interface KeyValue {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

export function emptyStore(): Store {
  return { app: "learn-by-boxing", version: 1, lastSessionId: null, sessions: [], decks: [], installed: [] };
}

export function newProgress(): DeckProgress {
  return { opened: 1, stars: {}, stats: {}, timing: { camera: initialTiming("camera"), keys: initialTiming("keys") }, review: {}, reviewDay: { day: 0, fresh: 0, reviews: 0 } };
}

/** Read a whole store (from the localStorage or from an export), checking and sanitizing everything in it. */
export function readStore(data: unknown): Store {
  const store = emptyStore();
  if (typeof data !== "object" || data === null) {
    throw new Error(t("storage.not_ours"));
  }
  const raw = data as Record<string, unknown>;
  if (raw.app !== "learn-by-boxing") {
    throw new Error(t("storage.not_ours_export"));
  }
  if (Array.isArray(raw.decks)) {
    for (const d of raw.decks) {
      store.decks.push(readDeck(d));
    }
  }
  if (Array.isArray(raw.sessions)) {
    for (const s of raw.sessions) {
      store.sessions.push(readSession(s));
    }
  }
  if (Array.isArray(raw.installed)) {
    store.installed = raw.installed.filter((x): x is string => typeof x === "string").slice(0, 1000);
  }
  store.lastSessionId = typeof raw.lastSessionId === "string" ? raw.lastSessionId : null;
  return store;
}

export class Storage {
  store: Store;
  /** Called when saving failed (the storage is full, say), with the reason. */
  onSaveError: (message: string) => void = () => {};

  constructor(private readonly backend: KeyValue = window.localStorage) {
    this.store = Storage.load(backend);
  }

  private static load(backend: KeyValue): Store {
    try {
      const text = backend.getItem(STORAGE_KEY);
      if (text !== null) {
        return readStore(JSON.parse(text));
      }
    } catch (error) {
      console.warn("Could not read the saved data; starting afresh.", error);
      // NOTE: Keep the unreadable data, so that nothing is lost for good.
      try {
        const text = backend.getItem(STORAGE_KEY);
        if (text !== null) {
          backend.setItem(`${STORAGE_KEY}-unreadable-${Date.now()}`, text);
        }
      } catch {
        // NOTE: Nothing more to do.
      }
    }
    return emptyStore();
  }

  /** Save everything; false (and onSaveError) if the browser refused. */
  save(): boolean {
    try {
      this.backend.setItem(STORAGE_KEY, JSON.stringify(this.store));
      return true;
    } catch (error) {
      const full = error instanceof DOMException && (error.name === "QuotaExceededError" || error.code === 22);
      this.onSaveError(
        full
          ? t("storage.full")
          : t("storage.save_failed", { error: String(error) }),
      );
      return false;
    }
  }

  // ------------------------------------------------------------ the decks

  get decks(): Deck[] {
    return this.store.decks;
  }

  deck(id: string | null): Deck | null {
    return this.store.decks.find((d) => d.id === id) ?? null;
  }

  /** Add a deck, or replace the one of the same id. */
  putDeck(deck: Deck): boolean {
    deck.updated = Date.now();
    const i = this.store.decks.findIndex((d) => d.id === deck.id);
    if (i >= 0) {
      this.store.decks[i] = deck;
    } else {
      this.store.decks.push(deck);
    }
    return this.save();
  }

  deleteDeck(id: string): void {
    this.store.decks = this.store.decks.filter((d) => d.id !== id);
    for (const s of this.store.sessions) {
      delete s.progress[id];
      delete s.progress2[id];
      if (s.deckId === id) {
        s.deckId = null;
      }
    }
    this.save();
  }

  // ------------------------------------------------------------ the sessions

  /** The sessions, the most recently played first. */
  sessions(): Session[] {
    return [...this.store.sessions].sort((a, b) => b.updated - a.updated);
  }

  lastSession(): Session | null {
    return this.store.sessions.find((s) => s.id === this.store.lastSessionId) ?? this.sessions()[0] ?? null;
  }

  session(id: string): Session | null {
    return this.store.sessions.find((s) => s.id === id) ?? null;
  }

  createSession(name: string): Session {
    // NOTE: No boxers given: they are named "Boxer 1" and "Boxer 2" until the players name them.
    const session = readSession({ name, boxers: [] });
    this.store.sessions.push(session);
    this.store.lastSessionId = session.id;
    this.save();
    return session;
  }

  deleteSession(id: string): void {
    this.store.sessions = this.store.sessions.filter((s) => s.id !== id);
    if (this.store.lastSessionId === id) {
      this.store.lastSessionId = null;
    }
    this.save();
  }

  /** Save the session (after it changed) and remember it as the last one. */
  touch(session: Session): void {
    session.updated = Date.now();
    this.store.lastSessionId = session.id;
    this.save();
  }

  // ------------------------------------------------------------ everything

  exportAll(): string {
    return JSON.stringify(this.store, null, 1);
  }

  /** Take over an export of everything: replace all, or merge it in (what has the same id is replaced). */
  importAll(data: unknown, mode: "replace" | "merge"): boolean {
    const incoming = readStore(data);
    if (mode === "replace") {
      this.store = incoming;
    } else {
      for (const deck of incoming.decks) {
        const i = this.store.decks.findIndex((d) => d.id === deck.id);
        i >= 0 ? (this.store.decks[i] = deck) : this.store.decks.push(deck);
      }
      for (const session of incoming.sessions) {
        const i = this.store.sessions.findIndex((s) => s.id === session.id);
        i >= 0 ? (this.store.sessions[i] = session) : this.store.sessions.push(session);
      }
      this.store.installed = [...new Set([...this.store.installed, ...incoming.installed])];
    }
    return this.save();
  }
}

/** The progress of a session in a deck (created on first use): of its first boxer, or of the second. */
export function progressOf(session: Session, deckId: string, boxer = 0): DeckProgress {
  return ((boxer === 0 ? session.progress : session.progress2)[deckId] ??= newProgress());
}

/**
 * How many levels of a deck are open: at least the first, and at most all. The level after a won one is open too, even
 * if the deck got it only after the win (e.g., a deck of a single level which the editor gave a second one).
 */
export function openedLevels(progress: DeckProgress, deck: Deck): number {
  let won = 0;
  while (won < deck.levels.length && (progress.stars[deck.levels[won].id] ?? 0) > 0) {
    won++;
  }
  return Math.min(Math.max(1, progress.opened, won + 1), Math.max(1, deck.levels.length));
}

/** Record a won level: its stars, and open the next one. */
export function recordWin(progress: DeckProgress, levelIndex: number, levelId: string, stars: number, levelCount: number): boolean {
  progress.stars[levelId] = Math.max(progress.stars[levelId] ?? 0, stars);
  const before = progress.opened;
  progress.opened = Math.min(levelCount, Math.max(progress.opened, levelIndex + 2));
  return progress.opened > before;
}
