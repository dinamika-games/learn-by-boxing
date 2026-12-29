// Reading and writing the decks: as JSON, and as a plain HTML page with a
// table per level (one card a row: the prompt, the answer, then the wrong
// answers), which opens in any browser, prints, and can be written in any
// editor which saves tables as HTML.
//
// Nothing read is trusted: every field is checked, every text is cut to a
// length, every id is checked (or made anew), and all the HTML is sanitized.

import type { BoxerColors, Session, SessionBoxer } from "../storage";
import { PLAYER_LOOKS } from "../game/characters";
import type { CardStat } from "../quiz/quiz";
import type { ReviewDay, ReviewState } from "../quiz/review";
import { MAX_EXTRA_SECONDS, QUIZ_EXTRA_SECONDS, initialTiming, type InputMode, type Timing } from "../quiz/timing";
import { t, tn } from "../i18n";
import { CHOICES, newId, type Card, type CardTexts, type Choices, type Deck, type DeckTexts, type Level } from "./model";
import { escapeHtml, sanitize, sanitizeToFragment } from "./sanitize";

const LIMITS = { title: 200, description: 4000, levels: 500, cards: 2000, wrong: 20, name: 40, sessions: 1000, translations: 50, extraSeconds: MAX_EXTRA_SECONDS };

type Raw = Record<string, unknown>;

function object(value: unknown): Raw {
  return typeof value === "object" && value !== null && !Array.isArray(value) ? (value as Raw) : {};
}

function text(value: unknown, max: number, fallback = ""): string {
  return typeof value === "string" ? value.replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f]/g, "").slice(0, max) : fallback;
}

function id(value: unknown): string {
  return typeof value === "string" && /^[A-Za-z0-9_-]{1,64}$/.test(value) ? value : newId();
}

function finite(value: unknown, fallback: number, min = -Infinity, max = Infinity): number {
  return typeof value === "number" && Number.isFinite(value) ? Math.min(max, Math.max(min, value)) : fallback;
}

function html(value: unknown): string {
  return typeof value === "string" ? sanitize(value) : "";
}

function choices(value: unknown): Choices {
  const n = typeof value === "string" ? Number(value) : value;
  return (CHOICES as readonly unknown[]).includes(n) ? (n as Choices) : 4;
}

function lang(value: unknown): string {
  const l = text(value, 35).trim();
  return /^[a-z]{1,8}(-[a-z0-9]{1,8})*$/i.test(l) ? l : "";
}

export function readCard(value: unknown): Card {
  const raw = object(value);
  const wrong = Array.isArray(raw.wrong) ? raw.wrong.slice(0, LIMITS.wrong).map(html).filter((w) => w.trim() !== "") : [];
  return { id: id(raw.id), prompt: html(raw.prompt), answer: html(raw.answer), wrong };
}

export function readLevel(value: unknown, index = 0): Level {
  const raw = object(value);
  return {
    id: id(raw.id),
    title: text(raw.title, LIMITS.title).trim() || t("model.level_title", { n: index + 1 }),
    choices: choices(raw.choices),
    review: raw.review === true || raw.review === "true",
    cards: Array.isArray(raw.cards) ? raw.cards.slice(0, LIMITS.cards).map(readCard) : [],
  };
}

/** The extra seconds of a deck which does not say them. */
function defaultExtraSeconds(deckId: string): number {
  // NOTE: The quizzes for the school stored or exported before there were extra seconds get them too.
  return /^mu-grade-\d-\d$/.test(deckId) ? QUIZ_EXTRA_SECONDS : 0;
}

/** Read a deck: a bare one, or one wrapped as an export ({ kind: "deck", deck }). */
export function readDeck(value: unknown): Deck {
  let raw = object(value);
  if (raw.kind === "deck" && typeof raw.deck === "object") {
    raw = object(raw.deck);
  }
  if (!Array.isArray(raw.levels)) {
    throw new Error(t("deckfile.not_a_deck"));
  }
  const now = Date.now();
  const levels = raw.levels.slice(0, LIMITS.levels).map(readLevel);
  const own = lang(raw.lang);
  const deckId = id(raw.id);
  return {
    id: deckId,
    title: text(raw.title, LIMITS.title).trim() || t("deckfile.untitled"),
    description: text(raw.description, LIMITS.description),
    lang: own,
    extraSeconds: finite(raw.extraSeconds, defaultExtraSeconds(deckId), 0, LIMITS.extraSeconds),
    levels,
    translations: readTranslations(raw.translations, levels, own),
    created: finite(raw.created, now, 0),
    updated: finite(raw.updated, now, 0),
  };
}

function readCardTexts(value: unknown): CardTexts {
  const raw = object(value);
  const wrong = Array.isArray(raw.wrong) ? raw.wrong.slice(0, LIMITS.wrong).map(html).filter((w) => w.trim() !== "") : [];
  return { prompt: html(raw.prompt), answer: html(raw.answer), wrong };
}

/** The translations of a deck: by language, each only of the levels and the cards the deck has. */
export function readTranslations(value: unknown, levels: Level[], own: string): Record<string, DeckTexts> {
  const levelIds = new Set(levels.map((l) => l.id));
  const cardIds = new Set(levels.flatMap((l) => l.cards.map((c) => c.id)));
  const translations: Record<string, DeckTexts> = {};
  for (const [code, texts] of Object.entries(object(value)).slice(0, LIMITS.translations)) {
    if (lang(code) !== code || code === own) {
      continue;
    }
    const raw = object(texts);
    translations[code] = {
      title: text(raw.title, LIMITS.title).trim(),
      description: text(raw.description, LIMITS.description),
      levels: Object.fromEntries(
        Object.entries(object(raw.levels))
          .filter(([levelId]) => levelIds.has(levelId))
          .map(([levelId, title]) => [levelId, text(title, LIMITS.title).trim()]),
      ),
      cards: Object.fromEntries(
        Object.entries(object(raw.cards))
          .filter(([cardId]) => cardIds.has(cardId))
          .map(([cardId, card]) => [cardId, readCardTexts(card)]),
      ),
    };
  }
  return translations;
}

function readTiming(value: unknown, mode: InputMode): Timing {
  const raw = object(value);
  const start = initialTiming(mode);
  return { reaction: finite(raw.reaction, start.reaction, 0.1, 60), limit: finite(raw.limit, start.limit, 0.5, 60) };
}

function readStats(value: unknown): Record<string, CardStat> {
  const stats: Record<string, CardStat> = {};
  for (const [key, stat] of Object.entries(object(value)).slice(0, 100_000)) {
    if (/^[A-Za-z0-9_-]{1,64}$/.test(key)) {
      const s = object(stat);
      stats[key] = { seen: finite(s.seen, 0, 0), correct: finite(s.correct, 0, 0), trouble: finite(s.trouble, 0, 0, 3) };
    }
  }
  return stats;
}

function readReview(value: unknown): Record<string, ReviewState> {
  const review: Record<string, ReviewState> = {};
  const day = 24 * 3600 * 1000;
  for (const [key, state] of Object.entries(object(value)).slice(0, 100_000)) {
    if (/^[A-Za-z0-9_-]{1,64}$/.test(key)) {
      const s = object(state);
      const queue = s.queue === "learning" || s.queue === "review" || s.queue === "relearning" ? s.queue : null;
      // NOTE: The first flashcards (before the scheduling of Anki) kept the interval in milliseconds, and no queue.
      const interval = queue === null ? finite(s.interval, 0, 0) / day : finite(s.interval, 0, 0, 36500);
      review[key] = {
        queue: queue ?? (interval >= 1 ? "review" : "learning"),
        step: Math.round(finite(s.step, 0, 0, 10)),
        due: finite(s.due, 0, 0),
        interval: queue === null ? Math.min(36500, Math.round(interval)) : interval,
        ease: finite(s.ease, 2.5, 1.3, 5),
        reps: Math.round(finite(s.reps, 0, 0)),
        lapses: Math.round(finite(s.lapses, 0, 0)),
        last: finite(s.last, 0, 0),
      };
    }
  }
  return review;
}

function readReviewDay(value: unknown): ReviewDay {
  const d = object(value);
  return { day: Math.round(finite(d.day, 0, 0)), fresh: Math.round(finite(d.fresh, 0, 0)), reviews: Math.round(finite(d.reviews, 0, 0)) };
}

/** The colors of a boxer: each a color 0xRRGGBB, else the one the player's boxer has by default. */
function readColors(value: unknown): BoxerColors {
  const raw = object(value);
  const color = (v: unknown, fallback: number) => (Number.isInteger(v) && (v as number) >= 0 && (v as number) <= 0xffffff ? (v as number) : fallback);
  return {
    hair: color(raw.hair, PLAYER_LOOKS.hair),
    trunks: color(raw.trunks, PLAYER_LOOKS.trunks),
    gloves: color(raw.gloves, PLAYER_LOOKS.gloves),
    boots: color(raw.boots, PLAYER_LOOKS.boots),
  };
}

function readProgress(value: unknown): Session["progress"] {
  const progress: Session["progress"] = {};
  for (const [deckId, p] of Object.entries(object(value)).slice(0, 10_000)) {
    if (!/^[A-Za-z0-9_-]{1,64}$/.test(deckId)) {
      continue;
    }
    const r = object(p);
    const stars: Record<string, number> = {};
    for (const [levelId, n] of Object.entries(object(r.stars))) {
      if (/^[A-Za-z0-9_-]{1,64}$/.test(levelId)) {
        stars[levelId] = Math.round(finite(n, 0, 0, 3));
      }
    }
    const timing = object(r.timing);
    progress[deckId] = {
      opened: Math.round(finite(r.opened, 1, 1, LIMITS.levels)),
      stars,
      stats: readStats(r.stats),
      timing: { camera: readTiming(timing.camera, "camera"), keys: readTiming(timing.keys, "keys") },
      review: readReview(r.review),
      reviewDay: readReviewDay(r.reviewDay),
    };
  }
  return progress;
}

/** The colors the second boxer has by default: other than those of the first, so that the two tell apart. */
const SECOND_COLORS: BoxerColors = { hair: 0x4e342e, trunks: 0x1f4fd1, gloves: 0x1f4fd1, boots: 0x111111 };

function readBoxer(value: unknown, fallback: { name: string; colors: BoxerColors }): SessionBoxer {
  const raw = object(value);
  return {
    name: text(raw.name, LIMITS.name).trim() || fallback.name,
    // NOTE: The sessions from before the choice, and the backups of them, box with the male figure as they did.
    body: raw.body === "female" ? "female" : "male",
    colors: raw.colors === undefined ? { ...fallback.colors } : readColors(raw.colors),
    wins: Math.round(finite(raw.wins, 0, 0)),
  };
}

export function readSession(value: unknown): Session {
  const raw = object(value);
  const now = Date.now();
  const name = text(raw.name, LIMITS.name).trim() || t("deckfile.default_player");
  const boxers = Array.isArray(raw.boxers) ? raw.boxers : [];
  const first = t("boxer.number", { n: 1 });
  const second = t("boxer.number", { n: 2 });
  const defaults = readColors(undefined);
  const totals = object(raw.totals);
  return {
    id: id(raw.id),
    name,
    created: finite(raw.created, now, 0),
    updated: finite(raw.updated, now, 0),
    deckId: typeof raw.deckId === "string" && /^[A-Za-z0-9_-]{1,64}$/.test(raw.deckId) ? raw.deckId : null,
    input: raw.input === "keys" ? "keys" : "camera",
    // NOTE: A session from before the two boxers was the one of a player: its name and its boxer are the first boxer.
    boxers: [
      readBoxer(boxers[0] ?? { name: raw.boxers === undefined ? name : first, body: raw.body, colors: raw.colors }, { name: first, colors: defaults }),
      readBoxer(boxers[1], { name: second, colors: SECOND_COLORS }),
    ],
    paired: raw.paired === true,
    mode: raw.mode === "sparring" || raw.mode === "first" ? raw.mode : "single",
    coached: raw.coached === true,
    progress: readProgress(raw.progress),
    progress2: readProgress(raw.progress2),
    totals: {
      fights: finite(totals.fights, 0, 0),
      wins: finite(totals.wins, 0, 0),
      punches: finite(totals.punches, 0, 0),
      hits: finite(totals.hits, 0, 0),
    },
  };
}

// ---------------------------------------------------------------- JSON

export function deckToJson(deck: Deck): string {
  return JSON.stringify({ app: "learn-by-boxing", kind: "deck", version: 1, deck }, null, 1);
}

export function deckFromJson(json: string): Deck {
  return readDeck(JSON.parse(json));
}

// ---------------------------------------------------------------- HTML

/** The sanitized HTML of a prompt or an answer, for the exported page. */
function cell(htmlText: string): string {
  return sanitize(htmlText);
}

/** The levels of a deck as sections with a table each, one card a row, in its own texts or in a translation's. */
function levelsHtml(deck: Deck, texts: DeckTexts | null): string {
  const cardOf = (card: Card): CardTexts => {
    const c = texts?.cards[card.id];
    return c === undefined ? (texts === null ? card : { prompt: "", answer: "", wrong: [] }) : c;
  };
  const maxWrong = Math.max(1, ...deck.levels.flatMap((l) => l.cards.map((c) => cardOf(c).wrong.length)));
  return deck.levels
    .map((level) => {
      const rows = level.cards
        .map((card) => {
          const c = cardOf(card);
          const wrong = Array.from({ length: maxWrong }, (_, i) => `<td>${c.wrong[i] === undefined ? "" : cell(c.wrong[i])}</td>`).join("");
          return `      <tr data-card-id="${escapeHtml(card.id)}"><td>${cell(c.prompt)}</td><td>${cell(c.answer)}</td>${wrong}</tr>`;
        })
        .join("\n");
      const title = texts === null ? level.title : (texts.levels[level.id] ?? "");
      return `
  <section data-level-id="${escapeHtml(level.id)}" data-choices="${level.choices}" data-review="${level.review}">
    <h2>${escapeHtml(title)}</h2>
    <p class="settings">${escapeHtml(tn(level.review ? "deckfile.page.settings_review" : "deckfile.page.settings", level.choices))}</p>
    <table>
      <thead><tr><th>${escapeHtml(t("deckfile.page.prompt"))}</th><th>${escapeHtml(t("deckfile.page.answer"))}</th><th colspan="${maxWrong}">${escapeHtml(t("deckfile.page.wrong"))}</th></tr></thead>
      <tbody>
${rows}
      </tbody>
    </table>
  </section>`;
    })
    .join("\n");
}

/** The deck as a page of its own: the levels as tables, which import back; then each translation, as an article of the same tables. */
export function deckToHtml(deck: Deck): string {
  const translations = Object.entries(deck.translations)
    .map(
      ([code, texts]) => `
<article data-learn-by-boxing="translation" lang="${escapeHtml(code)}">
  <h1>${escapeHtml(texts.title)}</h1>
  <p class="description">${escapeHtml(texts.description)}</p>
${levelsHtml(deck, texts)}
</article>`,
    )
    .join("\n");
  return `<!DOCTYPE html>
<html${deck.lang ? ` lang="${escapeHtml(deck.lang)}"` : ""}>
<head>
  <meta charset="utf-8" />
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src https: http: data:; style-src 'unsafe-inline'" />
  <meta name="generator" content="Learn by Boxing" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>${escapeHtml(deck.title)}</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 70rem; padding: 0 1rem; }
    table { border-collapse: collapse; width: 100%; margin-bottom: 2rem; }
    th, td { border: 1px solid #bbb; padding: 0.3rem 0.5rem; text-align: left; vertical-align: top; }
    th { background: #eee; }
    td img { max-width: 12rem; max-height: 8rem; }
    .settings { color: #666; margin-top: -0.5rem; }
    article + article { border-top: 3px solid #bbb; margin-top: 3rem; }
  </style>
</head>
<body>
<article data-learn-by-boxing="deck" data-deck-id="${escapeHtml(deck.id)}" data-extra-seconds="${deck.extraSeconds}">
  <h1>${escapeHtml(deck.title)}</h1>
  <p class="description">${escapeHtml(deck.description)}</p>
${levelsHtml(deck, null)}
</article>
${translations}
</body>
</html>
`;
}

/** The inner HTML of a parsed (inert) element, sanitized. */
function inner(element: Element): string {
  const holder = document.implementation.createHTMLDocument("").createElement("div");
  holder.appendChild(sanitizeToFragment(element.innerHTML));
  return holder.innerHTML.trim();
}

/**
 * Read a deck from an HTML page: the first <h1> is the title, the text of an
 * element of class "description" (or the first paragraph before the levels)
 * its description; every table is a level, titled by the heading before it,
 * one card a row (the prompt, the answer, then any wrong answers); the rows of
 * header cells only are skipped. The number of choices and the review come
 * from data-choices and data-review of the table or of its section, the extra
 * seconds to read a card from data-extra-seconds of the deck's article.
 */
export function deckFromHtml(page: string): Deck {
  const doc = new DOMParser().parseFromString(page, "text/html");
  const translated = Array.from(doc.querySelectorAll("[data-learn-by-boxing=translation]"));
  // NOTE: The translations are parts of the page of their own; all the rest is the deck as written.
  const outside = (element: Element) => element.closest("[data-learn-by-boxing=translation]") === null;
  // NOTE: A table inside a card is content, not a level.
  const levelTables = (root: ParentNode) => Array.from(root.querySelectorAll("table")).filter((table) => table.parentElement?.closest("table") == null);
  const tables = levelTables(doc).filter(outside);
  if (tables.length === 0) {
    throw new Error(t("deckfile.no_tables"));
  }
  const article = doc.querySelector("[data-learn-by-boxing=deck]");
  const extraSeconds = article?.getAttribute("data-extra-seconds") ?? null;
  const h1 = Array.from(doc.querySelectorAll("h1")).find(outside);
  const description = Array.from(doc.querySelectorAll(".description, h1 ~ p")).find(outside);
  const headings = Array.from(doc.querySelectorAll("h2, h3"));
  const levels = tables
    .map((table, index) => {
      const section = table.closest("[data-choices], [data-review], section");
      const attribute = (name: string) => table.getAttribute(name) ?? section?.getAttribute(name) ?? null;
      // NOTE: The level's title: the last heading before its table.
      const heading = headings.filter((h) => h.compareDocumentPosition(table) & Node.DOCUMENT_POSITION_FOLLOWING).pop();
      const cards: unknown[] = [];
      for (const row of Array.from(table.rows)) {
        const cells = Array.from(row.cells);
        if (cells.length < 2 || cells.every((c) => c.tagName === "TH")) {
          continue;
        }
        const [prompt, answer, ...wrong] = cells.map(inner);
        if (prompt === "" && answer === "") {
          continue;
        }
        cards.push({ id: row.getAttribute("data-card-id"), prompt, answer, wrong: wrong.filter((w) => w !== "") });
      }
      return readLevel(
        {
          id: section?.getAttribute("data-level-id"),
          title: heading?.textContent?.trim(),
          choices: attribute("data-choices") ?? 4,
          review: attribute("data-review") === "true",
          cards,
        },
        index,
      );
    });
  // NOTE: The rows of a translation are the cards of the same place in the deck (the ids say which, if they are there).
  const translations: Record<string, unknown> = {};
  for (const part of translated) {
    const code = part.getAttribute("lang") ?? "";
    const levelTexts: Record<string, string> = {};
    const cardTexts: Record<string, unknown> = {};
    levelTables(part).forEach((table, index) => {
      const section = table.closest("section");
      const level = levels.find((l) => l.id === section?.getAttribute("data-level-id")) ?? levels[index];
      if (level === undefined) {
        return;
      }
      const heading = headings.filter((h) => part.contains(h) && h.compareDocumentPosition(table) & Node.DOCUMENT_POSITION_FOLLOWING).pop();
      levelTexts[level.id] = heading?.textContent?.trim() ?? "";
      const rows = Array.from(table.rows).filter((row) => row.cells.length >= 2 && !Array.from(row.cells).every((c) => c.tagName === "TH"));
      rows.forEach((row, i) => {
        const card = level.cards.find((c) => c.id === row.getAttribute("data-card-id")) ?? level.cards[i];
        const [prompt, answer, ...wrong] = Array.from(row.cells).map(inner);
        if (card !== undefined && (prompt !== "" || answer !== "")) {
          cardTexts[card.id] = { prompt, answer, wrong };
        }
      });
    });
    translations[code] = {
      title: part.querySelector("h1")?.textContent?.trim() ?? "",
      description: part.querySelector(".description")?.textContent?.trim() ?? "",
      levels: levelTexts,
      cards: cardTexts,
    };
  }
  return readDeck({
    id: article?.getAttribute("data-deck-id"),
    title: h1?.textContent?.trim() ?? doc.title,
    description: description?.textContent?.trim() ?? "",
    lang: doc.documentElement.getAttribute("lang") ?? "",
    extraSeconds: extraSeconds === null ? undefined : Number(extraSeconds),
    levels,
    translations,
  });
}

/** Read a deck from a file: JSON or HTML, by its content. */
export function deckFromFile(content: string): Deck {
  const start = content.trimStart();
  if (start.startsWith("{")) {
    return deckFromJson(content);
  }
  if (start.startsWith("<")) {
    return deckFromHtml(content);
  }
  throw new Error(t("deckfile.not_json_or_html"));
}
