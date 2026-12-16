// Import from Anki (a deck shared on AnkiWeb, or exported from Anki or
// AnkiDroid): a package (.apkg, or a whole collection, .colpkg) becomes decks,
// and the progress of its cards becomes the progress of the flashcards.
//
// Only the basic features of Anki are covered, and a package which uses any
// other is refused as a whole, with what it uses, rather than imported in part:
//
// * the note types of the plain kind whose cards show one field on the front,
//   and the front and one field on the back ("Basic", "Basic (and reversed
//   card)", and the like); not cloze, type-in, conditional or styled templates,
//   nor fields which no card shows;
// * text and pictures (PNG, JPEG, GIF, WebP, AVIF, SVG) in the fields; not
//   sounds, videos, LaTeX or MathJax;
// * the scheduling of the default scheduler (SM-2): new, learning, review and
//   relearning cards, and buried ones (they are simply due); not suspended
//   cards, filtered decks, nor the memory states of FSRS.
//
// A package is a zip: the collection (an SQLite database: collection.anki2 of
// the oldest Anki, collection.anki21, or collection.anki21b compressed with
// zstd, whose note types are in tables of their own), the list of the media
// ("media": JSON, or in the newest format zstd-compressed protobuf) and the
// media files, named 0, 1, 2, ...

import type { Database, SqlJsStatic } from "sql.js";
import { OPTIONS, dayOf, startOfDay, type ReviewState } from "../quiz/review";
import type { Choices, Deck } from "./model";
import { readDeck } from "./interchange";
import { formatNumber, t, tn } from "../i18n";

export interface AnkiImport {
  decks: Deck[];
  /** The progress of the cards of each deck, by deck id and card id. */
  review: Record<string, Record<string, ReviewState>>;
  /** How many cards are new, and how many in progress (learning or review). */
  fresh: number;
  started: number;
}

/** The package uses features which are not covered: nothing is imported. */
export class AnkiRefused extends Error {
  constructor(readonly problems: string[]) {
    super(t("anki.refused", { problems: problems.join("\n• ") }));
  }
}

const CARDS_PER_LEVEL = 20;
const MAX_CARDS = 10_000;
const MAX_PICTURE = 250 * 1024;
const MAX_PICTURES = 3 * 1024 * 1024;
const IMAGE_TYPES: Record<string, string> = {
  png: "image/png",
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  gif: "image/gif",
  webp: "image/webp",
  avif: "image/avif",
  svg: "image/svg+xml",
};

/** Load SQLite (WebAssembly) in the browser, only when a package is imported. */
export async function loadSql(): Promise<SqlJsStatic> {
  const [{ default: init }, { default: wasm }] = await Promise.all([import("sql.js"), import("sql.js/dist/sql-wasm-browser.wasm?url")]);
  return init({ locateFile: () => wasm });
}

// ---------------------------------------------------------------- the formats

const ZSTD = [0x28, 0xb5, 0x2f, 0xfd];

async function unzstd(data: Uint8Array): Promise<Uint8Array> {
  if (!ZSTD.every((b, i) => data[i] === b)) {
    return data;
  }
  const { decompress } = await import("fzstd");
  return decompress(data);
}

/** The fields of a protobuf message: number → values (numbers for varints, bytes for the rest). */
function protobuf(data: Uint8Array): Map<number, (number | Uint8Array)[]> {
  const fields = new Map<number, (number | Uint8Array)[]>();
  let i = 0;
  const varint = (): number => {
    let value = 0;
    let scale = 1;
    for (;;) {
      if (i >= data.length) throw new Error(t("anki.broken_protobuf"));
      const b = data[i++];
      value += (b & 0x7f) * scale;
      scale *= 128;
      if (b < 0x80) return value;
    }
  };
  while (i < data.length) {
    const key = varint();
    const number = Math.floor(key / 8);
    let value: number | Uint8Array;
    switch (key & 7) {
      case 0:
        value = varint();
        break;
      case 1:
        value = data.subarray(i, (i += 8));
        break;
      case 2: {
        const length = varint();
        value = data.subarray(i, (i += length));
        break;
      }
      case 5:
        value = data.subarray(i, (i += 4));
        break;
      default:
        throw new Error(t("anki.broken_protobuf"));
    }
    fields.set(number, [...(fields.get(number) ?? []), value]);
  }
  return fields;
}

const utf8 = new TextDecoder();

function protoText(fields: Map<number, (number | Uint8Array)[]>, number: number): string {
  const v = fields.get(number)?.[0];
  return v instanceof Uint8Array ? utf8.decode(v) : "";
}

function protoNumber(fields: Map<number, (number | Uint8Array)[]>, number: number): number {
  const v = fields.get(number)?.[0];
  return typeof v === "number" ? v : 0;
}

function rows(db: Database, sql: string): Record<string, unknown>[] {
  const result: Record<string, unknown>[] = [];
  const statement = db.prepare(sql);
  while (statement.step()) {
    result.push(statement.getAsObject());
  }
  statement.free();
  return result;
}

function hasTable(db: Database, name: string): boolean {
  return rows(db, `select name from sqlite_master where type = 'table' and name = '${name}'`).length > 0;
}

interface NoteType {
  name: string;
  cloze: boolean;
  fields: string[];
  templates: { name: string; front: string; back: string }[];
}

interface AnkiDeck {
  name: string;
  filtered: boolean;
}

function noteTypes(db: Database): Map<number, NoteType> {
  const types = new Map<number, NoteType>();
  if (hasTable(db, "notetypes")) {
    for (const r of rows(db, "select id, name, config from notetypes")) {
      types.set(Number(r.id), { name: String(r.name), cloze: protoNumber(protobuf(r.config as Uint8Array), 1) === 1, fields: [], templates: [] });
    }
    const byOrder = (a: Record<string, unknown>, b: Record<string, unknown>) => Number(a.ntid) - Number(b.ntid) || Number(a.ord) - Number(b.ord);
    for (const r of rows(db, "select ntid, ord, name from fields").sort(byOrder)) {
      types.get(Number(r.ntid))?.fields.push(String(r.name));
    }
    for (const r of rows(db, "select ntid, ord, name, config from templates").sort(byOrder)) {
      const config = protobuf(r.config as Uint8Array);
      types.get(Number(r.ntid))?.templates.push({ name: String(r.name), front: protoText(config, 1), back: protoText(config, 2) });
    }
  } else {
    const models = JSON.parse(String(rows(db, "select models from col")[0].models)) as Record<string, any>;
    for (const [id, m] of Object.entries(models)) {
      types.set(Number(id), {
        name: String(m.name),
        cloze: m.type === 1,
        fields: (m.flds ?? []).map((f: any) => String(f.name)),
        templates: (m.tmpls ?? []).map((tm: any) => ({ name: String(tm.name), front: String(tm.qfmt), back: String(tm.afmt) })),
      });
    }
  }
  return types;
}

function ankiDecks(db: Database): Map<number, AnkiDeck> {
  const decks = new Map<number, AnkiDeck>();
  if (hasTable(db, "decks") && !rows(db, "pragma table_info(decks)").every((c) => c.name !== "kind")) {
    for (const r of rows(db, "select id, name, kind from decks")) {
      decks.set(Number(r.id), { name: String(r.name).split("\x1f").join(" › "), filtered: protobuf(r.kind as Uint8Array).has(2) });
    }
  } else {
    const json = JSON.parse(String(rows(db, "select decks from col")[0].decks)) as Record<string, any>;
    for (const [id, d] of Object.entries(json)) {
      decks.set(Number(id), { name: String(d.name).split("::").join(" › "), filtered: d.dyn === 1 || d.dyn === true });
    }
  }
  return decks;
}

/** The media: name → its bytes. */
async function media(files: Record<string, Uint8Array>): Promise<Map<string, Uint8Array>> {
  const result = new Map<string, Uint8Array>();
  const list = files["media"];
  if (list === undefined) {
    return result;
  }
  const raw = await unzstd(list);
  const names = new Map<string, string>();
  if (raw[0] === 0x7b /* { */) {
    for (const [file, name] of Object.entries(JSON.parse(utf8.decode(raw)) as Record<string, string>)) {
      names.set(file, name);
    }
  } else {
    (protobuf(raw).get(1) ?? []).forEach((entry, i) => {
      const e = protobuf(entry as Uint8Array);
      names.set(String(e.has(255) ? protoNumber(e, 255) : i), protoText(e, 1));
    });
  }
  // NOTE: In the newest format (its list of the media is protobuf), the files are compressed with zstd as well.
  const compressed = raw[0] !== 0x7b;
  for (const [file, name] of names) {
    if (files[file] !== undefined) {
      result.set(name, compressed ? await unzstd(files[file]) : files[file]);
    }
  }
  return result;
}

// ---------------------------------------------------------------- the templates

/** The field a side shows, if the template is a basic one: "{{Field}}"; the back: "{{FrontSide}}", maybe a rule, "{{Field}}". */
function basicTemplate(type: NoteType, front: string, back: string): { front: number; back: number } | null {
  const field = (text: string): number => {
    const m = /^\{\{([^{}#^/:!=]+)\}\}$/.exec(text.trim());
    return m === null ? -1 : type.fields.indexOf(m[1].trim());
  };
  const b = /^\{\{FrontSide\}\}\s*(?:<hr\s+id\s*=\s*["']?answer["']?\s*\/?>\s*)?(\{\{[^{}]+\}\})\s*$/.exec(back.trim());
  const f = field(front);
  const a = b === null ? -1 : field(b[1]);
  return f < 0 || a < 0 || f === a ? null : { front: f, back: a };
}

// ---------------------------------------------------------------- reading a package

function decode(text: string): string {
  return text.replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">");
}

function base64(bytes: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

/** Read an Anki package. Throws AnkiRefused when it uses what is not covered, and an Error when it is no package. */
export async function readAnkiPackage(bytes: Uint8Array, sql: SqlJsStatic, now = Date.now()): Promise<AnkiImport> {
  const { unzipSync } = await import("fflate");
  let files: Record<string, Uint8Array>;
  try {
    files = unzipSync(bytes);
  } catch {
    throw new Error(t("anki.not_zip"));
  }
  const name = ["collection.anki21b", "collection.anki21", "collection.anki2"].find((n) => files[n] !== undefined);
  if (name === undefined) {
    throw new Error(t("anki.no_collection"));
  }
  let db = new sql.Database(await unzstd(files[name]));
  try {
    // NOTE: The newest collections sort names with a collation of Anki's own ("unicase"), which SQLite does not know
    // here. The import only reads: the copy in memory goes without it (and without the indexes which use it).
    if (rows(db, "select name from sqlite_master where sql like '%unicase%'").length > 0) {
      db.exec(
        "pragma writable_schema = on; delete from sqlite_master where type = 'index' and sql like '%unicase%'; " +
          "update sqlite_master set sql = replace(replace(sql, 'COLLATE unicase', ''), 'collate unicase', '') where sql like '%unicase%'; " +
          "pragma writable_schema = off;",
      );
      const copy = db.export();
      db.close();
      db = new sql.Database(copy);
    }
    return await readCollection(db, await media(files), now);
  } finally {
    db.close();
  }
}

async function readCollection(db: Database, mediaFiles: Map<string, Uint8Array>, now: number): Promise<AnkiImport> {
  const problems = new Map<string, Set<string>>();
  const problem = (what: string, example: string) => {
    if (!problems.has(what)) problems.set(what, new Set());
    const examples = problems.get(what)!;
    if (examples.size < 3) examples.add(example.length > 60 ? `${example.slice(0, 57)}…` : example);
  };

  const types = noteTypes(db);
  const decks = ankiDecks(db);
  const created = Number(rows(db, "select crt from col")[0].crt) * 1000;
  const notes = new Map<number, { type: number; fields: string[] }>();
  for (const r of rows(db, "select id, mid, flds from notes")) {
    notes.set(Number(r.id), { type: Number(r.mid), fields: String(r.flds).split("\x1f") });
  }
  const cards = rows(db, "select id, nid, did, ord, type, queue, due, ivl, factor, reps, lapses, left, odid, data from cards order by nid, ord");
  if (cards.length > MAX_CARDS) {
    throw new AnkiRefused([t("anki.problem.too_many_cards", { max: MAX_CARDS, count: cards.length })]);
  }

  // NOTE: The note types: only the basic ones, and every field which has content is shown by a card.
  const templates = new Map<number, ({ front: number; back: number } | null)[]>();
  for (const [id, type] of types) {
    templates.set(
      id,
      type.templates.map((tm) => (type.cloze ? null : basicTemplate(type, tm.front, tm.back))),
    );
  }
  const usedTypes = new Set([...notes.values()].map((n) => n.type));
  for (const id of usedTypes) {
    const type = types.get(id);
    if (type === undefined) {
      problem(t("anki.problem.missing_note_type"), String(id));
      continue;
    }
    if (type.cloze) {
      problem(t("anki.problem.cloze"), type.name);
    }
    type.templates.forEach((template, i) => {
      if (!type.cloze && templates.get(id)![i] === null) {
        problem(t("anki.problem.templates"), `${type.name}: ${template.name}`);
      }
    });
  }

  const pictures = new Map<string, string>();
  let pictureBytes = 0;
  const picture = (src: string): string | null => {
    const file = [src, decode(src), (() => { try { return decodeURIComponent(decode(src)); } catch { return src; } })()].find((n) => mediaFiles.has(n));
    if (file === undefined) {
      problem(t("anki.problem.missing_pictures"), src);
      return null;
    }
    const type = IMAGE_TYPES[file.split(".").pop()!.toLowerCase()];
    if (type === undefined) {
      problem(t("anki.problem.media"), file);
      return null;
    }
    if (!pictures.has(file)) {
      const data = mediaFiles.get(file)!;
      if (data.length > MAX_PICTURE) {
        problem(t("anki.problem.picture_too_large", { size: MAX_PICTURE / 1024 }), file);
        return null;
      }
      pictureBytes += data.length;
      pictures.set(file, `data:${type};base64,${base64(data)}`);
    }
    return pictures.get(file)!;
  };
  const field = (html: string): string => {
    if (/\[sound:/i.test(html) || /<(audio|video|source|object|embed|iframe)\b/i.test(html)) problem(t("anki.problem.sounds"), html);
    if (/\[(latex|\$\$?)\]/i.test(html) || /\\\(|\\\[/.test(html)) problem(t("anki.problem.latex"), html);
    return html.replace(/(<img\b[^>]*?\bsrc\s*=\s*)(["']?)([^"'\s>]+)\2/gi, (all, before: string, _quote: string, src: string) => {
      if (/^(https?:|data:)/i.test(src)) {
        problem(t("anki.problem.web_pictures"), src);
        return all;
      }
      const url = picture(src);
      return url === null ? all : `${before}"${url}"`;
    });
  };

  // NOTE: The fields which no card of their note type shows must be empty: else what they hold would be lost.
  for (const note of notes.values()) {
    const type = types.get(note.type);
    const shown = new Set((templates.get(note.type) ?? []).flatMap((tm) => (tm === null ? [] : [tm.front, tm.back])));
    if (type !== undefined && !type.cloze) {
      note.fields.forEach((value, i) => {
        if (!shown.has(i) && value.replace(/<[^>]*>|&nbsp;|\s/g, "") !== "") {
          problem(t("anki.problem.hidden_fields"), `${type.name}: ${type.fields[i]}`);
        }
      });
    }
  }

  const byDeck = new Map<number, { card: Record<string, unknown>; prompt: string; answer: string }[]>();
  const review: Record<string, Record<string, ReviewState>> = {};
  let fresh = 0;
  let started = 0;
  for (const c of cards) {
    const note = notes.get(Number(c.nid));
    const template = note === undefined ? undefined : templates.get(note.type)?.[Number(c.ord)];
    if (note === undefined) {
      problem(t("anki.problem.orphan_cards"), String(c.id));
      continue;
    }
    if (Number(c.queue) === -1) problem(t("anki.problem.suspended"), plain(note.fields[0]));
    if (Number(c.odid) !== 0 || decks.get(Number(c.did))?.filtered) problem(t("anki.problem.filtered"), decks.get(Number(c.did))?.name ?? String(c.did));
    if (/"[sd]"\s*:\s*[\d.]/.test(String(c.data ?? ""))) problem(t("anki.problem.fsrs"), plain(note.fields[0]));
    if (template === undefined || template === null) continue;
    const entry = { card: c, prompt: field(note.fields[template.front] ?? ""), answer: field(note.fields[template.back] ?? "") };
    const did = Number(c.did);
    byDeck.set(did, [...(byDeck.get(did) ?? []), entry]);
  }
  if (pictureBytes > MAX_PICTURES) {
    problem(t("anki.problem.pictures_too_large", { size: MAX_PICTURES / 1024 / 1024 }), t("anki.megabytes", { size: formatNumber(pictureBytes / 1024 / 1024, 1) }));
  }
  if (problems.size > 0) {
    throw new AnkiRefused(
      [...problems].map(([what, examples]) => t("anki.problem.example", { problem: what, examples: [...examples].map((e) => t("anki.problem.quoted", { text: e })).join(", ") })),
    );
  }
  if (byDeck.size === 0) {
    throw new Error(t("anki.no_cards"));
  }

  const result: Deck[] = [];
  for (const [did, entries] of byDeck) {
    const deckId = `anki-${did}`;
    const states: Record<string, ReviewState> = {};
    const levels = [];
    for (let i = 0; i < entries.length; i += CARDS_PER_LEVEL) {
      const chunk = entries.slice(i, i + CARDS_PER_LEVEL);
      const answers = new Set(chunk.map((e) => e.answer.trim()));
      const choices: Choices = answers.size >= 4 ? 4 : 2;
      levels.push({
        id: `${deckId}-${i / CARDS_PER_LEVEL + 1}`,
        title: t("anki.level_title", { from: i + 1, to: i + chunk.length }),
        choices,
        review: false,
        cards: chunk.map((e) => ({ id: `anki-${e.card.id}`, prompt: e.prompt, answer: e.answer, wrong: [] })),
      });
    }
    for (const e of entries) {
      const state = progress(e.card, created, now);
      if (state === null) fresh++;
      else {
        started++;
        states[`anki-${e.card.id}`] = state;
      }
    }
    const deck = readDeck({
      id: deckId,
      title: decks.get(did)?.name ?? t("anki.deck_title"),
      description: tn("anki.deck_description", entries.length),
      levels,
      created: now,
      updated: now,
    });
    result.push(deck);
    review[deck.id] = states;
  }
  return { decks: result, review, fresh, started };
}

function plain(html: string): string {
  return html.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim();
}

/** The progress of an Anki card, in the terms of the flashcards; null for a new card. */
function progress(c: Record<string, unknown>, created: number, now: number): ReviewState | null {
  const type = Number(c.type);
  const queue = Number(c.queue);
  const due = Number(c.due);
  const ease = Number(c.factor) > 0 ? Number(c.factor) / 1000 : OPTIONS.startingEase;
  const base = { ease, reps: Number(c.reps), lapses: Number(c.lapses), last: now };
  // NOTE: Anki counts the days of a review from the creation of the collection, by the time gone since then: today
  // is the day number of the time gone in whole days. Which calendar day the creation falls on depends on the time
  // zone (a collection created at the rollover in Zurich was created on the day before in London), so go from today.
  const today = Math.floor((now - created) / (24 * 60 * 60 * 1000));
  const dayDue = (days: number) => startOfDay(dayOf(now) + days - today);
  switch (type) {
    case 0:
      return null;
    case 2:
      return { ...base, queue: "review", step: 0, interval: Math.max(1, Number(c.ivl)), due: dayDue(due) };
    case 1:
    case 3: {
      const steps = type === 3 ? OPTIONS.relearnSteps : OPTIONS.learnSteps;
      const left = Number(c.left) % 1000;
      const step = Math.min(steps.length - 1, Math.max(0, steps.length - left));
      // NOTE: A learning card is due at a time (seconds), or on a day when its step is a day or more (queue 3).
      const at = queue === 3 ? dayDue(due) : due * 1000;
      return { ...base, queue: type === 3 ? "relearning" : "learning", step, interval: Math.max(type === 3 ? 1 : 0, Number(c.ivl)), due: at };
    }
    default:
      return null;
  }
}
