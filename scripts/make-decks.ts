// Make the decks of the library (public/decks/): hiragana and katakana (from
// the kana, their look-alikes and a list of words), the times tables,
// the capitals of Europe, the flags of the world, and the quizzes of "Mensch und
// Umwelt" for the primary school in Zurich (from scripts/mu-source/, in
// English, with translations into German, French and other languages). The ids are stable, so that the progress of the
// players survives a new run of this script.
//
// Run: npm run decks

import { createHash } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { levelsOf, lookalikeReadings, soundalikeReadings, type Script } from "./kana-source/data.ts";
import { pickMisreadings } from "./kana-source/words.ts";
import { QUIZ_EXTRA_SECONDS } from "../src/quiz/timing.ts";
import { LANGUAGES, readMuDecks, type Language, type MuDeck } from "./mu-source/read.ts";

interface Card {
  id: string;
  prompt: string;
  answer: string;
  wrong: string[];
}

interface Level {
  id: string;
  title: string;
  choices: 2 | 4 | 6;
  review: boolean;
  cards: Card[];
}

interface Deck {
  id: string;
  title: string;
  description: string;
  lang: string;
  /** Seconds to read a card, on top of the time to answer (none if left out). */
  extraSeconds?: number;
  levels: Level[];
  /** By language: the title, the description, the titles of the levels and the texts of the cards, by their ids. */
  translations?: Record<string, { title: string; description: string; levels: Record<string, string>; cards: Record<string, Omit<Card, "id">> }>;
  created: number;
  updated: number;
}

const target = join(dirname(fileURLToPath(import.meta.url)), "..", "public", "decks");
const CREATED = Date.UTC(2026, 11, 6);

const hash = (text: string) => createHash("sha256").update(text).digest("base64url").slice(0, 12);

function card(levelId: string, prompt: string, answer: string, wrong: string[] = []): Card {
  const unique = [...new Set(wrong)].filter((w) => w !== answer);
  return { id: hash(`${levelId}/${prompt}`), prompt, answer, wrong: unique };
}

function deck(id: string, title: string, description: string, lang: string, levels: Level[]): Deck {
  return { id, title, description, lang, levels, created: CREATED, updated: CREATED };
}

// ---------------------------------------------------------------- kana

/** A random generator seeded by a text (mulberry32), so that a new run makes the same decks. */
function seeded(text: string): () => number {
  let a = createHash("sha256").update(text).digest().readUInt32LE(0);
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function kanaDeck(script: Script): Deck {
  const levels = levelsOf(script).map((level): Level => {
    const words = level.kind === "words";
    return {
      id: level.id,
      title: level.title,
      choices: 4,
      review: level.review,
      cards: level.kana.map((k) => {
        // NOTE: A kana: one look-alike and one sound-alike of its own, the third wrong answer from the level.
        // A word: three readings which differ from it in one subtle spot.
        const wrong = words
          ? pickMisreadings(k.glyph, seeded(k.glyph))
          : [lookalikeReadings(k.glyph)[0], soundalikeReadings(k.reading)[0]].filter((w): w is string => w !== undefined);
        return card(level.id, k.glyph, k.reading, wrong);
      }),
    };
  });
  const name = script === "hiragana" ? "Hiragana" : "Katakana";
  return deck(
    script,
    `${name} ${script === "hiragana" ? "ひらがな" : "カタカナ"}`,
    `The ${script} of Japanese, row by row, then dakuten, the combinations, and whole words. The readings are in Hepburn (shi, chi, tsu, fu).`,
    "ja",
    levels,
  );
}

// ---------------------------------------------------------------- the times tables

function timesTables(): Deck {
  const product = (a: number, b: number) => a * b;
  const mistakes = (a: number, b: number): string[] => {
    const right = a * b;
    const candidates = [
      product(a, b + 1), product(a, b - 1), product(a + 1, b), product(a - 1, b), right + 10, right - 10, right + 2, right - 2,
      Number(String(right).split("").reverse().join("")),
    ];
    return [...new Set(candidates.filter((n) => n > 0 && n !== right))].slice(0, 5).map(String);
  };
  const table = (id: string, title: string, factors: number[], choices: 2 | 4 | 6, review = false, wrongCount = choices - 1): Level => ({
    id,
    title,
    choices,
    review,
    cards: factors.flatMap((a) =>
      [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map((b) => card(id, `${a} × ${b}`, String(a * b), mistakes(a, b).slice(0, Math.max(1, wrongCount)))),
    ),
  });
  return deck("times-tables", "Times tables", "The times tables from 2 to 10: two answers at first, then four, then six.", "", [
    table("times-2-10", "× 2 and × 10", [2, 10], 2),
    table("times-5", "× 5", [5], 2),
    table("times-3", "× 3", [3], 4),
    table("times-4", "× 4", [4], 4, true),
    table("times-6", "× 6", [6], 4, true),
    table("times-7", "× 7", [7], 6),
    table("times-8", "× 8", [8], 6, true),
    table("times-9", "× 9", [9], 6, true),
    table("times-all", "Title fight · All the tables", [2, 3, 4, 5, 6, 7, 8, 9], 6, false, 3),
  ]);
}

// ---------------------------------------------------------------- the capitals of Europe

/** Country, capital, and cities taken for the capital (the larger or better-known ones). */
const CAPITALS: [string, string, string[]][][] = [
  [
    ["Switzerland", "Bern", ["Zürich", "Geneva", "Basel"]],
    ["Germany", "Berlin", ["Munich", "Frankfurt", "Bonn"]],
    ["Austria", "Vienna", ["Salzburg", "Innsbruck"]],
    ["France", "Paris", ["Lyon", "Marseille"]],
    ["Italy", "Rome", ["Milan", "Venice"]],
    ["Spain", "Madrid", ["Barcelona", "Seville"]],
    ["Portugal", "Lisbon", ["Porto"]],
    ["United Kingdom", "London", ["Manchester", "Edinburgh"]],
    ["Ireland", "Dublin", ["Cork", "Belfast"]],
    ["Netherlands", "Amsterdam", ["Rotterdam", "The Hague"]],
    ["Belgium", "Brussels", ["Antwerp", "Bruges"]],
    ["Luxembourg", "Luxembourg", ["Esch-sur-Alzette"]],
  ],
  [
    ["Poland", "Warsaw", ["Kraków", "Gdańsk"]],
    ["Czechia", "Prague", ["Brno"]],
    ["Slovakia", "Bratislava", ["Košice"]],
    ["Hungary", "Budapest", ["Debrecen"]],
    ["Slovenia", "Ljubljana", ["Maribor"]],
    ["Croatia", "Zagreb", ["Split", "Dubrovnik"]],
    ["Serbia", "Belgrade", ["Novi Sad"]],
    ["Romania", "Bucharest", ["Cluj-Napoca"]],
    ["Bulgaria", "Sofia", ["Plovdiv", "Varna"]],
    ["Greece", "Athens", ["Thessaloniki"]],
    ["Bosnia and Herzegovina", "Sarajevo", ["Banja Luka", "Mostar"]],
    ["North Macedonia", "Skopje", ["Ohrid"]],
  ],
  [
    ["Sweden", "Stockholm", ["Gothenburg", "Malmö"]],
    ["Norway", "Oslo", ["Bergen"]],
    ["Denmark", "Copenhagen", ["Aarhus"]],
    ["Finland", "Helsinki", ["Tampere", "Turku"]],
    ["Iceland", "Reykjavík", ["Akureyri"]],
    ["Estonia", "Tallinn", ["Tartu"]],
    ["Latvia", "Riga", ["Daugavpils"]],
    ["Lithuania", "Vilnius", ["Kaunas"]],
    ["Ukraine", "Kyiv", ["Lviv", "Odesa"]],
    ["Moldova", "Chișinău", ["Tiraspol"]],
    ["Albania", "Tirana", ["Durrës"]],
    ["Malta", "Valletta", ["Mdina"]],
  ],
];

function capitals(): Deck {
  const titles = ["West", "Centre and south-east", "North and east"];
  const ids = ["capitals-west", "capitals-centre", "capitals-north"];
  const levels: Level[] = CAPITALS.map((countries, i) => ({
    id: ids[i],
    title: titles[i],
    choices: i === 0 ? 4 : 6,
    review: i > 0,
    cards: countries.map(([country, capital, wrong]) => card(ids[i], country, capital, wrong)),
  }));
  levels.push({
    id: "capitals-all",
    title: "Title fight · All of Europe",
    choices: 6,
    review: false,
    cards: CAPITALS.flat().map(([country, capital, wrong]) => card("capitals-all", country, capital, wrong)),
  });
  return deck("capitals-europe", "Capitals of Europe", "Which city is the capital? The big cities which are not are the traps.", "", levels);
}

// ---------------------------------------------------------------- the flags of the world (pictures in the cards)

// NOTE: The flags are drawn here, of their stripes, crosses, circles and
// triangles, as small SVG pictures inside the deck (data URLs, a few hundred
// bytes each): the deck needs no network and no artwork of others. Only flags
// without emblems; the colors and the proportions are close to the official
// ones, not exact.

interface Flag {
  country: string;
  w: number;
  h: number;
  /** The shapes, as SVG, in units of the flag (w × h). */
  shapes: string;
  /** Countries whose flags look alike (the wrong answers to show first). */
  alike: string[];
}

const WHITE = "#fff";
const HEIGHT = 160;

const rect = (x: number, y: number, w: number, h: number, fill: string) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}"/>`;
const circle = (cx: number, cy: number, r: number, fill: string) => `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${fill}"/>`;
const polygon = (points: [number, number][], fill: string) => `<polygon points="${points.map((p) => p.join(",")).join(" ")}" fill="${fill}"/>`;

/** Stripes across, top to bottom, of the given heights. */
function across(w: number, stripes: [string, number][]): string {
  let y = 0;
  return stripes
    .map(([color, height]) => {
      const r = rect(0, y, w, height, color);
      y += height;
      return r;
    })
    .join("");
}

/** Equal stripes down, left to right. */
const down = (w: number, h: number, colors: string[]) => colors.map((c, i) => rect((i * w) / colors.length, 0, w / colors.length, h, c)).join("");

/** A (Nordic) cross on a field, centered at (cu, cv), with an inner cross of another color, if any. */
function cross(w: number, h: number, field: string, color: string, cu: number, cv: number, width: number, inner?: [string, number]): string {
  const bars = (c: string, b: number) => rect(cu - b / 2, 0, b, h, c) + rect(0, cv - b / 2, w, b, c);
  return rect(0, 0, w, h, field) + bars(color, width) + (inner === undefined ? "" : bars(inner[0], inner[1]));
}

function svg(flag: Flag): string {
  const width = Math.round((HEIGHT * flag.w) / flag.h);
  const text = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${flag.w} ${flag.h}" width="${width}" height="${HEIGHT}" shape-rendering="geometricPrecision">${flag.shapes}</svg>`;
  return `data:image/svg+xml;base64,${Buffer.from(text).toString("base64")}`;
}

function flagsOf(): Record<string, Flag> {
  const f = (country: string, w: number, h: number, shapes: string, alike: string[] = []): Flag => ({ country, w, h, shapes, alike });
  const tri = (w: number, h: number, a: string, b: string, c: string) => across(w, [[a, h / 3], [b, h / 3], [c, h / 3]]);
  const vtri = (w: number, h: number, a: string, b: string, c: string) => down(w, h, [a, b, c]);
  const hoist = (tip: number, h: number, color: string) => polygon([[0, 0], [tip, h / 2], [0, h]], color);
  const plus = (cu: number, cv: number, long: number, thick: number, color: string) =>
    rect(cu - thick / 2, cv - long / 2, thick, long, color) + rect(cu - long / 2, cv - thick / 2, long, thick, color);
  const flags: Flag[] = [
    // Stripes across.
    f("Germany", 5, 3, tri(5, 3, "#000", "#d00", "#ffce00"), ["Belgium"]),
    f("Netherlands", 3, 2, tri(3, 2, "#ae1c28", WHITE, "#21468b"), ["Luxembourg", "Paraguay"]),
    f("Luxembourg", 5, 3, tri(5, 3, "#ea141d", WHITE, "#51adda"), ["Netherlands"]),
    f("Russia", 3, 2, tri(3, 2, WHITE, "#0039a6", "#d52b1e"), ["Slovenia", "Slovakia", "Serbia"]),
    f("Austria", 3, 2, tri(3, 2, "#ed2939", WHITE, "#ed2939"), ["Latvia", "Peru"]),
    f("Latvia", 2, 1, across(2, [["#9e3039", 0.4], [WHITE, 0.2], ["#9e3039", 0.4]]), ["Austria"]),
    f("Hungary", 2, 1, tri(2, 1, "#cd2a3e", WHITE, "#436f4d"), ["Italy", "Bulgaria", "Iran"]),
    f("Bulgaria", 5, 3, tri(5, 3, WHITE, "#00966e", "#d62612"), ["Hungary"]),
    f("Estonia", 11, 7, tri(11, 7, "#0072ce", "#000", WHITE)),
    f("Lithuania", 5, 3, tri(5, 3, "#fdb913", "#006a44", "#c1272d"), ["Bolivia", "Ghana"]),
    f("Yemen", 3, 2, tri(3, 2, "#ce1126", WHITE, "#000"), ["Egypt", "Syria", "Iraq"]),
    f("Sierra Leone", 3, 2, tri(3, 2, "#1eb53a", WHITE, "#0072c6")),
    f("Gabon", 4, 3, tri(4, 3, "#009e60", "#fcd116", "#3a75c4"), ["Rwanda"]),
    f("Armenia", 2, 1, tri(2, 1, "#d90012", "#0033a0", "#f2a800")),
    f("Thailand", 3, 2, across(3, [["#a51931", 1 / 3], ["#f4f5f8", 1 / 3], ["#2d2a4a", 2 / 3], ["#f4f5f8", 1 / 3], ["#a51931", 1 / 3]]), ["Costa Rica"]),
    f("Mauritius", 3, 2, across(3, [["#ea2839", 0.5], ["#1a206d", 0.5], ["#ffd500", 0.5], ["#00a551", 0.5]])),
    // Stripes down.
    f("France", 3, 2, vtri(3, 2, "#0055a4", WHITE, "#ef4135"), ["Netherlands"]),
    f("Italy", 3, 2, vtri(3, 2, "#009246", WHITE, "#ce2b37"), ["Ireland", "Mexico", "Hungary"]),
    f("Ireland", 2, 1, vtri(2, 1, "#169b62", WHITE, "#ff883e"), ["Côte d'Ivoire", "Italy"]),
    f("Belgium", 15, 13, vtri(15, 13, "#000", "#fdda24", "#ef3340"), ["Germany"]),
    f("Romania", 3, 2, vtri(3, 2, "#002b7f", "#fcd116", "#ce1126"), ["Chad", "Andorra", "Moldova"]),
    f("Chad", 3, 2, vtri(3, 2, "#002664", "#fecb00", "#c60c30"), ["Romania", "Andorra"]),
    f("Mali", 3, 2, vtri(3, 2, "#14b53a", "#fcd116", "#ce1126"), ["Guinea", "Senegal"]),
    f("Guinea", 3, 2, vtri(3, 2, "#ce1126", "#fcd116", "#009460"), ["Mali"]),
    f("Nigeria", 2, 1, vtri(2, 1, "#008751", WHITE, "#008751")),
    f("Peru", 3, 2, vtri(3, 2, "#d91023", WHITE, "#d91023"), ["Canada", "Austria"]),
    f("Côte d'Ivoire", 3, 2, vtri(3, 2, "#f77f00", WHITE, "#009e60"), ["Ireland"]),
    // Crosses.
    f("Switzerland", 32, 32, rect(0, 0, 32, 32, "#da291c") + plus(16, 16, 20, 6, WHITE), ["Denmark"]),
    f("Denmark", 37, 28, cross(37, 28, "#c8102e", WHITE, 14, 14, 4), ["Switzerland", "Norway"]),
    f("Sweden", 16, 10, cross(16, 10, "#006aa7", "#fecc02", 6, 5, 2), ["Finland"]),
    f("Finland", 18, 11, cross(18, 11, WHITE, "#002f6c", 6.5, 5.5, 3), ["Sweden", "Iceland"]),
    f("Norway", 22, 16, cross(22, 16, "#ba0c2f", WHITE, 8, 8, 4, ["#00205b", 2]), ["Iceland", "Denmark"]),
    f("Iceland", 25, 18, cross(25, 18, "#02529c", WHITE, 9, 9, 4, ["#dc1e35", 2]), ["Norway"]),
    f(
      "Greece",
      27,
      18,
      across(27, Array.from({ length: 9 }, (_, i): [string, number] => [i % 2 === 0 ? "#0d5eaf" : WHITE, 2])) + rect(0, 0, 10, 10, "#0d5eaf") + plus(5, 5, 10, 2, WHITE),
      ["Uruguay"],
    ),
    f(
      "Georgia",
      3,
      2,
      rect(0, 0, 3, 2, WHITE) + rect(1.35, 0, 0.3, 2, "#f00") + rect(0, 0.85, 3, 0.3, "#f00") +
        [[0.67, 0.45], [2.33, 0.45], [0.67, 1.55], [2.33, 1.55]].map(([u, v]) => plus(u, v, 0.44, 0.12, "#f00")).join(""),
      ["England"],
    ),
    // Circles, halves and triangles.
    f("Japan", 3, 2, rect(0, 0, 3, 2, WHITE) + circle(1.5, 1, 0.6, "#bc002d"), ["Bangladesh", "Palau"]),
    f("Bangladesh", 5, 3, rect(0, 0, 5, 3, "#006a4e") + circle(2.25, 1.5, 1, "#f42a41"), ["Japan"]),
    f("Palau", 8, 5, rect(0, 0, 8, 5, "#4aadd6") + circle(3.6, 2.5, 1.5, "#ffde00"), ["Bangladesh"]),
    f("Laos", 3, 2, across(3, [["#ce1126", 0.5], ["#002868", 1], ["#ce1126", 0.5]]) + circle(1.5, 1, 0.4, WHITE)),
    f("Niger", 7, 6, tri(7, 6, "#e05206", WHITE, "#0db02b") + circle(3.5, 3, 0.85, "#e05206"), ["India"]),
    f("Poland", 8, 5, across(8, [[WHITE, 2.5], ["#dc143c", 2.5]]), ["Indonesia", "Monaco"]),
    f("Indonesia", 3, 2, across(3, [["#f00", 1], [WHITE, 1]]), ["Monaco", "Poland"]),
    f("Monaco", 5, 4, across(5, [["#ce1126", 2], [WHITE, 2]]), ["Indonesia", "Poland"]),
    f("Ukraine", 3, 2, across(3, [["#0057b7", 1], ["#ffd700", 1]])),
    f("Czechia", 3, 2, across(3, [[WHITE, 1], ["#d7141a", 1]]) + hoist(1.5, 2, "#11457e"), ["Philippines"]),
    f("Benin", 3, 2, rect(0, 0, 3, 1, "#fcd116") + rect(0, 1, 3, 1, "#e8112d") + rect(0, 0, 1.2, 2, "#008751")),
    f("Colombia", 3, 2, across(3, [["#fcd116", 1], ["#003893", 0.5], ["#ce1126", 0.5]]), ["Ecuador", "Venezuela"]),
    f("Bahamas", 2, 1, across(2, [["#00778b", 1 / 3], ["#ffc72c", 1 / 3], ["#00778b", 1 / 3]]) + hoist(0.85, 1, "#000")),
  ];
  return Object.fromEntries(flags.map((flag) => [flag.country, flag]));
}

function flagsDeck(): Deck {
  const flags = flagsOf();
  const pictures = new Map(Object.values(flags).map((flag) => [flag.country, svg(flag)]));
  // NOTE: The alt text must not give the country away; the frame shows the white of a flag on the white card.
  const prompt = (country: string) => `<img src="${pictures.get(country)}" alt="A flag" style="border: 1px solid #888888">`;
  const level = (id: string, title: string, choices: 2 | 4 | 6, countries: string[], review = false): Level => ({
    id,
    title,
    choices,
    review,
    cards: countries.map((c) => card(id, c, c, flags[c].alike)).map((c) => ({ ...c, prompt: prompt(c.answer) })),
  });
  const groups = {
    across: ["Germany", "Netherlands", "Luxembourg", "Russia", "Austria", "Latvia", "Hungary", "Bulgaria", "Estonia", "Lithuania", "Yemen", "Sierra Leone", "Gabon", "Armenia", "Thailand", "Mauritius"],
    down: ["France", "Italy", "Ireland", "Belgium", "Romania", "Chad", "Mali", "Guinea", "Nigeria", "Peru", "Côte d'Ivoire"],
    crosses: ["Switzerland", "Denmark", "Sweden", "Norway", "Finland", "Iceland", "Greece", "Georgia"],
    shapes: ["Japan", "Bangladesh", "Palau", "Laos", "Niger", "Poland", "Indonesia", "Monaco", "Ukraine", "Czechia", "Benin", "Colombia", "Bahamas"],
  };
  return deck("flags", "Flags of the world", "Which country's flag is it? The flags which look alike are the traps (Romania and Chad, Indonesia and Monaco).", "", [
    level("flags-across", "Stripes across", 4, groups.across),
    level("flags-down", "Stripes down", 4, groups.down, true),
    level("flags-crosses", "Crosses", 4, groups.crosses, true),
    level("flags-shapes", "Circles, halves and triangles", 4, groups.shapes, true),
    level("flags-all", "Title fight · All the flags", 6, Object.values(groups).flat()),
  ]);
}

// ---------------------------------------------------------------- Mensch und Umwelt (NMG), grades 1 to 6 in Zurich

const escapeHtml = (text: string) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

/** The title and the description of a quiz, and the title of its level, in each of its languages. */
function muTexts(grade: number, index: number): Record<Language, { title: string; description: string; level: string }> {
  const french = grade === 1 ? "1re classe" : `${grade}e classe`;
  const albanian = `${grade}-${({ 1: "rë", 4: "t" } as Record<number, string>)[grade] ?? "të"}`;
  return {
    en: {
      title: `People and the environment · Grade ${grade} · Quiz ${index}`,
      description: `60 questions for grade ${grade} in the canton of Zurich (Lehrplan 21, NMG): one level, open from the start, made for sparring.`,
      level: `Quiz ${index}`,
    },
    de: {
      title: `Mensch und Umwelt · ${grade}. Klasse · Quiz ${index}`,
      description: `60 Fragen für die ${grade}. Klasse im Kanton Zürich (Lehrplan 21, NMG): eine Stufe, von Anfang an offen, gemacht fürs Sparring.`,
      level: `Quiz ${index}`,
    },
    fr: {
      title: `L'homme et l'environnement · ${french} (${grade + 2}H) · Quiz ${index}`,
      description: `60 questions pour la ${french} (${grade + 2}H) du canton de Zurich (Lehrplan 21, NMG)\u00a0: un seul niveau, ouvert dès le début, fait pour le sparring.`,
      level: `Quiz ${index}`,
    },
    hbs: {
      title: `Čovjek i okolina · ${grade}. razred · Kviz ${index}`,
      description: `60 pitanja za ${grade}. razred u kantonu Zürich (Lehrplan 21, NMG): jedan nivo, otvoren od početka, napravljen za sparing.`,
      level: `Kviz ${index}`,
    },
    sq: {
      title: `Njeriu dhe mjedisi · Klasa e ${albanian} · Kuiz ${index}`,
      description: `60 pyetje për klasën e ${albanian} në kantonin e Cyrihut (Lehrplan 21, NMG): një nivel, i hapur që në fillim, për ndeshje miqësore.`,
      level: `Kuiz ${index}`,
    },
    tr: {
      title: `İnsan ve çevre · ${grade}. sınıf · Test ${index}`,
      description: `Zürih kantonunda ${grade}. sınıf için 60 soru (Lehrplan 21, NMG): baştan açık tek seviye, dostluk maçı için.`,
      level: `Test ${index}`,
    },
    it: {
      title: `L'uomo e l'ambiente · ${grade}ª classe · Quiz ${index}`,
      description: `60 domande per la ${grade}ª classe nel Cantone di Zurigo (Lehrplan 21, NMG): un solo livello, aperto fin dall'inizio, fatto per lo sparring.`,
      level: `Quiz ${index}`,
    },
    es: {
      title: `Las personas y el entorno · ${grade}.º curso · Quiz ${index}`,
      description: `60 preguntas para el ${grade}.º curso en el cantón de Zúrich (Lehrplan 21, NMG): un solo nivel, abierto desde el principio, hecho para el sparring.`,
      level: `Quiz ${index}`,
    },
    ru: {
      title: `Человек и окружающая среда · ${grade} класс · Викторина ${index}`,
      description: `60 вопросов для ${grade} класса в кантоне Цюрих (Lehrplan 21, NMG): один уровень, открыт с самого начала, для спарринга.`,
      level: `Викторина ${index}`,
    },
  };
}

function muDeck(source: MuDeck): Deck {
  const id = `mu-grade-${source.grade}-${source.index}`;
  const levelId = `${id}-quiz`;
  const texts = muTexts(source.grade, source.index);
  const ids = source.questions.map((q) => hash(`${id}/${q.number}`));
  const cardTexts = (language: Language, q: MuDeck["questions"][number]) => {
    const t = q.texts[language];
    return { prompt: escapeHtml(t.prompt), answer: escapeHtml(t.answer), wrong: t.wrong.map(escapeHtml) };
  };
  const translation = (language: Language) => ({
    title: texts[language].title,
    description: texts[language].description,
    levels: { [levelId]: texts[language].level },
    cards: Object.fromEntries(source.questions.map((q, i) => [ids[i], cardTexts(language, q)])),
  });
  const level: Level = {
    id: levelId,
    title: texts.en.level,
    choices: 4,
    review: false,
    cards: source.questions.map((q, i) => ({ id: ids[i], ...cardTexts("en", q) })),
  };
  const translations = Object.fromEntries(LANGUAGES.filter((language) => language !== "en").map((language) => [language, translation(language)]));
  return { ...deck(id, texts.en.title, texts.en.description, "en", [level]), extraSeconds: QUIZ_EXTRA_SECONDS, translations };
}

// ---------------------------------------------------------------- writing

mkdirSync(target, { recursive: true });
const decks: [string, Deck][] = [
  ["hiragana.json", kanaDeck("hiragana")],
  ["katakana.json", kanaDeck("katakana")],
  ["times-tables.json", timesTables()],
  ["capitals-europe.json", capitals()],
  ["flags.json", flagsDeck()],
  ...readMuDecks().map((source): [string, Deck] => [`mu-grade-${source.grade}-${source.index}.json`, muDeck(source)]),
];
for (const [file, d] of decks) {
  writeFileSync(join(target, file), JSON.stringify({ app: "learn-by-boxing", kind: "deck", version: 1, deck: d }, null, 1) + "\n");
}
writeFileSync(
  join(target, "index.json"),
  JSON.stringify(
    decks.map(([file, d]) => ({
      file,
      id: d.id,
      title: d.title,
      description: d.description,
      ...(d.translations === undefined
        ? {}
        : {
            lang: d.lang,
            translations: Object.fromEntries(Object.entries(d.translations).map(([code, t]) => [code, { title: t.title, description: t.description }])),
          }),
    })),
    null,
    2,
  ) + "\n",
);
console.log(`Wrote ${decks.length} decks to ${target}`);
