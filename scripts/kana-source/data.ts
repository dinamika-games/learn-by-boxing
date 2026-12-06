// The kana, their readings (Hepburn), the levels, and which kana look alike.
// The katakana are the hiragana shifted by 0x60 in Unicode.

import { WORDS, wordsAsKana } from "./words.ts";

export type Script = "hiragana" | "katakana";

export interface Kana {
  /** The letter(s), e.g., "か" or "きゃ". */
  readonly glyph: string;
  /** The reading in Hepburn romaji, e.g., "ka", "shi", "kya". */
  readonly reading: string;
}

export interface Level {
  readonly id: string;
  readonly title: string;
  /** "kana": one kana at a time; "words": whole words. */
  readonly kind: "kana" | "words";
  /** The new kana of the level. */
  readonly kana: readonly Kana[];
  /** Whether the level mixes in the kana of all the levels before it. */
  readonly review: boolean;
}

const ROWS: [string, string][][] = [
  [["あ", "a"], ["い", "i"], ["う", "u"], ["え", "e"], ["お", "o"]],
  [["か", "ka"], ["き", "ki"], ["く", "ku"], ["け", "ke"], ["こ", "ko"]],
  [["さ", "sa"], ["し", "shi"], ["す", "su"], ["せ", "se"], ["そ", "so"]],
  [["た", "ta"], ["ち", "chi"], ["つ", "tsu"], ["て", "te"], ["と", "to"]],
  [["な", "na"], ["に", "ni"], ["ぬ", "nu"], ["ね", "ne"], ["の", "no"]],
  [["は", "ha"], ["ひ", "hi"], ["ふ", "fu"], ["へ", "he"], ["ほ", "ho"]],
  [["ま", "ma"], ["み", "mi"], ["む", "mu"], ["め", "me"], ["も", "mo"]],
  [["や", "ya"], ["ゆ", "yu"], ["よ", "yo"]],
  [["ら", "ra"], ["り", "ri"], ["る", "ru"], ["れ", "re"], ["ろ", "ro"]],
  [["わ", "wa"], ["を", "wo"], ["ん", "n"]],
];

const DAKUTEN_1: [string, string][] = [
  ["が", "ga"], ["ぎ", "gi"], ["ぐ", "gu"], ["げ", "ge"], ["ご", "go"],
  ["ざ", "za"], ["じ", "ji"], ["ず", "zu"], ["ぜ", "ze"], ["ぞ", "zo"],
  ["だ", "da"], ["ぢ", "ji"], ["づ", "zu"], ["で", "de"], ["ど", "do"],
];

const DAKUTEN_2: [string, string][] = [
  ["ば", "ba"], ["び", "bi"], ["ぶ", "bu"], ["べ", "be"], ["ぼ", "bo"],
  ["ぱ", "pa"], ["ぴ", "pi"], ["ぷ", "pu"], ["ぺ", "pe"], ["ぽ", "po"],
];

const YOON_1: [string, string][] = [
  ["きゃ", "kya"], ["きゅ", "kyu"], ["きょ", "kyo"],
  ["しゃ", "sha"], ["しゅ", "shu"], ["しょ", "sho"],
  ["ちゃ", "cha"], ["ちゅ", "chu"], ["ちょ", "cho"],
  ["にゃ", "nya"], ["にゅ", "nyu"], ["にょ", "nyo"],
  ["ひゃ", "hya"], ["ひゅ", "hyu"], ["ひょ", "hyo"],
  ["みゃ", "mya"], ["みゅ", "myu"], ["みょ", "myo"],
  ["りゃ", "rya"], ["りゅ", "ryu"], ["りょ", "ryo"],
];

const YOON_2: [string, string][] = [
  ["ぎゃ", "gya"], ["ぎゅ", "gyu"], ["ぎょ", "gyo"],
  ["じゃ", "ja"], ["じゅ", "ju"], ["じょ", "jo"],
  ["びゃ", "bya"], ["びゅ", "byu"], ["びょ", "byo"],
  ["ぴゃ", "pya"], ["ぴゅ", "pyu"], ["ぴょ", "pyo"],
];

/** Shift the hiragana to the katakana. */
export function toKatakana(text: string): string {
  return [...text]
    .map((ch) => {
      const code = ch.codePointAt(0)!;
      return code >= 0x3041 && code <= 0x3096 ? String.fromCodePoint(code + 0x60) : ch;
    })
    .join("");
}

function kanaOf(script: Script, pairs: [string, string][]): Kana[] {
  return pairs.map(([glyph, reading]) => ({ glyph: script === "katakana" ? toKatakana(glyph) : glyph, reading }));
}

const ROW_NAMES = ["a", "ka", "sa", "ta", "na", "ha", "ma", "ya", "ra", "wa"];

/** The levels of a script, in the order in which they open. */
export function levelsOf(script: Script): Level[] {
  const levels: Level[] = [];
  const s = (glyph: string) => (script === "katakana" ? toKatakana(glyph) : glyph);
  ROWS.forEach((row, i) => {
    const first = s(row[0][0]);
    levels.push({ id: `${script}-${ROW_NAMES[i]}`, title: `${first} row · ${ROW_NAMES[i].toUpperCase()}`, kana: kanaOf(script, row), review: i > 0, kind: "kana" });
  });
  levels.push({ id: `${script}-basic`, title: "All the basic kana", kana: kanaOf(script, ROWS.flat()), review: false, kind: "kana" });
  levels.push({ id: `${script}-dakuten-1`, title: `${s("が")} ${s("ざ")} ${s("だ")} · Dakuten`, kana: kanaOf(script, DAKUTEN_1), review: true, kind: "kana" });
  levels.push({ id: `${script}-dakuten-2`, title: `${s("ば")} ${s("ぱ")} · Dakuten & handakuten`, kana: kanaOf(script, DAKUTEN_2), review: true, kind: "kana" });
  levels.push({ id: `${script}-yoon-1`, title: `${s("きゃ")} ${s("しゅ")} · Yōon`, kana: kanaOf(script, YOON_1), review: true, kind: "kana" });
  levels.push({ id: `${script}-yoon-2`, title: `${s("じゃ")} ${s("ぴょ")} · Yōon with dakuten`, kana: kanaOf(script, YOON_2), review: true, kind: "kana" });
  levels.push({
    id: `${script}-champion`,
    title: "Title fight · Everything",
    kana: kanaOf(script, [...ROWS.flat(), ...DAKUTEN_1, ...DAKUTEN_2, ...YOON_1, ...YOON_2]),
    review: false,
    kind: "kana",
  });
  const wordTitles = ["Words · Simple", "Words · Dakuten & ん", "Words · Combinations, っ & long vowels"];
  WORDS[script].forEach((words, i) => {
    levels.push({ id: `${script}-words-${i + 1}`, title: wordTitles[i], kana: wordsAsKana(words), review: false, kind: "words" });
  });
  return levels;
}

/** Hiragana which look alike (the katakana are listed separately, since they look alike differently). */
const LOOKALIKE_HIRAGANA: string[][] = [
  ["あ", "お", "め", "ぬ"], ["い", "り", "こ"], ["う", "つ", "ら", "ろ"], ["え", "ん", "そ"],
  ["き", "さ", "ち", "ら"], ["す", "む", "お"], ["せ", "や", "と"], ["た", "な", "に"],
  ["ね", "れ", "わ"], ["は", "ほ", "け", "ま"], ["ひ", "く", "へ"], ["ま", "も", "よ", "ほ"],
  ["み", "よ"], ["る", "ろ", "の"], ["し", "も", "つ"], ["て", "そ", "ち"], ["ふ", "ら"],
  ["を", "ち", "と"], ["ゆ", "め", "わ"], ["の", "め", "ぬ"],
];

const LOOKALIKE_KATAKANA: string[][] = [
  ["シ", "ツ", "ン", "ソ", "ミ"], ["ク", "ケ", "タ", "ワ", "ウ", "フ"], ["ス", "ヌ", "ヲ", "フ", "ラ"],
  ["コ", "ユ", "ロ", "エ", "ヨ"], ["ア", "マ", "ム", "ヤ"], ["チ", "テ", "ナ", "モ", "キ"], ["サ", "セ", "ヤ"],
  ["ノ", "メ", "ソ", "リ", "ル", "レ"], ["ネ", "ホ", "オ", "ホ"], ["ハ", "ヘ", "ソ"], ["ヒ", "ヒ", "セ"],
  ["イ", "ト", "ヤ"], ["カ", "ヤ", "力"], ["ヌ", "メ", "ナ"], ["ニ", "コ", "ユ"],
];

/** The readings of all the kana, by glyph. */
export const READINGS = new Map<string, string>();
for (const script of ["hiragana", "katakana"] as Script[]) {
  for (const k of kanaOf(script, [...ROWS.flat(), ...DAKUTEN_1, ...DAKUTEN_2, ...YOON_1, ...YOON_2])) {
    READINGS.set(k.glyph, k.reading);
  }
}

/** The kana (or combinations) which look like the glyph, as known kana; for きょ, e.g., さょ is no kana, but ちょ is. */
export function lookalikeGlyphs(glyph: string): string[] {
  const first = [...glyph][0];
  const rest = [...glyph].slice(1).join("");
  const own = READINGS.get(glyph);
  const out = new Set<string>();
  for (const group of [...LOOKALIKE_HIRAGANA, ...LOOKALIKE_KATAKANA].filter((g) => g.includes(first))) {
    for (const other of group) {
      const candidate = other + rest;
      const reading = READINGS.get(candidate);
      if (candidate !== glyph && reading !== undefined && reading !== own) {
        out.add(candidate);
      }
    }
  }
  return [...out];
}

/** The readings of the kana which look like the glyph (of its first letter), without its own reading. */
export function lookalikeReadings(glyph: string): string[] {
  const own = READINGS.get(glyph);
  const first = [...glyph][0];
  const rest = [...glyph].slice(1).join("");
  const groups = [...LOOKALIKE_HIRAGANA, ...LOOKALIKE_KATAKANA].filter((g) => g.includes(first));
  const readings = new Set<string>();
  for (const group of groups) {
    for (const other of group) {
      const reading = READINGS.get(other + rest) ?? (rest === "" ? READINGS.get(other) : undefined);
      if (reading !== undefined && reading !== own) {
        readings.add(reading);
      }
    }
  }
  return [...readings];
}

/** All the readings of the kana (Hepburn): every option of a question is one of them. */
export const ALL_READINGS: ReadonlySet<string> = new Set(READINGS.values());

/**
 * Readings of other kana which sound like the reading: another vowel, the
 * voiced or unvoiced consonant, or a classic mix-up (shi and chi, tsu and su).
 * Only real Hepburn readings, never "si" or "tu".
 */
export function soundalikeReadings(reading: string): string[] {
  const out = new Set<string>();
  const classic: Record<string, string[]> = {
    shi: ["chi", "ji", "su"], chi: ["shi", "tsu", "ji"], tsu: ["su", "chi", "zu"], fu: ["hu", "ho", "bu"],
    ji: ["shi", "chi", "gi"], zu: ["su", "tsu", "ju"], n: ["nu", "no", "mu"], wo: ["o", "wa", "yo"],
    ha: ["wa", "ba", "ho"], he: ["e", "be", "hi"], o: ["wo", "u", "a"], e: ["he", "i", "re"],
    ra: ["da", "na", "ro"], ri: ["ni", "i", "ji"], ru: ["nu", "ro", "tsu"], re: ["ne", "ri", "e"], ro: ["ru", "no", "yo"],
    sha: ["cha", "sa", "ja"], shu: ["chu", "su", "ju"], sho: ["cho", "so", "jo"],
    cha: ["sha", "ja", "chi"], chu: ["shu", "ju", "tsu"], cho: ["sho", "jo", "chi"],
    ja: ["cha", "sha", "jo"], ju: ["chu", "shu", "jo"], jo: ["cho", "sho", "ju"],
  };
  for (const r of classic[reading] ?? []) {
    out.add(r);
  }
  const vowels = ["a", "i", "u", "e", "o"];
  const last = reading[reading.length - 1];
  if (vowels.includes(last)) {
    const stem = reading.slice(0, -1);
    for (const v of vowels) {
      out.add(stem + v);
    }
  }
  const voiced: Record<string, string> = { k: "g", g: "k", s: "z", z: "s", t: "d", d: "t", h: "b", b: "p", p: "b" };
  if (voiced[reading[0]] !== undefined) {
    out.add(voiced[reading[0]] + reading.slice(1));
  }
  out.delete(reading);
  return [...out].filter((r) => ALL_READINGS.has(r));
}
