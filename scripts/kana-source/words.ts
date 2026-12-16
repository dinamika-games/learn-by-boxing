// Whole words: their reading in Hepburn, spelled as the kana are written
// (がっこう "gakkou", コーヒー "koohii", きって "kitte", まっちゃ "matcha"),
// and wrong readings which differ from the right one in one subtle spot: a
// kana which looks alike, another vowel or voicing, a missing small っ, a
// missing long vowel, or a combination read as two kana (きょ "kyo" as "kiyo").

import { READINGS, lookalikeGlyphs, soundalikeReadings, type Kana, type Script } from "./data.ts";

/** One sound of a word: a kana (or a combination like きょ), the small っ, or the long-vowel mark ー. */
export interface Unit {
  glyph: string;
  kind: "mora" | "sokuon" | "long";
  /** The reading of a mora; empty for っ and ー. */
  reading: string;
}

const SMALL_Y = new Set(["ゃ", "ゅ", "ょ", "ャ", "ュ", "ョ"]);
const SOKUON = new Set(["っ", "ッ"]);
const VOWELS = new Set(["a", "i", "u", "e", "o"]);

/** Split a word into its sounds; throws on a kana we do not know. */
export function tokenize(word: string): Unit[] {
  const chars = [...word];
  const units: Unit[] = [];
  for (let i = 0; i < chars.length; i++) {
    const ch = chars[i];
    if (SOKUON.has(ch)) {
      units.push({ glyph: ch, kind: "sokuon", reading: "" });
      continue;
    }
    if (ch === "ー") {
      units.push({ glyph: ch, kind: "long", reading: "" });
      continue;
    }
    if (i + 1 < chars.length && SMALL_Y.has(chars[i + 1])) {
      const glyph = ch + chars[i + 1];
      const reading = READINGS.get(glyph);
      if (reading === undefined) {
        throw new Error(`Unknown combination ${glyph} in ${word}.`);
      }
      units.push({ glyph, kind: "mora", reading });
      i++;
      continue;
    }
    const reading = READINGS.get(ch);
    if (reading === undefined) {
      throw new Error(`Unknown kana ${ch} in ${word}.`);
    }
    units.push({ glyph: ch, kind: "mora", reading });
  }
  return units;
}

/** Spell the sounds in Hepburn: っ doubles the next consonant (っち "tchi"), ー repeats the vowel, ん before a vowel "n'". */
export function romanize(units: readonly Unit[]): string {
  let out = "";
  for (let i = 0; i < units.length; i++) {
    const unit = units[i];
    const next = units[i + 1];
    if (unit.kind === "sokuon") {
      if (next?.kind === "mora" && !VOWELS.has(next.reading[0]) && next.reading !== "n") {
        out += next.reading.startsWith("ch") ? "t" : next.reading[0];
      }
      continue;
    }
    if (unit.kind === "long") {
      const last = out[out.length - 1];
      if (last !== undefined && VOWELS.has(last)) {
        out += last;
      }
      continue;
    }
    out += unit.reading;
    if (unit.reading === "n" && next?.kind === "mora" && (VOWELS.has(next.reading[0]) || next.reading[0] === "y")) {
      out += "'";
    }
  }
  return out;
}

export function wordReading(word: string): string {
  return romanize(tokenize(word));
}

type Random = () => number;

/** All the readings which differ from the word in one subtle spot (none of them right). */
export function subtleMisreadings(word: string): { reading: string; how: string }[] {
  const units = tokenize(word);
  const right = romanize(units);
  const katakana = /[\u30a1-\u30ff]/.test(word);
  const found = new Map<string, string>();
  const add = (changed: Unit[], how: string) => {
    const reading = romanize(changed);
    if (reading !== right && reading.length > 0 && !found.has(reading)) {
      found.set(reading, how);
    }
  };
  units.forEach((unit, i) => {
    const replace = (u: Unit[]) => [...units.slice(0, i), ...u, ...units.slice(i + 1)];
    if (unit.kind === "mora") {
      // A kana which looks alike.
      for (const glyph of lookalikeGlyphs(unit.glyph)) {
        add(replace([{ glyph, kind: "mora", reading: READINGS.get(glyph)! }]), "lookalike");
      }
      // Another vowel, the voicing, shi/chi, tsu/su.
      for (const reading of soundalikeReadings(unit.reading)) {
        add(replace([{ glyph: "?", kind: "mora", reading }]), "soundalike");
      }
      // A combination read as two kana: きょ "kiyo".
      const chars = [...unit.glyph];
      if (chars.length === 2) {
        const big = String.fromCodePoint(chars[1].codePointAt(0)! + 1);
        const first = READINGS.get(chars[0]);
        const second = READINGS.get(big);
        if (first !== undefined && second !== undefined) {
          add(replace([{ glyph: chars[0], kind: "mora", reading: first }, { glyph: big, kind: "mora", reading: second }]), "combination");
        }
      }
      // A doubled consonant which is not there.
      // NOTE: Only where Japanese has it: before k, s, t, p (and, in loanwords, the voiced ones and f).
      const doubles = katakana ? "kstpcgdbzhf" : "kstpc";
      if (i > 0 && units[i - 1].kind === "mora" && units[i - 1].reading !== "n" && doubles.includes(unit.reading[0])) {
        add([...units.slice(0, i), { glyph: "っ", kind: "sokuon", reading: "" }, ...units.slice(i)], "sokuon");
      }
      // A long vowel missed (こう → こ) in the kana spelling.
      if ((unit.reading === "u" || unit.reading === "i") && i > 0 && units[i - 1].kind === "mora") {
        const before = units[i - 1].reading;
        const vowel = before[before.length - 1];
        if ((unit.reading === "u" && (vowel === "o" || vowel === "u")) || (unit.reading === "i" && (vowel === "e" || vowel === "i"))) {
          add(replace([]), "long");
        }
      }
    } else {
      // The small っ or the ー missed.
      add(replace([]), unit.kind === "sokuon" ? "sokuon" : "long");
    }
  });
  return [...found.entries()].map(([reading, how]) => ({ reading, how }));
}

/**
 * Three wrong readings of the word, each subtle: a structural slip (っ, the
 * long vowel, a combination) if the word has one, then look-alike kana and
 * sound-alikes, taking turns.
 */
export function pickMisreadings(word: string, random: Random = Math.random): string[] {
  const shuffle = (items: string[]) => {
    const a = [...items];
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  };
  const all = subtleMisreadings(word);
  const of = (...kinds: string[]) => shuffle(all.filter((m) => kinds.includes(m.how)).map((m) => m.reading));
  const queues = [of("sokuon", "long", "combination"), of("lookalike"), of("soundalike")];
  const picked: string[] = [];
  while (picked.length < 3 && queues.some((q) => q.length > 0)) {
    for (const queue of queues) {
      const next = queue.shift();
      if (next !== undefined && !picked.includes(next) && picked.length < 3) {
        picked.push(next);
      }
    }
  }
  return picked;
}

/** The words of the word levels, by script and level. */
export const WORDS: Record<Script, string[][]> = {
  hiragana: [
    // Simple words of the basic kana.
    ["ねこ", "いぬ", "さかな", "くも", "そら", "うみ", "やま", "はな", "ゆき", "ほし", "つき", "もり", "かさ", "あさ", "よる", "ひと", "なつ", "ふゆ", "はる", "くち", "あたま", "みせ", "きもの", "すし"],
    // Longer words, with dakuten, handakuten and ん.
    ["たまご", "かぜ", "みず", "ごはん", "でんわ", "ともだち", "ひらがな", "からだ", "かばん", "えんぴつ", "さんぽ", "てんぷら", "まど", "ぶた", "にほんご", "やさい", "さくら", "どようび", "げんき", "おにぎり"],
    // Combinations, the small っ and the long vowels.
    ["きって", "がっこう", "しゃしん", "きょう", "でんしゃ", "おちゃ", "りょこう", "びょういん", "ちょっと", "しゅくだい", "いっしょ", "まっすぐ", "ぎゅうにゅう", "きゅうり", "とうきょう", "ひゃく", "おもちゃ", "ざっし", "まっちゃ", "せんせい", "じゅぎょう", "ちゅうごく"],
  ],
  katakana: [
    // Loanwords of the basic katakana.
    ["カメラ", "ホテル", "トマト", "メロン", "テニス", "アニメ", "ネクタイ", "ミルク", "レモン", "ナイフ", "ハム", "クラス", "アイス", "ソフト", "マスク", "テスト", "ココア", "スマホ", "キウイ", "オムレツ"],
    // With dakuten, handakuten and ン.
    ["ピアノ", "パン", "バナナ", "ドア", "テレビ", "ラジオ", "ガラス", "ペン", "デザイン", "バス", "ボタン", "ズボン", "ジム", "ポスト", "ドラマ", "ビル", "パンダ", "ゴリラ", "ダンス", "ベンチ"],
    // The long vowels, the small ッ and the combinations.
    ["コーヒー", "ゲーム", "ケーキ", "スーパー", "ベッド", "サッカー", "チョコレート", "ジュース", "シャツ", "ニュース", "コンピューター", "メニュー", "チーズ", "ショッピング", "キャンプ", "ジャム", "ビール", "タクシー", "スキー", "ハンバーガー", "シャワー", "チャンス"],
  ],
};

export function wordsAsKana(words: readonly string[]): Kana[] {
  return words.map((glyph) => ({ glyph, reading: wordReading(glyph) }));
}
