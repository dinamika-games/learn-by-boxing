// @vitest-environment jsdom
import { readFileSync } from "node:fs";
import { join } from "node:path";
import initSqlJs, { type SqlJsStatic } from "sql.js";
import { beforeAll, describe, expect, it } from "vitest";
import { AnkiRefused, readAnkiPackage } from "../src/content/anki";
import { dayOf, startOfDay } from "../src/quiz/review";

const DATA = join(process.cwd(), "test", "data", "anki");
let sql: SqlJsStatic;

beforeAll(async () => {
  const wasm = readFileSync(join(process.cwd(), "node_modules", "sql.js", "dist", "sql-wasm.wasm"));
  sql = await initSqlJs({ wasmBinary: wasm.buffer.slice(wasm.byteOffset, wasm.byteOffset + wasm.byteLength) as ArrayBuffer });
});

function read(name: string, now = Date.now()) {
  return readAnkiPackage(new Uint8Array(readFileSync(join(DATA, name))), sql, now);
}

async function refusal(name: string): Promise<string> {
  try {
    await read(name);
  } catch (error) {
    if (error instanceof AnkiRefused) return error.problems.join("\n");
    throw error;
  }
  throw new Error(`${name} was imported`);
}

describe("the import from Anki", () => {
  for (const format of ["legacy", "new"]) {
    it(`imports a deck of basic notes, with its pictures and the progress (${format} format)`, async () => {
      // NOTE: The packages are made at noon of 2026-12-06; their days count from that day.
      const now = new Date(2026, 11, 6, 12).getTime();
      const imported = await read(`capitals-${format}.apkg`, now);
      expect(imported.decks.map((d) => d.title)).toEqual(["Capitals"]);
      const deck = imported.decks[0];
      const cards = deck.levels.flatMap((l) => l.cards);
      expect(cards.map((c) => [c.prompt.replace(/<img[^>]*>/, "<img>"), c.answer])).toEqual([
        ["France", "Paris"],
        ["Spain", "<b>Madrid</b>"],
        ["Italy", "Rome"],
        ["Japan", "Tokyo"],
        ["Peru", "Lima"],
        ["The dot <img>", "a dot"],
        ["chien", "dog"],
        ["dog", "chien"],
      ]);
      expect(cards[5].prompt).toMatch(/<img src="data:image\/png;base64,iVBOR/);
      expect(deck.levels[0].choices).toBe(4);
      expect([imported.fresh, imported.started]).toEqual([3, 5]);
      const review = imported.review[deck.id];
      const [france, spain, italy, japan, peru] = cards.map((c) => review[c.id]);
      const today = dayOf(now);
      expect(france).toMatchObject({ queue: "review", interval: 10, ease: 2.3, reps: 5, lapses: 1, due: startOfDay(today + 3) });
      expect(spain).toMatchObject({ queue: "review", interval: 4, due: startOfDay(today - 2) });
      expect(italy).toMatchObject({ queue: "learning", step: 1 });
      expect(japan).toMatchObject({ queue: "relearning", step: 0, interval: 1, ease: 2.1, lapses: 2 });
      // NOTE: A buried card is simply due.
      expect(peru).toMatchObject({ queue: "review", interval: 2 });
      expect(review[cards[6].id]).toBeUndefined();
    });
  }

  it("imports each deck which has cards, the subdecks too", async () => {
    const imported = await read("nested-new.apkg");
    expect(imported.decks.map((d) => d.title).sort()).toEqual(["nested", "nested › sub"]);
  });

  const refused: [string, RegExp][] = [
    ["cloze", /cloze/],
    ["typein", /card templates/],
    ["optional", /card templates/],
    ["template", /card templates/],
    ["sound", /sounds/],
    ["latex", /LaTeX/],
    ["suspended", /suspended/],
    ["fsrs", /FSRS/],
    ["fields", /fields which no card shows/],
  ];
  for (const [name, reason] of refused) {
    for (const format of ["legacy", "new"]) {
      it(`refuses ${name} (${format} format)`, async () => {
        expect(await refusal(`${name}-${format}.apkg`)).toMatch(reason);
      });
    }
  }

  it("says when a file is no Anki package", async () => {
    await expect(readAnkiPackage(new TextEncoder().encode("hello"), sql)).rejects.toThrow(/no Anki package/);
  });
});
