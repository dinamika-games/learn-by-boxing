import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { root } from "./helpers";

const DIR = join(root, "i18n");
const files = readdirSync(DIR)
  .filter((name) => name.endsWith(".json"))
  .map((name) => ({ name, data: JSON.parse(readFileSync(join(DIR, name), "utf-8")) }));
const english = files.find((file) => file.name === "en.json")!.data.texts as Record<string, string>;
const placeholders = (text: string) => [...text.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort();
const tags = (text: string) => [...text.matchAll(/<\/?([a-zA-Z]+)[^>]*>/g)].map((m) => m[1].toLowerCase());
const intlCode = (code: string) => (code === "hbs" ? "sr-Latn" : code);

/** The keys of the texts which depend on a count, without their ".one", ".other" and the like. */
const pluralBases = [...new Set(Object.keys(english).filter((k) => k.endsWith(".other")).map((k) => k.slice(0, -".other".length)))];
const PLURAL = /\.(zero|one|two|few|many|other)$/;

describe("the languages", () => {
  it("are those of the game", () => {
    expect(files.map((file) => file.data.language.code).sort()).toEqual(
      ["ar", "de", "en", "es", "fr", "hbs", "hi", "it", "ja", "ko", "pt", "ru", "sq", "tr", "zh"],
    );
  });

  it.each(files)("$name names its language and has every text, with the same {placeholders}", ({ name, data }) => {
    expect(name).toBe(`${data.language.code}.json`);
    expect(data.language.name).toBeTruthy();
    for (const [key, text] of Object.entries(english)) {
      if (PLURAL.test(key) && !key.endsWith(".other")) {
        continue;
      }
      expect(data.texts[key], key).toBeTypeOf("string");
      expect(data.texts[key].trim(), key).not.toBe("");
      expect(placeholders(data.texts[key]), key).toEqual(placeholders(text));
    }
  });

  it.each(files)("$name has the {placeholders} of the English in every plural form (where {count} may be left out)", ({ data }) => {
    for (const [key, text] of Object.entries(data.texts as Record<string, string>)) {
      const base = key.replace(PLURAL, "");
      if (!PLURAL.test(key) || !pluralBases.includes(base)) {
        continue;
      }
      const without = (value: string) => placeholders(value).filter((p) => p !== "count");
      expect(without(text), key).toEqual(without(english[`${base}.other`]));
    }
  });

  it.each(files)("$name has no texts which the game does not use", ({ data }) => {
    for (const key of Object.keys(data.texts)) {
      const base = key.replace(PLURAL, "");
      expect(english[key] !== undefined || pluralBases.includes(base), key).toBe(true);
    }
  });

  it.each(files)("$name has the plural forms its language needs", ({ data }) => {
    const categories = new Intl.PluralRules(intlCode(data.language.code)).resolvedOptions().pluralCategories;
    for (const base of pluralBases) {
      for (const category of categories) {
        expect(data.texts[`${base}.${category}`], `${base}.${category}`).toBeTypeOf("string");
      }
    }
  });

  it.each(files)("$name keeps the markup to <b>, <i>, <code> and <br>, and only where the English has it", ({ data }) => {
    for (const [key, text] of Object.entries(data.texts as Record<string, string>)) {
      const found = tags(text);
      const base = key.replace(PLURAL, "");
      if (base.endsWith("_html")) {
        for (const tag of found) {
          expect(["b", "i", "code", "br"], `${key}: <${tag}>`).toContain(tag);
        }
      } else {
        // NOTE: Outside the _html keys a tag is shown as text: only the examples of the English (the note on the markup of the cards).
        expect(found.sort(), key).toEqual(tags(english[key] ?? english[`${base}.other`] ?? "").sort());
      }
    }
  });
});

describe("the texts of the source", () => {
  it("are all in the English catalog", () => {
    const sources = (dir: string): string[] =>
      readdirSync(join(root, dir), { withFileTypes: true }).flatMap((entry) =>
        entry.isDirectory() ? sources(join(dir, entry.name)) : entry.name.endsWith(".ts") ? [join(root, dir, entry.name)] : [],
      );
    const missing: string[] = [];
    let found = 0;
    for (const file of sources("src")) {
      const source = readFileSync(file, "utf-8");
      for (const m of source.matchAll(/\b(t|th|tn|TextError)\(\s*"([a-z][\w.]*)"/g)) {
        found++;
        const key = m[2];
        if (english[key] === undefined && english[`${key}.other`] === undefined) {
          missing.push(`${file.slice(root.length + 1)}: ${key}`);
        }
      }
    }
    expect(found).toBeGreaterThan(200);
    expect(missing).toEqual([]);
  });
});
