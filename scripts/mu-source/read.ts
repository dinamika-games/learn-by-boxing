// Reads the decks of "Mensch und Umwelt" (NMG) for the grades of the primary
// school in Zurich: grade-<grade>-deck-<n>.md, each of 60 questions in German,
// English and French, written as
//
//   **12.**
//   - DE: question — **right answer** · wrong · wrong · wrong
//   - EN: …
//   - FR: …
//
// Each file becomes a deck of one level, open from the start (for sparring),
// written in English, with the German and the French as translations.

import { readFileSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

export type Language = "en" | "de" | "fr";

export interface Question {
  /** The number of the question in its file, from 1. */
  number: number;
  texts: Record<Language, { prompt: string; answer: string; wrong: string[] }>;
}

export interface MuDeck {
  grade: number;
  /** The number of the deck in its grade, from 1. */
  index: number;
  questions: Question[];
}

const DIR = dirname(fileURLToPath(import.meta.url));

function parseLine(line: string, where: string): { prompt: string; answer: string; wrong: string[] } {
  const at = line.lastIndexOf(" — ");
  if (at < 0) {
    throw new Error(`${where}: no " — " before the answers`);
  }
  const answers = line.slice(at + 3).split(" · ").map((a) => a.trim());
  const right = answers[0];
  if (answers.length !== 4 || !right.startsWith("**") || !right.endsWith("**") || new Set(answers).size !== 4) {
    throw new Error(`${where}: not one right answer in bold and three wrong ones`);
  }
  return { prompt: line.slice(0, at).trim(), answer: right.slice(2, -2).trim(), wrong: answers.slice(1) };
}

export function readMuDeck(file: string): MuDeck {
  const [, grade, index] = /grade-(\d)-deck-(\d)\.md$/.exec(file) ?? [];
  const text = readFileSync(file, "utf8");
  const questions = [...text.matchAll(/^\*\*(\d+)\.\*\*\n- DE: (.*)\n- EN: (.*)\n- FR: (.*)$/gm)].map((m) => {
    const where = `${file}, question ${m[1]}`;
    return { number: Number(m[1]), texts: { de: parseLine(m[2], `${where} (DE)`), en: parseLine(m[3], `${where} (EN)`), fr: parseLine(m[4], `${where} (FR)`) } };
  });
  if (questions.length !== (text.match(/^\*\*\d+\.\*\*$/gm) ?? []).length || questions.length === 0) {
    throw new Error(`${file}: a question is not written as DE, EN and FR lines`);
  }
  return { grade: Number(grade), index: Number(index), questions };
}

/** Every deck of the folder, by grade, then by number. */
export function readMuDecks(): MuDeck[] {
  return readdirSync(DIR)
    .filter((name) => /^grade-\d-deck-\d\.md$/.test(name))
    .map((name) => readMuDeck(join(DIR, name)))
    .sort((a, b) => a.grade - b.grade || a.index - b.index);
}
