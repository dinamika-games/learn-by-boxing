// The library: decks which come with the game (public/decks/), listed in
// public/decks/index.json. Loading one copies it into the storage, where the
// player can change it; on the first start, all of them come in by themselves.
// The index has the title and the description of every deck, in the deck's
// language (`lang`) and in its translations, as the deck has them.

import { pickLanguage, type Deck } from "./content/model";
import { deckFromFile } from "./content/interchange";
import { language, t } from "./i18n";
import type { Storage } from "./storage";

export interface LibraryEntry {
  /** The file in public/decks/. */
  file: string;
  /** The id of the deck in the file. */
  id: string;
  /** In the language of the game, if the deck has it (else English, else the deck's own). */
  title: string;
  description: string;
  load: () => Promise<Deck>;
}

const BASE = `${import.meta.env.BASE_URL}decks/`;

async function fetchText(file: string): Promise<string> {
  const response = await fetch(BASE + file);
  if (!response.ok) {
    throw new Error(t("library.load_failed", { file, status: response.status, status_text: response.statusText }));
  }
  return response.text();
}

export async function loadLibrary(): Promise<LibraryEntry[]> {
  type Texts = { title: string; description?: string };
  type Entry = Texts & { file: string; id: string; lang?: string; translations?: Record<string, Texts> };
  const index = JSON.parse(await fetchText("index.json")) as Entry[];
  return index
    .filter((e) => typeof e.file === "string" && /^[\w.-]+\.(json|html)$/.test(e.file))
    .map((e) => {
      const own = typeof e.lang === "string" ? e.lang : "";
      const translations = typeof e.translations === "object" && e.translations !== null ? e.translations : {};
      const chosen = pickLanguage([own, ...Object.keys(translations)], language());
      const texts: Texts = (chosen !== undefined && chosen !== own ? translations[chosen] : undefined) ?? e;
      return {
        file: e.file,
        id: String(e.id),
        title: String(texts.title ?? e.title),
        description: String(texts.description ?? e.description ?? ""),
        load: async () => deckFromFile(await fetchText(e.file)),
      };
    });
}

/** Load the decks of the library which were never loaded before. */
export async function installMissing(storage: Storage): Promise<void> {
  const entries = await loadLibrary();
  let changed = false;
  for (const entry of entries) {
    if (storage.store.installed.includes(entry.file)) {
      continue;
    }
    if (storage.deck(entry.id) === null) {
      storage.store.decks.push(await entry.load());
    }
    storage.store.installed.push(entry.file);
    changed = true;
  }
  if (changed) {
    storage.save();
  }
}
