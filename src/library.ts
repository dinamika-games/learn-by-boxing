// The library: decks which come with the game (public/decks/), listed in
// public/decks/index.json. Loading one copies it into the storage, where the
// player can change it; on the first start, all of them come in by themselves.

import type { Deck } from "./content/model";
import { deckFromFile } from "./content/interchange";
import { t } from "./i18n";
import type { Storage } from "./storage";

export interface LibraryEntry {
  /** The file in public/decks/. */
  file: string;
  /** The id of the deck in the file. */
  id: string;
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
  const index = JSON.parse(await fetchText("index.json")) as { file: string; id: string; title: string; description: string }[];
  return index
    .filter((e) => typeof e.file === "string" && /^[\w.-]+\.(json|html)$/.test(e.file))
    .map((e) => ({
      file: e.file,
      id: String(e.id),
      title: String(e.title),
      description: String(e.description ?? ""),
      load: async () => deckFromFile(await fetchText(e.file)),
    }));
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
