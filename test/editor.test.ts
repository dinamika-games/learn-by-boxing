// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from "vitest";
import { newDeck, newTranslation } from "../src/content/model";
import { Editor } from "../src/editor/editor";
import { Storage } from "../src/storage";

describe("the extra time to answer in the editor", () => {
  const data = new Map<string, string>();
  const backend = { getItem: (k: string) => data.get(k) ?? null, setItem: (k: string, v: string) => void data.set(k, v) };
  let root: HTMLElement;
  let editor: Editor;
  let id: string;
  const field = () => root.querySelector<HTMLInputElement>('[data-deck="extraSeconds"]');
  const type = (typed: string) => {
    field()!.value = typed;
    field()!.dispatchEvent(new Event("input", { bubbles: true }));
    field()!.dispatchEvent(new Event("change", { bubbles: true }));
  };
  /** The extra seconds as stored, read anew. */
  const stored = () => new Storage(backend).deck(id)!.extraSeconds;

  beforeEach(() => {
    data.clear();
    const storage = new Storage(backend);
    const deck = { ...newDeck("Long questions"), lang: "en", extraSeconds: 6, translations: { de: newTranslation() } };
    id = deck.id;
    storage.putDeck(deck);
    root = document.createElement("div");
    editor = new Editor(root, storage, () => {});
    editor.open();
  });

  it("shows the seconds of the deck, and saves what is typed", () => {
    expect(field()!.value).toBe("6");
    type("12.5");
    editor.close();
    expect(stored()).toBe(12.5);
  });

  it.each([["100", 60], ["-3", 0], ["", 0]])("keeps %j within the bounds, and shows what it keeps", (typed, kept) => {
    type(typed);
    expect(field()!.value).toBe(String(kept));
    editor.close();
    expect(stored()).toBe(kept);
  });

  it("belongs to the deck, not to a translation", () => {
    const languages = root.querySelector<HTMLSelectElement>("[data-edit-lang]")!;
    languages.value = "de";
    languages.dispatchEvent(new Event("change", { bubbles: true }));
    expect(field()).toBeNull();
    editor.close();
    expect(stored()).toBe(6);
  });
});
