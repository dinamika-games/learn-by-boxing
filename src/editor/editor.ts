// The editor of the decks, for the mouse and the keyboard: the decks on the
// left; the deck, its levels and the cards of a level on the right. Every
// change is saved at once (sanitized); the text fields keep what was typed,
// and a preview under each shows what the game will show.

import { deckFromFile, deckToHtml, deckToJson } from "../content/interchange";
import { CHOICES, levelProblems, newCard, newDeck, newLevel, withFreshIds, type Card, type Choices, type Deck } from "../content/model";
import { escapeHtml, plainText, renderInto, safeImageUrl, sanitize, sanitizeChecked } from "../content/sanitize";
import { loadLibrary } from "../library";
import type { Storage } from "../storage";
import { download, pickFile, pickImage } from "./files";

const CHOICE_LABELS: Record<Choices, string> = {
  2: "2 choices: left and right hook",
  4: "4 choices: hooks and uppercuts",
  6: "6 choices: hooks, jabs and uppercuts",
};

type CardField = "prompt" | "answer" | "wrong";

function fileName(title: string, extension: string): string {
  const base = title
    .normalize("NFKD")
    .replace(/[^\w\s-]/g, "")
    .trim()
    .replace(/\s+/g, "-")
    .toLowerCase();
  return `${base || "deck"}.${extension}`;
}

export class Editor {
  isOpen = false;
  private deckId: string | null = null;
  private levelIndex = 0;
  private saveTimer = 0;
  private focused: HTMLTextAreaElement | HTMLInputElement | null = null;

  constructor(
    private readonly root: HTMLElement,
    private readonly storage: Storage,
    private readonly onBack: () => void,
  ) {
    root.addEventListener("input", (e) => this.input(e));
    root.addEventListener("click", (e) => void this.click(e));
    root.addEventListener("change", (e) => this.change(e));
    root.addEventListener("keydown", (e) => this.key(e));
    root.addEventListener("focusin", (e) => {
      const t = e.target as HTMLElement;
      if (t instanceof HTMLTextAreaElement || (t instanceof HTMLInputElement && t.type === "text")) {
        this.focused = t;
      }
    });
  }

  open(): void {
    this.isOpen = true;
    this.root.classList.add("visible");
    document.body.classList.add("editing");
    if (this.deck === null) {
      this.deckId = this.storage.decks[0]?.id ?? null;
      this.levelIndex = 0;
    }
    this.render();
  }

  close(): void {
    if (!this.isOpen) {
      return;
    }
    this.flush();
    this.isOpen = false;
    this.root.classList.remove("visible");
    document.body.classList.remove("editing");
    this.root.replaceChildren();
  }

  private get deck(): Deck | null {
    return this.storage.deck(this.deckId);
  }

  // ------------------------------------------------------------ saving

  /** Save soon (typing); every structural change saves at once. */
  private saveSoon(): void {
    clearTimeout(this.saveTimer);
    this.saveTimer = window.setTimeout(() => this.flush(), 400);
  }

  private flush(): void {
    clearTimeout(this.saveTimer);
    const deck = this.deck;
    if (deck !== null) {
      this.storage.putDeck(deck);
    }
  }

  private saveNow(): void {
    this.flush();
    this.render();
  }

  // ------------------------------------------------------------ rendering

  private render(): void {
    const decks = this.storage.decks;
    const deck = this.deck;
    if (deck !== null) {
      this.levelIndex = Math.min(Math.max(0, this.levelIndex), deck.levels.length - 1);
    }
    const list = decks
      .map(
        (d) => `<button class="ed-deck-item ${d.id === this.deckId ? "selected" : ""}" data-action="select-deck" data-id="${escapeHtml(d.id)}">
          <b>${escapeHtml(d.title)}</b><small>${d.levels.length} level${d.levels.length === 1 ? "" : "s"} · ${d.levels.reduce((n, l) => n + l.cards.length, 0)} cards</small></button>`,
      )
      .join("");
    const scroll = this.root.querySelector(".ed-main")?.scrollTop ?? 0;
    // NOTE: Only our own markup and escaped names go through innerHTML; the HTML of the cards goes into the text fields as
    // their value, and into the previews as sanitized nodes (see fillCards).
    this.root.innerHTML = `
      <header class="ed-header">
        <h1>🥊 Deck editor</h1>
        <span class="ed-saved" aria-live="polite"></span>
        <button data-action="back">Back to the game</button>
      </header>
      <div class="ed-body">
        <aside class="ed-decks">
          <h2>Decks</h2>
          <div class="ed-deck-list">${list || "<p>No decks yet.</p>"}</div>
          <button data-action="new-deck">＋ New deck</button>
          <button data-action="import-deck">Import a deck (JSON or HTML)…</button>
          <button data-action="library">Load from the library…</button>
          <div class="ed-library"></div>
        </aside>
        <main class="ed-main">${deck === null ? '<p class="ed-empty">Pick a deck on the left, or make a new one.</p>' : this.deckHtml(deck)}</main>
      </div>`;
    if (deck !== null) {
      this.fillDeck(deck);
    }
    this.root.querySelector(".ed-main")!.scrollTop = scroll;
  }

  private deckHtml(deck: Deck): string {
    const level = deck.levels[this.levelIndex];
    const tabs = deck.levels
      .map(
        (l, i) =>
          `<button class="ed-level-tab ${i === this.levelIndex ? "selected" : ""}" data-action="select-level" data-index="${i}">${i + 1}. ${escapeHtml(l.title)} <small>(${l.cards.length})</small></button>`,
      )
      .join("");
    const choiceOptions = CHOICES.map((c) => `<option value="${c}" ${level?.choices === c ? "selected" : ""}>${CHOICE_LABELS[c]}</option>`).join("");
    return `
      <section class="ed-deck">
        <div class="ed-row">
          <label class="grow">Title <input type="text" data-deck="title" maxlength="200" /></label>
          <label>Language of the prompts <input type="text" data-deck="lang" maxlength="35" size="6" placeholder="e.g. ja" title="A language code (BCP 47), such as ja, de or fr: it picks the right fonts. Leave it empty if unsure." /></label>
        </div>
        <label>Description <textarea data-deck="description" rows="2" maxlength="4000"></textarea></label>
        <div class="ed-row ed-actions">
          <button data-action="export-json">Export as JSON</button>
          <button data-action="export-html">Export as HTML</button>
          <button data-action="duplicate-deck">Duplicate the deck</button>
          <button class="danger" data-action="delete-deck">Delete the deck</button>
        </div>
      </section>
      <nav class="ed-levels">${tabs}<button data-action="new-level">＋ Level</button></nav>
      ${
        level === undefined
          ? '<p class="ed-empty">The deck has no levels: add one.</p>'
          : `
      <section class="ed-level">
        <div class="ed-row">
          <label class="grow">Level title <input type="text" data-level="title" maxlength="200" /></label>
          <label>Answers <select data-level="choices">${choiceOptions}</select></label>
          <label class="check"><input type="checkbox" data-level="review" /> Mix in the cards of the levels before it</label>
        </div>
        <div class="ed-row ed-actions">
          <button data-action="level-up" ${this.levelIndex === 0 ? "disabled" : ""}>Move the level left</button>
          <button data-action="level-down" ${this.levelIndex === deck.levels.length - 1 ? "disabled" : ""}>Move the level right</button>
          <button data-action="duplicate-level">Duplicate the level</button>
          <button class="danger" data-action="delete-level">Delete the level</button>
        </div>
        <ul class="ed-problems"></ul>
        <div class="ed-toolbar">
          <span>Insert into the field you edit:</span>
          <button data-action="insert-image-url">Image by URL…</button>
          <button data-action="insert-image-file">Image from a file…</button>
          <button data-action="wrap" data-tag="b"><b>Bold</b></button>
          <button data-action="wrap" data-tag="i"><i>Italic</i></button>
          <button data-action="insert" data-text="<br>">Line break</button>
          <span class="spacer"></span>
          <button data-action="bulk">Add many cards…</button>
        </div>
        <details class="ed-help">
          <summary>How to write the cards</summary>
          <p>A card has a <b>prompt</b> (what is asked) and its right <b>answer</b>. The <b>wrong answers</b> are optional, one a line:
          the game shows them first (they are the best for look-alikes and typical mistakes), and fills the rest of the punches with the answers of the other cards of the level.</p>
          <p>Write plain text, or HTML: <code>&lt;b&gt;</code>, <code>&lt;i&gt;</code>, <code>&lt;br&gt;</code>, <code>&lt;sub&gt;</code>, <code>&lt;sup&gt;</code>, <code>&lt;ruby&gt;</code>, lists, tables,
          <code>&lt;span style="color: red"&gt;</code> and images by URL (<code>&lt;img src="https://…" alt="…"&gt;</code>) or from a file.
          Anything active (scripts, event handlers, frames, forms, links, SVG) is removed. Images by URL need the network while playing; images from a file are kept in the deck (they take room in the storage of the browser).</p>
          <p>Keys: <kbd>Ctrl</kbd>+<kbd>Enter</kbd> adds a card after the one you edit; <kbd>Tab</kbd> goes to the next field.</p>
        </details>
        <div class="ed-bulk" hidden>
          <p>One card a line: the prompt, then the answer, then any wrong answers, separated by tabs (paste from a spreadsheet) or by <code>;</code>.</p>
          <textarea rows="8" class="ed-bulk-text" placeholder="7 × 8; 56; 54; 48&#10;Capital of Switzerland; Bern; Zürich; Geneva"></textarea>
          <div class="ed-row"><button data-action="bulk-add">Add the cards</button><button data-action="bulk-cancel">Cancel</button></div>
        </div>
        <table class="ed-cards">
          <thead><tr><th>#</th><th>Prompt</th><th>Answer</th><th>Wrong answers <small>(optional, one a line)</small></th><th></th></tr></thead>
          <tbody></tbody>
        </table>
        <button class="primary" data-action="new-card">＋ Add a card</button>
      </section>`
      }`;
  }

  /** Put the values in: as values of the fields and as sanitized nodes of the previews, never as markup. */
  private fillDeck(deck: Deck): void {
    const field = <T extends HTMLElement>(selector: string) => this.root.querySelector<T>(selector)!;
    field<HTMLInputElement>('[data-deck="title"]').value = deck.title;
    field<HTMLInputElement>('[data-deck="lang"]').value = deck.lang;
    field<HTMLTextAreaElement>('[data-deck="description"]').value = deck.description;
    const level = deck.levels[this.levelIndex];
    if (level === undefined) {
      return;
    }
    field<HTMLInputElement>('[data-level="title"]').value = level.title;
    field<HTMLInputElement>('[data-level="review"]').checked = level.review;
    const body = this.root.querySelector(".ed-cards tbody")!;
    body.replaceChildren(...level.cards.map((card, i) => this.cardRow(card, i, level.cards.length, deck.lang)));
    this.updateProblems();
  }

  private cardRow(card: Card, index: number, count: number, lang: string): HTMLTableRowElement {
    const row = document.createElement("tr");
    row.dataset.card = String(index);
    row.innerHTML = `
      <td class="num">${index + 1}</td>
      <td><textarea data-field="prompt" rows="2" placeholder="What is asked"></textarea><div class="ed-preview" data-preview="prompt"></div></td>
      <td><textarea data-field="answer" rows="2" placeholder="The right answer"></textarea><div class="ed-preview" data-preview="answer"></div></td>
      <td><textarea data-field="wrong" rows="2" placeholder="One a line"></textarea><div class="ed-preview" data-preview="wrong"></div></td>
      <td class="ed-card-actions">
        <button data-action="card-up" title="Move up" ${index === 0 ? "disabled" : ""}>↑</button>
        <button data-action="card-down" title="Move down" ${index === count - 1 ? "disabled" : ""}>↓</button>
        <button data-action="card-delete" title="Delete the card" class="danger">✕</button>
      </td>`;
    row.querySelector<HTMLTextAreaElement>('[data-field="prompt"]')!.value = card.prompt;
    row.querySelector<HTMLTextAreaElement>('[data-field="answer"]')!.value = card.answer;
    row.querySelector<HTMLTextAreaElement>('[data-field="wrong"]')!.value = card.wrong.join("\n");
    if (lang) {
      row.querySelector('[data-preview="prompt"]')!.setAttribute("lang", lang);
    }
    for (const f of ["prompt", "answer", "wrong"] as const) {
      this.preview(row, f, row.querySelector<HTMLTextAreaElement>(`[data-field="${f}"]`)!.value);
    }
    return row;
  }

  /** Show what the game will show, and say when something was taken out. */
  private preview(row: HTMLElement, field: CardField, value: string): void {
    const box = row.querySelector<HTMLElement>(`[data-preview="${field}"]`)!;
    const parts = field === "wrong" ? value.split("\n").filter((line) => line.trim() !== "") : [value];
    const nodes: Node[] = [];
    let removed = false;
    for (const part of parts) {
      const item = document.createElement("span");
      item.className = "ed-preview-item";
      renderInto(item, part);
      nodes.push(item);
      removed ||= sanitizeChecked(part).removed;
    }
    if (removed) {
      const warning = document.createElement("span");
      warning.className = "ed-removed";
      warning.textContent = "⚠ Some markup is not allowed and is left out.";
      nodes.push(warning);
    }
    box.replaceChildren(...nodes);
  }

  private updateProblems(): void {
    const deck = this.deck;
    const list = this.root.querySelector(".ed-problems");
    if (deck === null || list === null || deck.levels[this.levelIndex] === undefined) {
      return;
    }
    const problems = levelProblems(deck, this.levelIndex, plainText);
    list.replaceChildren(
      ...problems.map((p) => {
        const li = document.createElement("li");
        li.textContent = p;
        return li;
      }),
    );
  }

  private showSaved(): void {
    const label = this.root.querySelector(".ed-saved");
    if (label !== null) {
      label.textContent = "Saved";
    }
  }

  // ------------------------------------------------------------ events

  private input(e: Event): void {
    const deck = this.deck;
    const target = e.target as HTMLInputElement | HTMLTextAreaElement;
    if (deck === null) {
      return;
    }
    const level = deck.levels[this.levelIndex];
    if (target.dataset.deck !== undefined) {
      const key = target.dataset.deck as "title" | "description" | "lang";
      deck[key] = key === "lang" ? target.value.trim() : target.value;
      if (key === "title") {
        const item = this.root.querySelector(".ed-deck-item.selected b");
        if (item !== null) item.textContent = target.value;
      }
    } else if (target.dataset.level === "title" && level !== undefined) {
      level.title = target.value;
    } else if (target.dataset.field !== undefined && level !== undefined) {
      const row = target.closest<HTMLElement>("tr")!;
      const card = level.cards[Number(row.dataset.card)];
      const field = target.dataset.field as CardField;
      if (field === "wrong") {
        card.wrong = target.value
          .split("\n")
          .map(sanitize)
          .filter((w) => w.trim() !== "");
      } else {
        card[field] = sanitize(target.value);
      }
      this.preview(row, field, target.value);
      this.updateProblems();
    } else {
      return;
    }
    const saved = this.root.querySelector(".ed-saved");
    if (saved !== null) saved.textContent = "…";
    this.saveSoon();
    window.setTimeout(() => this.showSaved(), 450);
  }

  private change(e: Event): void {
    const deck = this.deck;
    const target = e.target as HTMLInputElement | HTMLSelectElement;
    const level = deck?.levels[this.levelIndex];
    if (deck === null || level === undefined) {
      return;
    }
    if (target.dataset.level === "choices") {
      level.choices = Number(target.value) as Choices;
      this.saveNow();
    } else if (target.dataset.level === "review") {
      level.review = (target as HTMLInputElement).checked;
      this.saveNow();
    } else if (target.dataset.level === "title") {
      this.saveNow();
    }
  }

  private key(e: KeyboardEvent): void {
    const target = e.target as HTMLElement;
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && target.dataset.field !== undefined) {
      e.preventDefault();
      const row = target.closest<HTMLElement>("tr")!;
      this.addCard(Number(row.dataset.card) + 1);
    }
    if (e.key === "Escape") {
      // NOTE: Escape belongs to the editor here, not to the game behind it.
      e.stopPropagation();
    }
  }

  private addCard(at: number): void {
    const level = this.deck?.levels[this.levelIndex];
    if (level === undefined) {
      return;
    }
    level.cards.splice(at, 0, newCard());
    this.saveNow();
    this.root.querySelector<HTMLTextAreaElement>(`tr[data-card="${at}"] [data-field="prompt"]`)?.focus();
  }

  /** Put text at the caret of the field being edited (or around its selection). */
  private insert(before: string, after = ""): void {
    const field = this.focused;
    if (field === null || !field.isConnected) {
      alert("Click into a field of a card first.");
      return;
    }
    const start = field.selectionStart ?? field.value.length;
    const end = field.selectionEnd ?? start;
    field.setRangeText(before + field.value.slice(start, end) + after, start, end, "end");
    field.focus();
    field.dispatchEvent(new Event("input", { bubbles: true }));
  }

  private async click(e: Event): Promise<void> {
    const button = (e.target as HTMLElement).closest<HTMLButtonElement>("button[data-action]");
    if (button === null || button.disabled) {
      return;
    }
    const action = button.dataset.action!;
    const deck = this.deck;
    const level = deck?.levels[this.levelIndex];
    const row = button.closest<HTMLElement>("tr[data-card]");
    const cardIndex = row === null ? -1 : Number(row.dataset.card);
    const move = <T>(list: T[], from: number, to: number) => {
      const [item] = list.splice(from, 1);
      list.splice(to, 0, item);
    };
    try {
      switch (action) {
        case "back":
          this.close();
          this.onBack();
          return;
        case "select-deck":
          this.flush();
          this.deckId = button.dataset.id!;
          this.levelIndex = 0;
          this.render();
          return;
        case "new-deck": {
          this.flush();
          const fresh = newDeck();
          this.storage.putDeck(fresh);
          this.deckId = fresh.id;
          this.levelIndex = 0;
          this.render();
          this.root.querySelector<HTMLInputElement>('[data-deck="title"]')?.select();
          return;
        }
        case "import-deck":
          await this.importDeck();
          return;
        case "library":
          await this.showLibrary();
          return;
        case "load-library": {
          const entries = await loadLibrary();
          const entry = entries.find((x) => x.file === button.dataset.file);
          if (entry === undefined) return;
          if (this.storage.deck(entry.id) !== null && !confirm(`"${entry.title}" is here already. Load it again, and lose your changes to it?`)) {
            return;
          }
          const loaded = await entry.load();
          this.storage.putDeck(loaded);
          this.deckId = loaded.id;
          this.levelIndex = 0;
          this.render();
          return;
        }
      }
      if (deck === null) {
        return;
      }
      switch (action) {
        case "export-json":
          this.flush();
          download(fileName(deck.title, "json"), deckToJson(deck), "application/json");
          break;
        case "export-html":
          this.flush();
          download(fileName(deck.title, "html"), deckToHtml(deck), "text/html");
          break;
        case "duplicate-deck": {
          this.flush();
          const copy = withFreshIds(deck);
          copy.title = `${deck.title} (copy)`;
          this.storage.putDeck(copy);
          this.deckId = copy.id;
          this.render();
          break;
        }
        case "delete-deck":
          if (confirm(`Delete the deck "${deck.title}", and the progress of all the players in it? Export it first, to keep a copy.`)) {
            this.storage.deleteDeck(deck.id);
            this.deckId = this.storage.decks[0]?.id ?? null;
            this.levelIndex = 0;
            this.render();
          }
          break;
        case "select-level":
          this.flush();
          this.levelIndex = Number(button.dataset.index);
          this.render();
          break;
        case "new-level": {
          const previous = deck.levels[deck.levels.length - 1];
          deck.levels.push(newLevel(`Level ${deck.levels.length + 1}`, previous?.choices ?? 4));
          this.levelIndex = deck.levels.length - 1;
          this.saveNow();
          break;
        }
        case "level-up":
          move(deck.levels, this.levelIndex, this.levelIndex - 1);
          this.levelIndex--;
          this.saveNow();
          break;
        case "level-down":
          move(deck.levels, this.levelIndex, this.levelIndex + 1);
          this.levelIndex++;
          this.saveNow();
          break;
        case "duplicate-level": {
          const copy = withFreshIds({ ...deck, levels: [level!] }).levels[0];
          copy.title = `${level!.title} (copy)`;
          deck.levels.splice(this.levelIndex + 1, 0, copy);
          this.levelIndex++;
          this.saveNow();
          break;
        }
        case "delete-level":
          if (confirm(`Delete the level "${level!.title}" with its ${level!.cards.length} cards?`)) {
            deck.levels.splice(this.levelIndex, 1);
            this.levelIndex = Math.max(0, this.levelIndex - 1);
            this.saveNow();
          }
          break;
        case "new-card":
          this.addCard(level!.cards.length);
          break;
        case "card-up":
          move(level!.cards, cardIndex, cardIndex - 1);
          this.saveNow();
          break;
        case "card-down":
          move(level!.cards, cardIndex, cardIndex + 1);
          this.saveNow();
          break;
        case "card-delete": {
          const card = level!.cards[cardIndex];
          const empty = card.prompt === "" && card.answer === "" && card.wrong.length === 0;
          if (empty || confirm(`Delete the card "${plainText(card.prompt).slice(0, 40)}"?`)) {
            level!.cards.splice(cardIndex, 1);
            this.saveNow();
          }
          break;
        }
        case "insert":
          this.insert(button.dataset.text ?? "");
          break;
        case "wrap":
          this.insert(`<${button.dataset.tag}>`, `</${button.dataset.tag}>`);
          break;
        case "insert-image-url": {
          const field = this.focused;
          const url = prompt("The URL of the image (https://…):");
          if (url === null) break;
          const safe = safeImageUrl(url);
          if (safe === null) {
            alert("That is no URL of an image: it must start with https:// (or http://).");
            break;
          }
          const alt = prompt("A short description of the image (for those who cannot see it), or leave it empty:") ?? "";
          this.focused = field;
          this.insert(`<img src="${escapeHtml(safe)}" alt="${escapeHtml(alt)}">`);
          break;
        }
        case "insert-image-file": {
          const field = this.focused;
          const url = await pickImage();
          if (url === null) break;
          this.focused = field;
          this.insert(`<img src="${url}" alt="">`);
          break;
        }
        case "bulk":
          this.root.querySelector<HTMLElement>(".ed-bulk")!.hidden = false;
          this.root.querySelector<HTMLTextAreaElement>(".ed-bulk-text")!.focus();
          break;
        case "bulk-cancel":
          this.root.querySelector<HTMLElement>(".ed-bulk")!.hidden = true;
          break;
        case "bulk-add": {
          const text = this.root.querySelector<HTMLTextAreaElement>(".ed-bulk-text")!.value;
          const cards = parseBulk(text);
          level!.cards.push(...cards);
          this.saveNow();
          break;
        }
      }
    } catch (error) {
      alert(error instanceof Error ? error.message : String(error));
    }
  }

  private async importDeck(): Promise<void> {
    const file = await pickFile(".json,.html,.htm,application/json,text/html");
    if (file === null) {
      return;
    }
    let deck: Deck;
    try {
      deck = deckFromFile(file.text);
    } catch (error) {
      alert(`Could not import ${file.name}: ${error instanceof Error ? error.message : String(error)}`);
      return;
    }
    this.flush();
    const existing = this.storage.deck(deck.id);
    if (existing !== null && !confirm(`The deck "${existing.title}" is here already. OK replaces it; Cancel imports a copy next to it.`)) {
      deck = withFreshIds(deck);
    }
    this.storage.putDeck(deck);
    this.deckId = deck.id;
    this.levelIndex = 0;
    this.render();
  }

  private async showLibrary(): Promise<void> {
    const box = this.root.querySelector(".ed-library")!;
    box.textContent = "Loading…";
    const entries = await loadLibrary();
    box.innerHTML = entries
      .map((e) => `<button data-action="load-library" data-file="${escapeHtml(e.file)}"><b>${escapeHtml(e.title)}</b><small>${escapeHtml(e.description)}</small></button>`)
      .join("");
  }
}

/** Cards from lines of text: prompt, answer, wrong answers, separated by tabs (or, without tabs, by semicolons). */
export function parseBulk(text: string): Card[] {
  const cards: Card[] = [];
  for (const line of text.split(/\r?\n/)) {
    if (line.trim() === "") {
      continue;
    }
    const parts = (line.includes("\t") ? line.split("\t") : line.split(";")).map((p) => p.trim());
    const [prompt, answer = "", ...wrong] = parts;
    cards.push({ ...newCard(), prompt: sanitize(prompt), answer: sanitize(answer), wrong: wrong.filter((w) => w !== "").map(sanitize) });
  }
  return cards;
}
