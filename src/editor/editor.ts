// The editor of the decks, for the mouse and the keyboard. On the left, the
// decks, the levels of the open deck and the cards of the open level, only to
// pick one; on the right, the form of the one thing picked: a deck, a level or
// a single card. Every change is saved at once (sanitized); the fields keep
// what was typed, and the preview shows what the game will show.

import { deckFromFile, deckToHtml, deckToJson } from "../content/interchange";
import { CHOICES, levelProblems, newCard, newDeck, newLevel, withFreshIds, type Choices, type Deck } from "../content/model";
import { escapeHtml, plainText, renderInto, safeImageUrl, sanitize, sanitizeChecked } from "../content/sanitize";
import { t, th, tn } from "../i18n";
import type { Storage } from "../storage";
import { download, pickFile, pickImage } from "./files";

/** The catalog key of the label of each number of choices. */
const CHOICE_LABELS: Record<Choices, string> = {
  2: "editor.level.choices.2",
  4: "editor.level.choices.4",
  6: "editor.level.choices.6",
};

/** What the form on the right edits. */
type View = { kind: "deck" } | { kind: "level"; level: number } | { kind: "card"; level: number; card: number };

function fileName(title: string, extension: string): string {
  const base = title
    .normalize("NFKD")
    .replace(/[^\w\s-]/g, "")
    .trim()
    .replace(/\s+/g, "-")
    .toLowerCase();
  return `${base || "deck"}.${extension}`;
}

/** The text of a card for the list on the left. */
function cardLabel(prompt: string, answer: string): string {
  const p = plainText(prompt) || t("editor.no_prompt");
  const a = plainText(answer) || "?";
  return `${p.slice(0, 40)} → ${a.slice(0, 30)}`;
}

export class Editor {
  isOpen = false;
  private deckId: string | null = null;
  private view: View = { kind: "deck" };
  private saveTimer = 0;

  constructor(
    private readonly root: HTMLElement,
    private readonly storage: Storage,
    private readonly onBack: () => void,
  ) {
    root.addEventListener("input", (e) => this.input(e));
    root.addEventListener("change", (e) => this.change(e));
    root.addEventListener("click", (e) => void this.click(e));
    root.addEventListener("keydown", (e) => this.key(e));
  }

  open(): void {
    this.isOpen = true;
    this.root.classList.add("visible");
    document.body.classList.add("editing");
    if (this.deck === null) {
      this.deckId = this.storage.decks[0]?.id ?? null;
      this.view = { kind: "deck" };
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

  /** Save, and show what is picked anew (after a change of the structure). */
  private go(view: View): void {
    this.flush();
    this.view = view;
    this.render();
  }

  // ------------------------------------------------------------ rendering

  private render(): void {
    const deck = this.deck;
    if (deck !== null && this.view.kind !== "deck") {
      // NOTE: What was picked may be gone (deleted, moved): fall back to what holds it.
      const level = deck.levels[this.view.level];
      if (level === undefined) {
        this.view = { kind: "deck" };
      } else if (this.view.kind === "card" && level.cards[this.view.card] === undefined) {
        this.view = { kind: "level", level: this.view.level };
      }
    }
    const scroll = this.root.querySelector(".ed-nav")?.scrollTop ?? 0;
    // NOTE: Only our own markup and escaped text go through innerHTML; the HTML of the cards goes into the fields as their
    // value, and into the preview as sanitized nodes.
    this.root.innerHTML = `
      <header class="ed-header">
        <button class="ed-home" data-action="back" title="${th("editor.back.title")}">⌂ ${th("editor.back")}</button>
        <h1>${th("editor.heading")}</h1>
        <span class="ed-saved"></span>
      </header>
      <div class="ed-body">
        <nav class="ed-nav">${this.navHtml()}</nav>
        <main class="ed-form">${deck === null ? `<p class="ed-empty">${th("editor.empty")}</p>` : this.formHtml(deck)}</main>
      </div>`;
    this.root.querySelector(".ed-nav")!.scrollTop = scroll;
    if (deck !== null) {
      this.fill(deck);
    }
  }

  private navHtml(): string {
    const v = this.view;
    const openLevel = v.kind === "deck" ? -1 : v.level;
    const decks = this.storage.decks
      .map((deck) => {
        const current = deck.id === this.deckId;
        let tree = "";
        if (current) {
          const levels = deck.levels
            .map((level, i) => {
              const cards =
                i !== openLevel
                  ? ""
                  : level.cards
                      .map(
                        (card, j) =>
                          `<button class="ed-item ed-card ${v.kind === "card" && v.card === j ? "selected" : ""}" data-go="card" data-level="${i}" data-card="${j}">${escapeHtml(cardLabel(card.prompt, card.answer))}</button>`,
                      )
                      .join("") + `<button class="ed-add ed-card" data-action="new-card" data-level="${i}">＋ ${th("editor.new_card")}</button>`;
              return `<button class="ed-item ed-level ${v.kind === "level" && v.level === i ? "selected" : ""}" data-go="level" data-level="${i}">${i + 1}. ${escapeHtml(level.title)} <small>${level.cards.length}</small></button>${cards}`;
            })
            .join("");
          tree = `${levels}<button class="ed-add ed-level" data-action="new-level">＋ ${th("editor.new_level")}</button>`;
        }
        return `<button class="ed-item ed-deck ${current && v.kind === "deck" ? "selected" : ""}" data-go="deck" data-deck="${escapeHtml(deck.id)}">${escapeHtml(deck.title)}</button>${tree}`;
      })
      .join("");
    return `${decks}
      <div class="ed-nav-actions">
        <button data-action="new-deck">＋ ${th("editor.new_deck")}</button>
        <button data-action="import-deck">${th("editor.import_deck")}</button>
      </div>`;
  }

  private formHtml(deck: Deck): string {
    const v = this.view;
    if (v.kind === "deck") {
      return `
        <h2>${th("editor.deck.heading")}</h2>
        <label>${th("editor.title")} <input type="text" data-deck="title" maxlength="200" /></label>
        <label>${th("editor.deck.description")} <textarea data-deck="description" rows="3" maxlength="4000"></textarea></label>
        <label class="short">${th("editor.deck.lang")} <small>${th("editor.optional")}</small> <input type="text" data-deck="lang" maxlength="35" placeholder="${th("editor.deck.lang.placeholder")}" /></label>
        <p class="ed-note">${th("editor.deck.lang.note_html")}</p>
        <div class="ed-buttons">
          <button data-action="export-json">${th("editor.deck.export_json")}</button>
          <button data-action="export-html">${th("editor.deck.export_html")}</button>
          <button class="danger" data-action="delete-deck">${th("editor.deck.delete")}</button>
        </div>`;
    }
    const level = deck.levels[v.level];
    if (v.kind === "level") {
      const options = CHOICES.map((c) => `<option value="${c}" ${level.choices === c ? "selected" : ""}>${th(CHOICE_LABELS[c])}</option>`).join("");
      return `
        <h2>${th("editor.level.heading", { n: v.level + 1 })}</h2>
        <label>${th("editor.title")} <input type="text" data-level="title" maxlength="200" /></label>
        <label class="short">${th("editor.level.choices")} <select data-level="choices">${options}</select></label>
        <label class="check"><input type="checkbox" data-level="review" /> ${th("editor.level.review")}</label>
        <ul class="ed-problems"></ul>
        <div class="ed-buttons">
          <button data-action="new-card" data-level="${v.level}">＋ ${th("editor.new_card")}</button>
          <button data-action="level-up" ${v.level === 0 ? "disabled" : ""}>${th("editor.level.up")}</button>
          <button data-action="level-down" ${v.level === deck.levels.length - 1 ? "disabled" : ""}>${th("editor.level.down")}</button>
          <button class="danger" data-action="delete-level">${th("editor.level.delete")}</button>
        </div>`;
    }
    const card = level.cards[v.card];
    return `
      <h2>${th("editor.card.heading", { n: v.card + 1, total: level.cards.length })} <small>· ${escapeHtml(level.title)}</small></h2>
      <label>${th("editor.card.prompt")} <small>${th("editor.card.prompt.hint")}</small> <textarea data-card="prompt" rows="2"></textarea></label>
      <div class="ed-picture">${th("editor.card.picture")} <button data-action="image-file">${th("editor.card.picture.file")}</button> <button data-action="image-url">${th("editor.card.picture.url")}</button></div>
      <label>${th("editor.card.answer")} <small>${th("editor.card.answer.hint")}</small> <input type="text" data-card="answer" /></label>
      <div class="ed-wrong">
        <div class="ed-label">${th("editor.card.wrong")} <small>${th("editor.card.wrong.hint")}</small></div>
        ${card.wrong.map((_, i) => this.wrongHtml(i)).join("")}
        <button data-action="add-wrong">＋ ${th("editor.card.wrong.add")}</button>
      </div>
      <div class="ed-label">${th("editor.card.preview")}</div>
      <div class="ed-preview"><div class="ed-preview-prompt"></div><div class="ed-preview-answers"></div></div>
      <p class="ed-note">${th("editor.card.markup_note")}</p>
      <div class="ed-buttons">
        <button data-action="previous-card" ${v.card === 0 ? "disabled" : ""}>← ${th("editor.card.previous")}</button>
        <button data-action="next-card">${v.card === level.cards.length - 1 ? `＋ ${th("editor.new_card")}` : `${th("editor.card.next")} →`}</button>
        <button class="danger" data-action="delete-card">${th("editor.card.delete")}</button>
      </div>`;
  }

  private wrongHtml(i: number): string {
    return `<div class="ed-wrong-row"><input type="text" data-wrong="${i}" /><button data-action="remove-wrong" data-index="${i}" title="${th("editor.card.wrong.remove")}">✕</button></div>`;
  }

  /** Put the values in: as values of the fields and as sanitized nodes of the preview, never as markup. */
  private fill(deck: Deck): void {
    const set = (selector: string, value: string) => {
      const field = this.root.querySelector<HTMLInputElement | HTMLTextAreaElement>(selector);
      if (field !== null) field.value = value;
    };
    const v = this.view;
    if (v.kind === "deck") {
      set('[data-deck="title"]', deck.title);
      set('[data-deck="description"]', deck.description);
      set('[data-deck="lang"]', deck.lang);
      return;
    }
    const level = deck.levels[v.level];
    if (v.kind === "level") {
      set('[data-level="title"]', level.title);
      this.root.querySelector<HTMLInputElement>('[data-level="review"]')!.checked = level.review;
      this.updateProblems();
      return;
    }
    const card = level.cards[v.card];
    set('[data-card="prompt"]', card.prompt);
    set('[data-card="answer"]', card.answer);
    card.wrong.forEach((w, i) => set(`[data-wrong="${i}"]`, w));
    this.updatePreview();
  }

  private updatePreview(): void {
    const box = this.root.querySelector(".ed-preview");
    if (box === null) {
      return;
    }
    const fields = [...this.root.querySelectorAll<HTMLInputElement | HTMLTextAreaElement>("[data-card], [data-wrong]")];
    const prompt = box.querySelector(".ed-preview-prompt")!;
    renderInto(prompt, this.root.querySelector<HTMLTextAreaElement>('[data-card="prompt"]')!.value);
    if (this.deck?.lang) prompt.setAttribute("lang", this.deck.lang);
    const answers = [...this.root.querySelectorAll<HTMLInputElement>('[data-card="answer"], [data-wrong]')]
      .filter((f) => f.value.trim() !== "")
      .map((f) => {
        const item = document.createElement("span");
        item.className = f.dataset.card === "answer" ? "right" : "wrong";
        renderInto(item, f.value);
        return item;
      });
    const nodes: Node[] = [...answers];
    if (fields.some((f) => sanitizeChecked(f.value).removed)) {
      const warning = document.createElement("span");
      warning.className = "ed-removed";
      warning.textContent = `⚠ ${t("editor.card.markup_removed")}`;
      nodes.push(warning);
    }
    box.querySelector(".ed-preview-answers")!.replaceChildren(...nodes);
  }

  private updateProblems(): void {
    const deck = this.deck;
    const list = this.root.querySelector(".ed-problems");
    if (deck === null || list === null || this.view.kind === "deck") {
      return;
    }
    list.replaceChildren(
      ...levelProblems(deck, this.view.level, plainText).map((p) => {
        const li = document.createElement("li");
        li.textContent = p;
        return li;
      }),
    );
  }

  /** Change the text of the picked item on the left as its title or card changes. */
  private updateNav(text: string): void {
    const item = this.root.querySelector(".ed-nav .selected");
    if (item === null) {
      return;
    }
    if (this.view.kind === "level") {
      item.childNodes[0].textContent = `${this.view.level + 1}. ${text} `;
    } else {
      item.textContent = text;
    }
  }

  // ------------------------------------------------------------ events

  private input(e: Event): void {
    const deck = this.deck;
    const target = e.target as HTMLInputElement | HTMLTextAreaElement;
    const v = this.view;
    if (deck === null) {
      return;
    }
    if (target.dataset.deck !== undefined) {
      const key = target.dataset.deck as "title" | "description" | "lang";
      deck[key] = key === "lang" ? target.value.trim() : target.value;
      if (key === "title") this.updateNav(target.value);
    } else if (target.dataset.level === "title" && v.kind === "level") {
      deck.levels[v.level].title = target.value;
      this.updateNav(target.value);
    } else if (v.kind === "card" && (target.dataset.card !== undefined || target.dataset.wrong !== undefined)) {
      const card = deck.levels[v.level].cards[v.card];
      if (target.dataset.card === "prompt") card.prompt = sanitize(target.value);
      if (target.dataset.card === "answer") card.answer = sanitize(target.value);
      card.wrong = [...this.root.querySelectorAll<HTMLInputElement>("[data-wrong]")].map((f) => sanitize(f.value)).filter((w) => w.trim() !== "");
      this.updatePreview();
      this.updateNav(cardLabel(card.prompt, card.answer));
    } else {
      return;
    }
    this.root.querySelector(".ed-saved")!.textContent = t("editor.saving");
    this.saveSoon();
    window.setTimeout(() => {
      const saved = this.root.querySelector(".ed-saved");
      if (saved !== null) saved.textContent = t("editor.saved");
    }, 500);
  }

  private change(e: Event): void {
    const deck = this.deck;
    const target = e.target as HTMLInputElement | HTMLSelectElement;
    const v = this.view;
    if (deck === null || v.kind !== "level") {
      return;
    }
    if (target.dataset.level === "choices") {
      deck.levels[v.level].choices = Number(target.value) as Choices;
    } else if (target.dataset.level === "review") {
      deck.levels[v.level].review = (target as HTMLInputElement).checked;
    } else {
      return;
    }
    this.flush();
    this.updateProblems();
  }

  private key(e: KeyboardEvent): void {
    const target = e.target as HTMLElement;
    if (e.key === "Escape") {
      // NOTE: Escape leaves the editor (from anywhere in it but a field being typed in, where it would come by mistake).
      e.stopPropagation();
      if (!(target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement)) {
        this.close();
        this.onBack();
      }
      return;
    }
    if (this.view.kind !== "card" || e.key !== "Enter") {
      return;
    }
    if (e.ctrlKey || e.metaKey) {
      // NOTE: Ctrl+Enter: on to the next card (a new one after the last).
      e.preventDefault();
      this.nextCard();
    } else if (target.dataset.card === "answer" || target.dataset.wrong !== undefined) {
      // NOTE: Enter in an answer: on to the next wrong answer, or a new one.
      e.preventDefault();
      const fields = [...this.root.querySelectorAll<HTMLInputElement>("[data-wrong]")];
      const next = target.dataset.card === "answer" ? fields[0] : fields[Number(target.dataset.wrong) + 1];
      if (next !== undefined) {
        next.focus();
      } else if (target instanceof HTMLInputElement && target.value.trim() !== "") {
        this.addWrong();
      }
    }
  }

  private addWrong(): void {
    const v = this.view;
    const deck = this.deck;
    if (deck === null || v.kind !== "card") {
      return;
    }
    // NOTE: A field of its own, empty until typed into (an empty one is not saved).
    const rows = this.root.querySelectorAll("[data-wrong]").length;
    const holder = document.createElement("div");
    holder.innerHTML = this.wrongHtml(rows);
    const row = holder.firstElementChild!;
    this.root.querySelector('[data-action="add-wrong"]')!.before(row);
    row.querySelector("input")!.focus();
  }

  private nextCard(): void {
    const deck = this.deck;
    const v = this.view;
    if (deck === null || v.kind !== "card") {
      return;
    }
    const cards = deck.levels[v.level].cards;
    if (v.card === cards.length - 1) {
      cards.push(newCard());
    }
    this.go({ kind: "card", level: v.level, card: v.card + 1 });
    this.root.querySelector<HTMLTextAreaElement>('[data-card="prompt"]')?.focus();
  }

  /** Put text at the caret of the prompt. */
  private insertIntoPrompt(text: string): void {
    const field = this.root.querySelector<HTMLTextAreaElement>('[data-card="prompt"]');
    if (field === null) {
      return;
    }
    const at = field.selectionEnd ?? field.value.length;
    field.setRangeText(text, at, at, "end");
    field.focus();
    field.dispatchEvent(new Event("input", { bubbles: true }));
  }

  private async click(e: Event): Promise<void> {
    const button = (e.target as HTMLElement).closest<HTMLButtonElement>("button");
    if (button === null || button.disabled) {
      return;
    }
    const deck = this.deck;
    const v = this.view;
    try {
      if (button.dataset.go !== undefined) {
        if (button.dataset.go === "deck") {
          this.flush();
          this.deckId = button.dataset.deck!;
          this.go({ kind: "deck" });
        } else if (button.dataset.go === "level") {
          this.go({ kind: "level", level: Number(button.dataset.level) });
        } else {
          this.go({ kind: "card", level: Number(button.dataset.level), card: Number(button.dataset.card) });
        }
        return;
      }
      const move = <T>(list: T[], from: number, to: number) => list.splice(to, 0, ...list.splice(from, 1));
      switch (button.dataset.action) {
        case "back":
          this.close();
          this.onBack();
          return;
        case "new-deck": {
          this.flush();
          const fresh = newDeck();
          this.storage.putDeck(fresh);
          this.deckId = fresh.id;
          this.go({ kind: "deck" });
          this.root.querySelector<HTMLInputElement>('[data-deck="title"]')?.select();
          return;
        }
        case "import-deck":
          await this.importDeck();
          return;
      }
      if (deck === null) {
        return;
      }
      switch (button.dataset.action) {
        case "export-json":
          this.flush();
          download(fileName(deck.title, "json"), deckToJson(deck), "application/json");
          break;
        case "export-html":
          this.flush();
          download(fileName(deck.title, "html"), deckToHtml(deck), "text/html");
          break;
        case "delete-deck":
          if (confirm(t("editor.deck.delete.confirm", { title: deck.title }))) {
            this.storage.deleteDeck(deck.id);
            this.deckId = this.storage.decks[0]?.id ?? null;
            this.go({ kind: "deck" });
          }
          break;
        case "new-level": {
          deck.levels.push(newLevel(t("model.level_title", { n: deck.levels.length + 1 }), deck.levels[deck.levels.length - 1]?.choices ?? 4));
          this.go({ kind: "level", level: deck.levels.length - 1 });
          this.root.querySelector<HTMLInputElement>('[data-level="title"]')?.select();
          break;
        }
        case "level-up":
        case "level-down":
          if (v.kind === "level") {
            const to = v.level + (button.dataset.action === "level-up" ? -1 : 1);
            move(deck.levels, v.level, to);
            this.go({ kind: "level", level: to });
          }
          break;
        case "delete-level":
          if (v.kind === "level" && confirm(tn("editor.level.delete.confirm", deck.levels[v.level].cards.length, { title: deck.levels[v.level].title }))) {
            deck.levels.splice(v.level, 1);
            this.go(deck.levels.length === 0 ? { kind: "deck" } : { kind: "level", level: Math.max(0, v.level - 1) });
          }
          break;
        case "new-card": {
          const level = Number(button.dataset.level);
          deck.levels[level].cards.push(newCard());
          this.go({ kind: "card", level, card: deck.levels[level].cards.length - 1 });
          this.root.querySelector<HTMLTextAreaElement>('[data-card="prompt"]')?.focus();
          break;
        }
        case "previous-card":
          if (v.kind === "card") this.go({ kind: "card", level: v.level, card: v.card - 1 });
          break;
        case "next-card":
          this.nextCard();
          break;
        case "delete-card":
          if (v.kind === "card") {
            const cards = deck.levels[v.level].cards;
            const card = cards[v.card];
            const empty = card.prompt === "" && card.answer === "" && card.wrong.length === 0;
            if (empty || confirm(t("editor.card.delete.confirm", { prompt: plainText(card.prompt).slice(0, 40) }))) {
              cards.splice(v.card, 1);
              this.go(cards.length === 0 ? { kind: "level", level: v.level } : { kind: "card", level: v.level, card: Math.min(v.card, cards.length - 1) });
            }
          }
          break;
        case "add-wrong":
          this.addWrong();
          break;
        case "remove-wrong": {
          const row = button.closest(".ed-wrong-row")!;
          const input = row.querySelector("input")!;
          row.remove();
          // NOTE: Number the fields anew, and save what is left.
          this.root.querySelectorAll<HTMLInputElement>("[data-wrong]").forEach((f, i) => (f.dataset.wrong = String(i)));
          input.value = "";
          this.root.querySelector<HTMLTextAreaElement>('[data-card="prompt"]')!.dispatchEvent(new Event("input", { bubbles: true }));
          break;
        }
        case "image-file": {
          const url = await pickImage();
          if (url !== null) this.insertIntoPrompt(`<img src="${url}" alt="">`);
          break;
        }
        case "image-url": {
          const url = prompt(t("editor.card.picture.url.prompt"));
          if (url === null) break;
          const safe = safeImageUrl(url);
          if (safe === null) {
            alert(t("editor.card.picture.url.invalid"));
            break;
          }
          this.insertIntoPrompt(`<img src="${escapeHtml(safe)}" alt="">`);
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
      alert(t("editor.deck.import_failed", { name: file.name, error: error instanceof Error ? error.message : String(error) }));
      return;
    }
    this.flush();
    const existing = this.storage.deck(deck.id);
    if (existing !== null && !confirm(t("editor.deck.replace.confirm", { title: existing.title }))) {
      deck = withFreshIds(deck);
    }
    this.storage.putDeck(deck);
    this.deckId = deck.id;
    this.go({ kind: "deck" });
  }
}
