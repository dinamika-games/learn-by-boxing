// The editor of the decks, for the mouse and the keyboard. On the left, the
// decks, the levels of the open deck and the cards of the open level, only to
// pick one; on the right, the form of the one thing picked: a deck, a level or
// a single card. Every change is saved at once (sanitized); the fields keep
// what was typed, and the preview shows what the game will show.
//
// The texts are those of the deck as written, or of one of its translations
// (picked above the form): then the fields show the texts as written as their
// placeholders, and what is left empty shows as written in the game.

import { deckFromFile, deckToHtml, deckToJson } from "../content/interchange";
import { CHOICES, inLanguage, levelProblems, newCard, newDeck, newLevel, newTranslation, withFreshIds, type CardTexts, type Choices, type Deck, type DeckTexts } from "../content/model";
import { escapeHtml, plainText, renderInto, safeImageUrl, sanitize, sanitizeChecked } from "../content/sanitize";
import { language, t, th, tn } from "../i18n";
import { MAX_EXTRA_SECONDS, typedExtraSeconds } from "../quiz/timing";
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

/** The name of a language, in the language of the game ("de" → "German"), else its code. */
function languageLabel(code: string): string {
  try {
    const ui = language() === "hbs" ? "sr-Latn" : language();
    return new Intl.DisplayNames([ui], { type: "language" }).of(code === "hbs" ? "sh" : code) ?? code;
  } catch {
    return code;
  }
}

const LANGUAGE_CODE = /^[a-z]{2,3}(-[a-z0-9]{1,8})*$/i;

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
  /** The translation whose texts the form edits, else null: the deck's own. */
  private editing: string | null = null;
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

  /** The texts of the translation being edited, else null (also when the deck no longer has it). */
  private get texts(): DeckTexts | null {
    const deck = this.deck;
    if (deck === null || this.editing === null || deck.translations[this.editing] === undefined) {
      this.editing = null;
      return null;
    }
    return deck.translations[this.editing];
  }

  /** The deck as the form shows it: in the language being edited. */
  private shownDeck(deck: Deck): Deck {
    return this.texts === null ? deck : inLanguage(deck, this.editing!);
  }

  /** The texts of a card in the translation being edited (made empty if it has none yet). */
  private cardTexts(texts: DeckTexts, id: string): CardTexts {
    return (texts.cards[id] ??= { prompt: "", answer: "", wrong: [] });
  }

  /** The bar above the form: whose texts it edits, the deck's own or a translation's, and the adding and removing of one. */
  private languageBar(deck: Deck): string {
    const own = deck.lang ? t("editor.lang.own", { lang: languageLabel(deck.lang) }) : t("editor.lang.own_unknown");
    const options = [
      `<option value="" ${this.editing === null ? "selected" : ""}>${escapeHtml(own)}</option>`,
      ...Object.keys(deck.translations).map(
        (code) => `<option value="${escapeHtml(code)}" ${this.editing === code ? "selected" : ""}>${escapeHtml(languageLabel(code))}</option>`,
      ),
      `<option value="+">${th("editor.lang.add")}</option>`,
    ].join("");
    return `
      <div class="ed-lang">
        <label>${th("editor.lang")} <select data-edit-lang>${options}</select></label>
        ${this.editing === null ? "" : `<button class="danger" data-action="remove-translation">${th("editor.lang.remove")}</button>`}
        ${Object.keys(deck.translations).length > 0 ? `<p class="ed-note">${th("editor.lang.note")}</p>` : ""}
      </div>`;
  }

  /** Add a translation, asking its language, and edit it. */
  private addTranslation(deck: Deck): void {
    if (!deck.lang) {
      alert(t("editor.lang.need_own"));
      return;
    }
    const answer = prompt(t("editor.lang.add.prompt"));
    if (answer === null) {
      return;
    }
    const code = answer.trim();
    const known = [deck.lang, ...Object.keys(deck.translations)].map((c) => c.toLowerCase());
    if (!LANGUAGE_CODE.test(code) || known.includes(code.toLowerCase())) {
      alert(t("editor.lang.add.invalid", { code }));
      return;
    }
    deck.translations[code] = newTranslation();
    this.editing = code;
    this.flush();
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
        <main class="ed-form">${deck === null ? `<p class="ed-empty">${th("editor.empty")}</p>` : this.languageBar(deck) + this.formHtml(deck)}</main>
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
      .map((stored) => {
        const current = stored.id === this.deckId;
        const deck = current ? this.shownDeck(stored) : stored;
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
        ${
          this.editing !== null
            ? ""
            : `<label class="short">${th("editor.deck.lang")} <small>${th("editor.optional")}</small> <input type="text" data-deck="lang" maxlength="35" placeholder="${th("editor.deck.lang.placeholder")}" /></label>
        <p class="ed-note">${th("editor.deck.lang.note_html")}</p>
        <label class="short">${th("editor.deck.extra_seconds")} <input type="number" data-deck="extraSeconds" min="0" max="${MAX_EXTRA_SECONDS}" step="any" inputmode="decimal" /></label>
        <p class="ed-note">${th("editor.deck.extra_seconds.note", { max: MAX_EXTRA_SECONDS })}</p>`
        }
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
    const texts = this.texts;
    // NOTE: A translation has as many wrong answers as it has, and at least a field for each of those as written.
    const wrongCount = texts === null ? card.wrong.length : Math.max(card.wrong.length, texts.cards[card.id]?.wrong.length ?? 0);
    return `
      <h2>${th("editor.card.heading", { n: v.card + 1, total: level.cards.length })} <small>· ${escapeHtml(this.shownDeck(deck).levels[v.level].title)}</small></h2>
      <label>${th("editor.card.prompt")} <small>${th("editor.card.prompt.hint")}</small> <textarea data-card="prompt" rows="2"></textarea></label>
      <div class="ed-picture">${th("editor.card.picture")} <button data-action="image-file">${th("editor.card.picture.file")}</button> <button data-action="image-url">${th("editor.card.picture.url")}</button></div>
      <label>${th("editor.card.answer")} <small>${th("editor.card.answer.hint")}</small> <input type="text" data-card="answer" /></label>
      <div class="ed-wrong">
        <div class="ed-label">${th("editor.card.wrong")} <small>${th("editor.card.wrong.hint")}</small></div>
        ${Array.from({ length: wrongCount }, (_, i) => this.wrongHtml(i)).join("")}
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
    const texts = this.texts;
    // NOTE: In a translation, the field holds the translated text, and shows the text as written as its placeholder.
    const set = (selector: string, own: string, translated?: string) => {
      const field = this.root.querySelector<HTMLInputElement | HTMLTextAreaElement>(selector);
      if (field === null) return;
      field.value = texts === null ? own : (translated ?? "");
      if (texts !== null) field.placeholder = plainText(own);
    };
    const v = this.view;
    if (v.kind === "deck") {
      set('[data-deck="title"]', deck.title, texts?.title);
      set('[data-deck="description"]', deck.description, texts?.description);
      set('[data-deck="lang"]', deck.lang);
      set('[data-deck="extraSeconds"]', String(deck.extraSeconds));
      return;
    }
    const level = deck.levels[v.level];
    if (v.kind === "level") {
      set('[data-level="title"]', level.title, texts?.levels[level.id]);
      this.root.querySelector<HTMLInputElement>('[data-level="review"]')!.checked = level.review;
      this.updateProblems();
      return;
    }
    const card = level.cards[v.card];
    const c = texts?.cards[card.id];
    set('[data-card="prompt"]', card.prompt, c?.prompt);
    set('[data-card="answer"]', card.answer, c?.answer);
    this.root.querySelectorAll<HTMLInputElement>("[data-wrong]").forEach((_, i) => set(`[data-wrong="${i}"]`, card.wrong[i] ?? "", c?.wrong[i]));
    this.updatePreview();
  }

  private updatePreview(): void {
    const box = this.root.querySelector(".ed-preview");
    if (box === null) {
      return;
    }
    const fields = [...this.root.querySelectorAll<HTMLInputElement | HTMLTextAreaElement>("[data-card], [data-wrong]")];
    const prompt = box.querySelector(".ed-preview-prompt")!;
    // NOTE: In a translation, what is left empty shows as written, as in the game (see inLanguage).
    const own = this.texts === null ? undefined : this.ownCard();
    const field = (selector: string) => this.root.querySelector<HTMLInputElement | HTMLTextAreaElement>(selector)!.value;
    const or = (translated: string, written: string | undefined) => (translated.trim() === "" && written !== undefined ? written : translated);
    renderInto(prompt, or(field('[data-card="prompt"]'), own?.prompt));
    const lang = this.editing ?? this.deck?.lang;
    if (lang) prompt.setAttribute("lang", lang);
    const typed = [...this.root.querySelectorAll<HTMLInputElement>("[data-wrong]")].map((f) => f.value).filter((w) => w.trim() !== "");
    const wrong = typed.length === 0 && own !== undefined ? own.wrong : typed;
    const answers = [
      { html: or(field('[data-card="answer"]'), own?.answer), right: true },
      ...wrong.map((html) => ({ html, right: false })),
    ]
      .filter(({ html }) => html.trim() !== "")
      .map(({ html, right }) => {
        const item = document.createElement("span");
        item.className = right ? "right" : "wrong";
        renderInto(item, html);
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

  /** The card the form edits, with its texts as written. */
  private ownCard() {
    const v = this.view;
    return v.kind === "card" ? this.deck?.levels[v.level]?.cards[v.card] : undefined;
  }

  private updateProblems(): void {
    const deck = this.deck;
    const list = this.root.querySelector(".ed-problems");
    if (deck === null || list === null || this.view.kind === "deck") {
      return;
    }
    list.replaceChildren(
      ...levelProblems(this.shownDeck(deck), this.view.level, plainText).map((p) => {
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
    const texts = this.texts;
    const or = (translated: string, own: string) => (translated.trim() === "" ? own : translated);
    if (target.dataset.deck === "extraSeconds") {
      deck.extraSeconds = typedExtraSeconds(target.value);
    } else if (target.dataset.deck !== undefined) {
      const key = target.dataset.deck as "title" | "description" | "lang";
      if (texts !== null && key !== "lang") {
        texts[key] = target.value;
      } else {
        deck[key] = key === "lang" ? target.value.trim() : target.value;
      }
      if (key === "title") this.updateNav(texts === null ? target.value : or(target.value, deck.title));
    } else if (target.dataset.level === "title" && v.kind === "level") {
      const level = deck.levels[v.level];
      if (texts !== null) {
        texts.levels[level.id] = target.value;
      } else {
        level.title = target.value;
      }
      this.updateNav(texts === null ? target.value : or(target.value, level.title));
    } else if (v.kind === "card" && (target.dataset.card !== undefined || target.dataset.wrong !== undefined)) {
      const card = deck.levels[v.level].cards[v.card];
      const edited = texts === null ? card : this.cardTexts(texts, card.id);
      if (target.dataset.card === "prompt") edited.prompt = sanitize(target.value);
      if (target.dataset.card === "answer") edited.answer = sanitize(target.value);
      edited.wrong = [...this.root.querySelectorAll<HTMLInputElement>("[data-wrong]")].map((f) => sanitize(f.value)).filter((w) => w.trim() !== "");
      this.updatePreview();
      this.updateNav(cardLabel(or(edited.prompt, card.prompt), or(edited.answer, card.answer)));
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
    if (deck !== null && target.dataset.editLang !== undefined) {
      this.flush();
      if (target.value === "+") {
        this.addTranslation(deck);
      } else {
        this.editing = target.value === "" ? null : target.value;
      }
      this.render();
      return;
    }
    if (deck !== null && target.dataset.deck === "extraSeconds") {
      // NOTE: Once typed, the field shows what is kept: within the bounds, and 0 if it was left empty.
      target.value = String(deck.extraSeconds);
      return;
    }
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
          if (button.dataset.deck !== this.deckId) this.editing = null;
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
        case "remove-translation":
          if (this.editing !== null && confirm(t("editor.lang.remove.confirm", { lang: languageLabel(this.editing) }))) {
            delete deck.translations[this.editing];
            this.editing = null;
            this.go(this.view);
          }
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
