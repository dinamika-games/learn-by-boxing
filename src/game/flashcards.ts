// The flashcards of a deck, as in Anki, played with the punches: the prompt of
// a card shows, the player recalls its answer and says how well they knew it.
// An uppercut: "I knew it well"; a hook: "I knew it, roughly"; a jab: "show me
// the answer" (they did not know it; any punch then goes on). The wrong answers
// of the cards play no part. What the player knows is kept per card (see
// quiz/review.ts), so the cards they do not know come back the most.

import type { Deck } from "../content/model";
import { escapeHtml, plainText, renderInto } from "../content/sanitize";
import type { Punch } from "../quiz/punches";
import { grade, nextCard, reviewCards, reviewCounts, type Grade } from "../quiz/review";
import type { DeckProgress, Session } from "../storage";
import { now, type Move } from "../vision/client";
import type { Arena } from "./arena";
import type { Sound } from "./audio";
import { HIT_REACTION } from "./fight";

type Phase = "intro" | "ask" | "shown" | "graded" | "paused" | "empty";

/** The grade of a punch: an uppercut is "good", a hook "ok", a jab "show the answer" (again). */
export function gradeOf(punch: string): Grade | null {
  if (punch.startsWith("uppercut")) return "good";
  if (punch.startsWith("hook")) return "ok";
  if (punch.startsWith("straight")) return "again";
  return null;
}

/** The keys: the rows of a level of six answers (Q/E the hooks, A/D the jabs, Z/C the uppercuts), and 1–3. */
const KEYS: Record<string, Punch> = {
  KeyQ: "hook_left",
  KeyE: "hook_right",
  KeyA: "straight_left",
  KeyD: "straight_right",
  KeyZ: "uppercut_left",
  KeyC: "uppercut_right",
  Digit1: "straight_left",
  Digit2: "hook_left",
  Digit3: "uppercut_left",
  Numpad1: "straight_left",
  Numpad2: "hook_left",
  Numpad3: "uppercut_left",
  Space: "straight_right",
};

const GRADED: Record<Exclude<Grade, "again">, { text: string; kind: string }> = {
  good: { text: "KNEW IT!", kind: "good" },
  ok: { text: "ROUGHLY", kind: "ok" },
};

export class Flashcards {
  private phase: Phase = "intro";
  private pausedFrom: Phase = "ask";
  private readonly cards;
  private card: ReturnType<typeof nextCard> = null;
  private shownAt = 0;
  private timers: number[] = [];
  private readonly hud: HTMLElement;
  private readonly onKey = (e: KeyboardEvent) => this.key(e);
  /** How many cards were answered in this round, and how many known. */
  private answered = 0;
  private known = 0;

  constructor(
    private readonly arena: Arena,
    private readonly sound: Sound,
    private readonly session: Session,
    private readonly progress: DeckProgress,
    private readonly deck: Deck,
    private readonly save: () => void,
    private readonly onLeave: (answered: number, known: number) => void,
  ) {
    this.cards = reviewCards(deck);
    this.hud = document.getElementById("hud")!;
    this.buildHud();
    window.addEventListener("keydown", this.onKey);
  }

  /** Whether the pause dialog is open (then the player points at its buttons). */
  get paused(): boolean {
    return this.phase === "paused" || this.phase === "empty";
  }

  start(): void {
    this.arena.player.resetPose();
    this.arena.opponent.resetPose();
    this.arena.setCamera("fight");
    this.hud.classList.add("visible");
    if (this.cards.length === 0) {
      this.phase = "empty";
      this.hud.querySelector(".pause h2")!.textContent = "NO CARDS YET";
      this.hud.querySelector(".pause .resume")!.remove();
      this.hud.querySelector(".pause")!.classList.add("visible");
      return;
    }
    this.announce("FLASHCARDS", "round", 1100);
    this.later(1200, () => this.ask());
  }

  dispose(): void {
    this.timers.forEach((t) => clearTimeout(t));
    this.timers = [];
    window.removeEventListener("keydown", this.onKey);
    this.hud.classList.remove("visible", "flash-mode");
    this.hud.replaceChildren();
  }

  update(): void {}

  /** A move from the camera. */
  move(move: Move): void {
    // NOTE: A punch which the camera saw before the card showed is no answer to it.
    if (move.time < this.shownAt + 0.3) {
      return;
    }
    this.punch(move.name);
  }

  private punch(name: string): void {
    const g = gradeOf(name);
    if (g === null) {
      return;
    }
    if (this.phase === "ask") {
      this.answer(g, name as Punch);
    } else if (this.phase === "shown") {
      this.ask();
    }
  }

  private later(ms: number, f: () => void): void {
    this.timers.push(window.setTimeout(f, ms));
  }

  private key(e: KeyboardEvent): void {
    if (e.code === "Escape") {
      e.preventDefault();
      this.togglePause();
      return;
    }
    if (e.code === "KeyM") {
      this.sound.toggleMute();
      return;
    }
    const punch = KEYS[e.code];
    if (punch !== undefined && (this.phase === "ask" || this.phase === "shown")) {
      e.preventDefault();
      this.punch(punch);
    }
  }

  private togglePause(): void {
    const pause = this.hud.querySelector<HTMLElement>(".pause")!;
    if (this.phase === "paused") {
      pause.classList.remove("visible");
      this.phase = this.pausedFrom;
      this.shownAt = now();
    } else if (this.phase === "ask" || this.phase === "shown") {
      this.pausedFrom = this.phase;
      this.phase = "paused";
      pause.classList.add("visible");
    }
  }

  private ask(): void {
    const at = Date.now();
    this.card = nextCard(this.cards, this.progress.review, at, this.card?.id ?? null);
    if (this.card === null) {
      return;
    }
    this.phase = "ask";
    this.shownAt = now();
    const prompt = this.hud.querySelector<HTMLElement>(".prompt")!;
    renderInto(prompt, this.card.prompt);
    const length = [...plainText(this.card.prompt)].length;
    prompt.classList.toggle("long", length > 1);
    prompt.classList.toggle("very-long", length > 24);
    prompt.classList.toggle("has-image", prompt.querySelector("img") !== null);
    prompt.style.setProperty("--chars", String(Math.max(1, Math.min(length, 24))));
    prompt.classList.remove("pop");
    void prompt.offsetWidth;
    prompt.classList.add("pop");
    const flash = this.hud.querySelector<HTMLElement>(".flash")!;
    flash.classList.remove("shown", "graded", "good", "ok", "again");
    this.hud.querySelector(".flash-answer .answer")!.replaceChildren();
    const state = this.progress.review[this.card.id];
    this.hud.querySelector(".flash-status")!.textContent = state === undefined ? "NEW CARD" : state.lapses > 0 && state.interval <= 60_000 ? "AGAIN" : "REVIEW";
    this.updateCounts();
  }

  private answer(g: Grade, punch: Punch): void {
    const card = this.card!;
    this.progress.review[card.id] = grade(this.progress.review[card.id], g, Date.now());
    this.answered++;
    this.known += g === "again" ? 0 : 1;
    this.session.totals.punches++;
    this.save();
    this.updateCounts();

    const flash = this.hud.querySelector<HTMLElement>(".flash")!;
    renderInto(this.hud.querySelector(".flash-answer .answer")!, card.answer);
    flash.classList.add(g);
    this.sound.whoosh();
    this.arena.player.play(punch, () => {
      this.arena.impact(this.arena.opponent.headWorld(), g === "good" ? 0xffd23f : g === "ok" ? 0xff9800 : 0x9fb3ff, g === "good" ? 1.2 : 0.8);
      this.arena.opponent.hitFlash();
      this.sound.punch(g === "good");
      this.arena.opponent.play(HIT_REACTION[punch]);
    });
    if (g === "again") {
      // NOTE: The answer stays until the next punch: the player reads it, and goes on when they have it.
      this.phase = "shown";
      this.shownAt = now();
      flash.classList.add("shown");
      return;
    }
    this.phase = "graded";
    flash.classList.add("graded");
    this.sound.right();
    this.announce(GRADED[g].text, GRADED[g].kind, 900);
    this.later(1500, () => this.ask());
  }

  private updateCounts(): void {
    const c = reviewCounts(this.cards, this.progress.review, Date.now());
    this.hud.querySelector(".flash-counts")!.innerHTML =
      `<span class="due">${c.due} due</span><span class="fresh">${c.fresh} new</span><span class="later">${c.later} learned</span>` +
      (this.answered > 0 ? `<span class="round">${this.known}/${this.answered} known now</span>` : "");
  }

  private announce(text: string, kind: string, ms: number): void {
    const banner = document.createElement("div");
    banner.className = `banner ${kind}`;
    banner.textContent = text;
    banner.style.setProperty("--ms", `${ms}ms`);
    this.hud.querySelector(".banners")!.appendChild(banner);
    window.setTimeout(() => banner.remove(), ms + 50);
  }

  private buildHud(): void {
    const keys = this.session.input === "keys";
    const grades: [Grade, string, string, string, string][] = [
      ["again", "jab", "JAB", "Show me the answer", keys ? "A / D · 1" : "left or right"],
      ["ok", "hook", "HOOK", "I knew it, roughly", keys ? "Q / E · 2" : "left or right"],
      ["good", "upper", "UPPERCUT", "I knew it well", keys ? "Z / C · 3" : "left or right"],
    ];
    const buttons = grades
      .map(
        ([g, glove, punch, meaning, how]) => `
        <button class="grade ${g}" data-grade="${g}">
          <span class="glove l ${glove}"></span>
          <span class="punch">${punch}</span>
          <span class="meaning">${meaning}</span>
          <span class="keyhint">${how}</span>
        </button>`,
      )
      .join("");
    // NOTE: Only our own markup goes through innerHTML; the names are escaped, the cards are rendered as nodes in ask().
    this.hud.classList.add("flash-mode");
    this.hud.innerHTML = `
      <div class="flash-top">
        <div class="where">${escapeHtml(this.session.name)} · ${escapeHtml(this.deck.title)} · FLASHCARDS</div>
        <div class="flash-counts"></div>
      </div>
      <div class="banners"></div>
      <div class="flash">
        <div class="flash-status"></div>
        <div class="prompt"${this.deck.lang ? ` lang="${escapeHtml(this.deck.lang)}"` : ""}></div>
        <div class="flash-answer"><div class="answer"></div></div>
        <div class="flash-grades">${buttons}</div>
        <div class="flash-next">${keys ? "Any key of a punch (or Space): the next card" : "Any punch: the next card"}</div>
      </div>
      <div class="pause"><div class="panel"><h2>PAUSED</h2><button class="resume">Resume</button><button class="leave">Leave the flashcards</button></div></div>
    `;
    const punchOf: Record<Grade, Punch> = { again: "straight_right", ok: "hook_left", good: "uppercut_right" };
    this.hud.querySelectorAll<HTMLButtonElement>(".grade").forEach((button) => {
      button.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        this.sound.unlock();
        this.punch(punchOf[button.dataset.grade as Grade]);
      });
    });
    this.hud.querySelector(".flash")!.addEventListener("pointerdown", (e) => {
      // NOTE: With the answer shown, a tap anywhere goes on.
      if (this.phase === "shown" && !(e.target as HTMLElement).closest(".grade")) {
        this.ask();
      }
    });
    this.hud.querySelector(".resume")!.addEventListener("click", () => this.togglePause());
    this.hud.querySelector(".leave")!.addEventListener("click", () => this.onLeave(this.answered, this.known));
  }
}
