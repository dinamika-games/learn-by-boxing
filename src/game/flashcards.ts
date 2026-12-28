// The flashcards of a deck, as in Anki, played with the punches: the prompt of
// a card shows and the player recalls its answer; any punch shows the answer,
// and then the player grades how well they knew it, with Anki's buttons. An
// uppercut: Good ("I knew it"); a hook: Hard ("I knew it, roughly"); a jab:
// Again ("I didn't know it"). The wrong answers of the cards play no part. The
// cards are scheduled as Anki schedules them (see quiz/review.ts).

import type { Deck } from "../content/model";
import { t, th, tn } from "../i18n";
import { escapeHtml, plainText, renderInto } from "../content/sanitize";
import { touchScreen, type Punch } from "../quiz/punches";
import { OPTIONS, countAnswer, doneFor, grade, nextCard, reviewCards, reviewCounts, type Grade } from "../quiz/review";
import type { DeckProgress, Session } from "../storage";
import { now, type Move } from "../vision/client";
import type { Arena } from "./arena";
import type { Sound } from "./audio";
import { HIT_REACTION, fitAnswers } from "./fight";

type Phase = "intro" | "ask" | "shown" | "graded" | "paused" | "empty" | "done";

/** The grade of a punch, once the answer shows: an uppercut is Good, a hook Hard, a jab Again. */
export function gradeOf(punch: string): Grade | null {
  if (punch.startsWith("uppercut")) return "good";
  if (punch.startsWith("hook")) return "hard";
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

const GRADED: Record<Grade, { text: string; kind: string }> = {
  good: { text: "flashcards.banner.good", kind: "good" },
  hard: { text: "flashcards.banner.hard", kind: "ok" },
  again: { text: "flashcards.banner.again", kind: "bad" },
};

/** How long a punch seen by the camera counts as the one which showed the answer, not as a grade (s). */
const AFTER_REVEAL = 0.6;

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
    return this.phase === "paused" || this.phase === "empty" || this.phase === "done";
  }

  start(): void {
    this.arena.player.resetPose();
    this.arena.opponent.resetPose();
    this.arena.setCamera("fight");
    this.hud.classList.add("visible");
    if (this.cards.length === 0) {
      this.phase = "empty";
      this.hud.querySelector(".pause h2")!.textContent = t("flashcards.empty");
      this.hud.querySelector(".pause .resume")!.remove();
      this.hud.querySelector(".pause")!.classList.add("visible");
      return;
    }
    this.announce(t("flashcards.title"), "round", 1100);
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
    // NOTE: A punch which the camera saw before the card (or its answer) showed is no answer to it.
    if (move.time < this.shownAt + (this.phase === "shown" ? AFTER_REVEAL : 0.3)) {
      return;
    }
    this.punch(move.name);
  }

  /** The first punch shows the answer, whichever it is; the second grades how well the player knew it. */
  private punch(name: string): void {
    const g = gradeOf(name);
    if (g === null) {
      return;
    }
    if (this.phase === "ask") {
      this.reveal(name as Punch);
    } else if (this.phase === "shown") {
      this.answer(g, name as Punch);
    }
  }

  private later(ms: number, f: () => void): void {
    this.timers.push(window.setTimeout(f, ms));
  }

  private key(e: KeyboardEvent): void {
    if (e.code === "Escape") {
      e.preventDefault();
      if (this.phase === "done") {
        this.onLeave(this.answered, this.known);
        return;
      }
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
    this.card = nextCard(this.cards, this.progress.review, this.progress.reviewDay, at, this.answered);
    const flash = this.hud.querySelector<HTMLElement>(".flash")!;
    if (this.card === null) {
      this.done();
      return;
    }
    flash.classList.remove("done");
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
    flash.classList.remove("shown", "graded", "good", "hard", "again");
    this.hud.querySelector(".flash-answer .answer")!.replaceChildren();
    const state = this.progress.review[this.card.id];
    this.hud.querySelector(".flash-status")!.textContent = t(state === undefined ? "flashcards.status.new" : state.queue === "review" ? "flashcards.status.review" : state.queue === "relearning" ? "flashcards.status.relearning" : "flashcards.status.learning");
    this.updateCounts();
  }

  /** Nothing left for now: as Anki, "congratulations"; a learning card due later comes when it is due. */
  private done(): void {
    this.phase = "done";
    const flash = this.hud.querySelector<HTMLElement>(".flash")!;
    flash.classList.remove("shown", "graded", "good", "hard", "again");
    flash.classList.add("done");
    const now = Date.now();
    const why = doneFor(this.cards, this.progress.review, this.progress.reviewDay, now);
    const lines = [t("flashcards.done.finished")];
    if (why.nextLearning !== null) {
      const minutes = Math.max(1, Math.ceil((why.nextLearning - now) / 60_000));
      lines.push(tn("flashcards.done.learning_due", minutes));
      this.later(Math.min(Math.max(1000, why.nextLearning - now - 20 * 60_000 + 500), 60_000), () => {
        if (this.phase === "done") this.ask();
      });
    }
    if (why.freshLater > 0) {
      lines.push(t("flashcards.done.new_later", { today: OPTIONS.newPerDay, later: why.freshLater }));
    }
    const box = this.hud.querySelector(".flash-done p")!;
    box.replaceChildren(...lines.map((l) => Object.assign(document.createElement("span"), { textContent: l })));
    this.updateCounts();
  }

  /** Show the answer and the grades; the punch lands lightly, it grades nothing. */
  private reveal(punch: Punch): void {
    const flash = this.hud.querySelector<HTMLElement>(".flash")!;
    renderInto(this.hud.querySelector(".flash-answer .answer")!, this.card!.answer);
    this.phase = "shown";
    this.shownAt = now();
    fitAnswers(this.hud);
    flash.classList.add("shown");
    this.sound.whoosh();
    this.arena.player.play(punch, () => {
      this.arena.impact(this.arena.opponent.headWorld(), 0x9fb3ff, 0.6);
      this.sound.punch(false);
      this.arena.opponent.play(HIT_REACTION[punch]);
    });
  }

  private answer(g: Grade, punch: Punch): void {
    const card = this.card!;
    const at = Date.now();
    const before = this.progress.review[card.id];
    this.progress.review[card.id] = grade(before, g, at, card.id);
    this.progress.reviewDay = countAnswer(this.progress.reviewDay, before, at);
    this.answered++;
    this.known += g === "again" ? 0 : 1;
    this.session.totals.punches++;
    this.save();
    this.updateCounts();

    const flash = this.hud.querySelector<HTMLElement>(".flash")!;
    flash.classList.remove("shown");
    flash.classList.add("graded", g);
    this.phase = "graded";
    this.sound.whoosh();
    this.arena.player.play(punch, () => {
      this.arena.impact(this.arena.opponent.headWorld(), g === "good" ? 0xffd23f : g === "hard" ? 0xff9800 : 0x9fb3ff, g === "good" ? 1.2 : 0.8);
      this.arena.opponent.hitFlash();
      this.sound.punch(g === "good");
      this.arena.opponent.play(HIT_REACTION[punch]);
    });
    if (g !== "again") {
      this.sound.right();
    }
    this.announce(t(GRADED[g].text), GRADED[g].kind, 900);
    this.later(1500, () => this.ask());
  }

  private updateCounts(): void {
    const c = reviewCounts(this.cards, this.progress.review, this.progress.reviewDay, Date.now());
    this.hud.querySelector(".flash-counts")!.innerHTML =
      `<span class="fresh">${th("flashcards.new", { count: c.fresh })}</span><span class="due">${th("flashcards.learning", { count: c.learning })}</span><span class="later">${th("flashcards.to_review", { count: c.review })}</span>` +
      (this.answered > 0 ? `<span class="round">${th("flashcards.known_now", { known: this.known, answered: this.answered })}</span>` : "");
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
      ["again", "jab", th("flashcards.grade.again"), th("flashcards.grade.again_meaning"), keys ? "A / D · 1" : th("flashcards.either_hand")],
      ["hard", "hook", th("flashcards.grade.hard"), th("flashcards.grade.hard_meaning"), keys ? "Q / E · 2" : th("flashcards.either_hand")],
      ["good", "upper", th("flashcards.grade.good"), th("flashcards.grade.good_meaning"), keys ? "Z / C · 3" : th("flashcards.either_hand")],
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
        <div class="where">${escapeHtml(this.session.name)} · ${escapeHtml(this.deck.title)} · ${th("flashcards.title")}</div>
        <div class="flash-counts"></div>
      </div>
      <div class="banners"></div>
      <div class="flash">
        <div class="flash-status"></div>
        <div class="prompt"${this.deck.lang ? ` lang="${escapeHtml(this.deck.lang)}"` : ""}></div>
        <div class="flash-answer"><div class="answer"></div></div>
        <div class="flash-grades">${buttons}</div>
        <div class="flash-done panel"><h2>${th("flashcards.done.title")}</h2><p></p><button class="leave">${th("common.back")}</button></div>
        <div class="flash-next">${keys ? (touchScreen() ? th("flashcards.reveal_touch") : th("flashcards.reveal_keys")) : th("flashcards.reveal_camera")}</div>
      </div>
      <button class="pause-button" title="${th("fight.pause")}" aria-label="${th("fight.pause")}">❚❚</button>
      <div class="pause"><div class="panel"><h2>${th("fight.paused")}</h2><button class="resume">${th("fight.resume")}</button><button class="leave">${th("flashcards.leave")}</button></div></div>
    `;
    const punchOf: Record<Grade, Punch> = { again: "straight_right", hard: "hook_left", good: "uppercut_right" };
    this.hud.querySelectorAll<HTMLButtonElement>(".grade").forEach((button) => {
      button.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        this.sound.unlock();
        this.punch(punchOf[button.dataset.grade as Grade]);
      });
    });
    this.hud.querySelector(".flash")!.addEventListener("pointerdown", (e) => {
      // NOTE: Before the answer shows (and the grades with it), a tap anywhere shows it.
      if (this.phase === "ask" && !(e.target as HTMLElement).closest(".grade")) {
        this.sound.unlock();
        this.reveal("straight_right");
      }
    });
    this.hud.querySelector(".resume")!.addEventListener("click", () => this.togglePause());
    // NOTE: Without a keyboard (a phone, a tablet), there is no Escape: the button pauses.
    this.hud.querySelector(".pause-button")!.addEventListener("click", () => this.togglePause());
    this.hud.querySelectorAll(".leave").forEach((b) => b.addEventListener("click", () => this.onLeave(this.answered, this.known)));
  }
}
