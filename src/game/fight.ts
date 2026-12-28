// One fight: a level against its opponent. Every question shows the prompt of
// a card and its answers, one per punch (2, 4 or 6 of them); the right punch
// in time lands on the opponent, a wrong one or none and the opponent lands
// one on you. The time to answer adapts to you (see quiz/timing.ts).

import { hasOneLevel, poolCards, type Deck, type Level } from "../content/model";
import { escapeHtml, plainText, renderInto } from "../content/sanitize";
import { t, th } from "../i18n";
import { PUNCHES, keyLabelOf, keyMap, punchLabel, punchesOf, rowsOf, type Punch } from "../quiz/punches";
import { Quiz, recordAnswer, type Question } from "../quiz/quiz";
import { adaptTiming } from "../quiz/timing";
import type { DeckProgress, Session } from "../storage";
import { now, type Move } from "../vision/client";
import type { Arena } from "./arena";
import type { Sound } from "./audio";
import type { Opponent } from "./characters";

export interface FightResult {
  won: boolean;
  stars: number;
  hits: number;
  misses: number;
  bestCombo: number;
  answered: number;
}

type Phase = "intro" | "question" | "resolving" | "over" | "paused";

export const HIT_REACTION: Record<Punch, "hit_hook_left" | "hit_hook_right" | "hit_uppercut" | "hit_straight"> = {
  // NOTE: A left hook lands on the right side of the face of the other.
  hook_left: "hit_hook_right",
  hook_right: "hit_hook_left",
  uppercut_left: "hit_uppercut",
  uppercut_right: "hit_uppercut",
  straight_left: "hit_straight",
  straight_right: "hit_straight",
};

/** What a punch of the computer's boxer takes from the health of the player's. */
export const COUNTER_DAMAGE = 0.2;

/** The screen flashes red: the player's boxer took a punch. */
export function flashHurt(): void {
  document.body.classList.remove("hurt");
  void document.body.offsetWidth;
  document.body.classList.add("hurt");
}

/** The two touch gloves before the fight, in greeting, with a soft tap as they meet. */
export function greet(arena: Arena, sound: Sound): void {
  arena.player.play("touch", () => sound.touch());
  arena.opponent.play("touch");
}

/** The punches of the level, said in words, for the hint on another punch ("Hooks and uppercuts only!"). */
const ONLY: Record<number, string> = { 2: "fight.only.2", 4: "fight.only.4", 6: "fight.only.6" };

export class Fight {
  private phase: Phase = "intro";

  /** Whether the pause dialog is open (then the player points at its buttons). */
  get paused(): boolean {
    return this.phase === "paused";
  }
  private quiz: Quiz;
  private question: Question | null = null;
  private shownAt = 0;
  private deadline = 0;
  private hitsNeeded: number;
  private opponentHealth = 1;
  private playerHealth = 1;
  private combo = 0;
  private result: FightResult = { won: false, stars: 0, hits: 0, misses: 0, bestCombo: 0, answered: 0 };
  private timers: number[] = [];
  private lastTick = 0;
  private readonly hud: HTMLElement;
  private readonly onKey = (e: KeyboardEvent) => this.key(e);
  private pausedAt = 0;
  private readonly level: Level;
  private readonly punches: readonly Punch[];
  private readonly keys: Record<string, number>;

  constructor(
    private readonly arena: Arena,
    private readonly sound: Sound,
    private readonly session: Session,
    private readonly progress: DeckProgress,
    private readonly deck: Deck,
    private readonly levelIndex: number,
    private readonly opponent: Opponent,
    private readonly save: () => void,
    private readonly onOver: (result: FightResult) => void,
    private readonly onLeave: () => void,
  ) {
    this.level = deck.levels[levelIndex];
    const pool = poolCards(deck, levelIndex);
    this.quiz = new Quiz(pool, progress.stats, this.level.choices);
    this.punches = punchesOf(this.level.choices);
    this.keys = keyMap(this.level.choices);
    const own = pool.filter((p) => p.own).length;
    this.hitsNeeded = Math.round(Math.min(12, Math.max(6, 4 + own / 2.5)));
    this.hud = document.getElementById("hud")!;
    this.buildHud();
    window.addEventListener("keydown", this.onKey);
  }

  get mode() {
    return this.session.input;
  }

  start(): void {
    this.arena.player.resetPose();
    this.arena.opponent.resetPose();
    this.arena.setCamera("intro");
    this.hud.classList.add("visible");
    this.updateBars();
    this.announce(hasOneLevel(this.deck) ? t("fight.ready") : t("fight.level", { n: this.levelIndex + 1 }), "round", 1300);
    // NOTE: First the two touch gloves, in greeting (scripted: the player does nothing).
    this.later(250, () => greet(this.arena, this.sound));
    this.later(1700, () => {
      this.sound.bell(1);
      this.announce(t("fight.fight"), "fight", 900);
      this.arena.setCamera("fight");
    });
    this.later(2600, () => this.ask());
  }

  /** Stop everything (leaving the fight). */
  dispose(): void {
    this.timers.forEach((t) => clearTimeout(t));
    this.timers = [];
    window.removeEventListener("keydown", this.onKey);
    this.hud.classList.remove("visible");
    this.hud.replaceChildren();
  }

  /** A move from the camera. */
  move(move: Move): void {
    if (this.phase !== "question") {
      return;
    }
    // NOTE: A punch which the camera saw before the question showed is no answer to it.
    if (move.time < this.shownAt + 0.15) {
      return;
    }
    const slot = this.punches.indexOf(move.name as Punch);
    if (slot < 0) {
      if ((PUNCHES as readonly string[]).includes(move.name)) {
        this.flashHint(t(ONLY[this.level.choices]));
      }
      return;
    }
    this.answer(slot);
  }

  update(): void {
    if (this.phase !== "question" || this.question === null) {
      return;
    }
    const left = this.deadline - now();
    const limit = this.deadline - this.shownAt;
    const fraction = Math.max(0, left / limit);
    const clock = this.hud.querySelector<HTMLElement>(".clock")!;
    clock.style.setProperty("--fraction", fraction.toFixed(3));
    clock.querySelector(".seconds")!.textContent = Math.max(0, left).toFixed(1);
    clock.classList.toggle("hurry", fraction < 0.3);
    if (left < 2 && Math.ceil(left) !== this.lastTick && left > 0) {
      this.lastTick = Math.ceil(left);
      this.sound.tick();
    }
    if (left <= 0) {
      this.resolve(null);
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
    const slot = this.keys[e.code];
    if (slot !== undefined && this.phase === "question") {
      e.preventDefault();
      this.answer(slot);
    }
  }

  private togglePause(): void {
    const pause = this.hud.querySelector<HTMLElement>(".pause")!;
    if (this.phase === "paused") {
      pause.classList.remove("visible");
      this.phase = "question";
      const pausedFor = now() - this.pausedAt;
      this.deadline += pausedFor;
      this.shownAt += pausedFor;
    } else if (this.phase === "question") {
      this.phase = "paused";
      this.pausedAt = now();
      pause.classList.add("visible");
    }
  }

  private ask(): void {
    if (this.phase === "over") {
      return;
    }
    this.question = this.quiz.next();
    this.phase = "question";
    this.shownAt = now();
    this.deadline = this.shownAt + this.progress.timing[this.mode].limit + this.deck.extraSeconds;
    this.lastTick = -1;
    renderQuestion(this.hud, this.question);
    this.hud.querySelector(".options")!.classList.add("live");
  }

  private answer(slot: number): void {
    if (this.phase !== "question") {
      return;
    }
    this.resolve(slot);
  }

  private resolve(slot: number | null): void {
    const q = this.question!;
    this.phase = "resolving";
    this.hud.querySelector(".options")!.classList.remove("live");
    const seconds = now() - this.shownAt;
    const right = slot === q.answer;
    const timing = this.progress.timing[this.mode];
    this.progress.timing[this.mode] = adaptTiming(timing, this.mode, right, slot === null ? null : seconds);
    recordAnswer(this.progress.stats, q.card.id, right);
    this.result.answered++;
    this.session.totals.punches += slot === null ? 0 : 1;

    this.hud.querySelectorAll<HTMLElement>(".option").forEach((el) => {
      const i = Number(el.dataset.slot);
      if (i === q.answer) {
        el.classList.add("right");
      } else if (i === slot) {
        el.classList.add("wrong");
      } else {
        el.classList.add("dim");
      }
    });

    if (right) {
      // NOTE: Without the extra seconds of the deck, else every punch of a quick player would be critical.
      this.landPunch(this.punches[slot!], seconds / timing.limit);
    } else {
      this.takePunch(slot === null ? t("fight.too_slow") : t("fight.miss"), q);
    }
    this.save();
  }

  private landPunch(punch: Punch, speed: number): void {
    const critical = speed < 0.35;
    this.combo++;
    this.result.hits++;
    this.result.bestCombo = Math.max(this.result.bestCombo, this.combo);
    this.session.totals.hits++;
    this.sound.right();
    this.sound.whoosh();
    const damage = (1 / this.hitsNeeded) * (critical ? 1.5 : 1) * (1 + Math.min(0.3, (this.combo - 1) * 0.1));
    this.arena.player.play(punch, () => {
      this.opponentHealth = Math.max(0, this.opponentHealth - damage);
      this.updateBars();
      const at = this.arena.opponent.headWorld();
      this.arena.impact(at, critical ? 0xff6a00 : 0xffd23f, critical ? 1.5 : 1);
      this.arena.opponent.hitFlash();
      this.sound.punch(critical);
      if (this.opponentHealth <= 0) {
        this.finish(true);
        return;
      }
      this.arena.opponent.play(HIT_REACTION[punch]);
      if (critical) {
        this.announce(t("fight.critical"), "critical", 700);
      } else if (this.combo >= 2) {
        this.announce(t("fight.combo", { n: this.combo }), "combo", 700);
      }
    });
    this.later(1100, () => this.ask());
  }

  private takePunch(text: string, q: Question): void {
    this.combo = 0;
    this.result.misses++;
    this.sound.wrong();
    this.announce(text, "miss", 900);
    this.teach(q);
    const counter = PUNCHES[Math.floor(Math.random() * PUNCHES.length)];
    this.later(250, () => {
      this.sound.whoosh();
      this.arena.opponent.play(counter, () => {
        this.playerHealth = Math.max(0, this.playerHealth - COUNTER_DAMAGE);
        this.updateBars();
        this.arena.impact(this.arena.player.headWorld(), 0xff2244, 1.1);
        this.arena.player.hitFlash();
        this.sound.punch(true);
        flashHurt();
        if (this.playerHealth <= 0.001) {
          this.finish(false);
          return;
        }
        this.arena.player.play(HIT_REACTION[counter]);
      });
    });
    // NOTE: A moment longer, to read the right answer.
    this.later(2400, () => this.ask());
  }

  /** The end of the fight: no knockout; the referee raises the hand of the winner. */
  private finish(won: boolean): void {
    this.phase = "over";
    this.timers.forEach((t) => clearTimeout(t));
    this.timers = [];
    const winner = won ? this.arena.player : this.arena.opponent;
    // NOTE: Out of the way of the referee and the two.
    this.hud.querySelector(".options")!.classList.add("gone");
    this.sound.bell(3);
    this.sound.cheer(won ? 1.5 : 0.6);
    // NOTE: The referee raises the hand of the winner (see Arena.ceremony()).
    this.later(350, () => this.arena.ceremony(winner));
    this.announce(won ? t("fight.win") : t("fight.lose"), won ? "win" : "lose", 2600);
    this.result.won = won;
    this.result.stars = !won ? 0 : this.result.misses === 0 ? 3 : this.result.misses <= 2 ? 2 : 1;
    // NOTE: Time to see the referee raise the hand of the winner.
    this.later(4800, () => {
      if (won) {
        this.sound.fanfare();
      }
      this.onOver(this.result);
    });
  }

  private announce(text: string, kind: string, ms: number): void {
    announce(this.hud, text, kind, ms);
  }

  private flashHint(text: string): void {
    flashHint(this.hud, text);
  }

  private teach(q: Question): void {
    teach(this.hud, q);
  }

  private updateBars(): void {
    setBar(this.hud, ".bar.player", this.playerHealth);
    setBar(this.hud, ".bar.opponent", this.opponentHealth);
  }

  private buildHud(): void {
    const choices = this.level.choices;
    const options = optionsMarkup(choices, (slot) => keyLabelOf(choices, slot));
    // NOTE: Only our own markup goes through innerHTML; the names are escaped, the cards are rendered as nodes in ask().
    this.hud.innerHTML = `
      <div class="top">
        <div class="fighter left">
          <div class="name">${escapeHtml(this.session.boxers[0].name)}</div>
          <div class="bar player"><div class="trail"></div><div class="fill"></div></div>
        </div>
        <div class="clock"><svg viewBox="0 0 100 100"><circle class="track" cx="50" cy="50" r="44"/><circle class="arc" cx="50" cy="50" r="44"/></svg><span class="seconds"></span></div>
        <div class="fighter right">
          <div class="name">${escapeHtml(this.opponent.looks.name)} <small>“${escapeHtml(this.opponent.title)}”</small></div>
          <div class="bar opponent"><div class="trail"></div><div class="fill"></div></div>
        </div>
      </div>
      <div class="hint"></div>
      <div class="banners"></div>
      <div class="options c${choices} ${this.mode}">
        <div class="prompt-wrap"><div class="prompt"${this.deck.lang ? ` lang="${escapeHtml(this.deck.lang)}"` : ""}></div><div class="where">${escapeHtml(whereOf(this.deck, this.levelIndex))}</div></div>
        ${options}
      </div>
      <button class="pause-button" title="${th("fight.pause")}" aria-label="${th("fight.pause")}">❚❚</button>
      <div class="pause"><div class="panel"><h2>${th("fight.paused")}</h2><button class="resume">${th("fight.resume")}</button><button class="leave">${th("fight.leave")}</button></div></div>
    `;
    this.hud.querySelectorAll<HTMLButtonElement>(".option").forEach((button) => {
      button.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        this.sound.unlock();
        this.answer(Number(button.dataset.slot));
      });
    });
    this.hud.querySelector(".resume")!.addEventListener("click", () => this.togglePause());
    // NOTE: Without a keyboard (a phone, a tablet), there is no Escape: the button pauses.
    this.hud.querySelector(".pause-button")!.addEventListener("click", () => this.togglePause());
    this.hud.querySelector(".leave")!.addEventListener("click", () => this.onLeave());
  }
}

// ---------------------------------------------------------------- the parts of the HUD, shared with the duel

/** What is played, under the question: the deck, and the level unless it is the only one. */
export function whereOf(deck: Deck, levelIndex: number): string {
  return hasOneLevel(deck) ? deck.title : `${deck.title} · ${t("fight.level", { n: levelIndex + 1 })}`;
}

/** The buttons of the answers, one per punch, where the punches go (see rowsOf); `keys` gives the hint of a slot's key. */
export function optionsMarkup(choices: Level["choices"], keys: (slot: number) => string): string {
  return rowsOf(choices)
    .flat()
    .map((slot) => {
      const p = PUNCHES[slot];
      const kind = p.startsWith("hook") ? "hook" : p.startsWith("uppercut") ? "upper" : "jab";
      return `
      <button class="option ${p}" data-slot="${slot}">
        <span class="glove ${p.endsWith("left") ? "l" : "r"} ${kind}"></span>
        <span class="punch">${escapeHtml(punchLabel(p))}</span>
        <span class="answer"></span>
        <span class="keyhint">${escapeHtml(keys(slot))}</span>
      </button>`;
    })
    .join("");
}

/** Show the prompt of a question and its answers, each on its punch, and let them be picked. */
export function renderQuestion(hud: HTMLElement, question: Question): void {
  const card = hud.querySelector<HTMLElement>(".prompt")!;
  renderInto(card, question.card.prompt);
  const length = [...plainText(question.card.prompt)].length;
  card.classList.toggle("long", length > 1);
  card.classList.toggle("very-long", length > 24);
  card.classList.toggle("has-image", card.querySelector("img") !== null);
  card.style.setProperty("--chars", String(Math.max(1, Math.min(length, 24))));
  card.classList.remove("pop");
  void card.offsetWidth;
  card.classList.add("pop");
  // NOTE: All the answers in the size of the longest (the smallest), so that the size gives none of them away.
  const n = Math.max(1, ...question.options.map((option) => (option === null ? 1 : [...plainText(option)].length)));
  hud.querySelectorAll<HTMLElement>(".option").forEach((el) => {
    const slot = Number(el.dataset.slot);
    const option = question.options[slot];
    el.classList.remove("right", "wrong", "dim");
    el.classList.toggle("empty", option === null);
    const answer = el.querySelector<HTMLElement>(".answer")!;
    renderInto(answer, option ?? "—");
    answer.classList.toggle("medium", n > 6);
    answer.classList.toggle("long", n > 14);
    answer.classList.toggle("very-long", n > 40);
  });
  const options = hud.querySelector<HTMLElement>(".options")!;
  options.classList.toggle("wordy", n > 6);
  options.classList.add("live");
  fitAnswers(hud);
}

/** The largest scale of a text at which it fits, from 1 down to `least` in even steps; null if it fits at none. */
export function fitScale(fits: (scale: number) => boolean, least = 0.5, step = 0.05): number | null {
  for (let i = 0; 1 - i * step >= least - 1e-9; i++) {
    const scale = Number((1 - i * step).toFixed(3));
    if (fits(scale)) {
      return scale;
    }
  }
  return null;
}

/**
 * Shrink the answers on the screen (of a fight, or of a flashcard) until none of them breaks a word or is cut off: how
 * wide a word is depends on the language and the font. All of them alike, so that the size gives none of them away.
 */
export function fitAnswers(hud: HTMLElement): void {
  const box = hud.querySelector<HTMLElement>(".options, .flash-answer");
  if (box === null) {
    return;
  }
  const answers = [...box.querySelectorAll<HTMLElement>(".answer")];
  const text = document.createRange();
  const fits = (answer: HTMLElement) => {
    if (answer.offsetWidth === 0) {
      return true;
    }
    text.selectNodeContents(answer);
    const style = getComputedStyle(answer);
    const room = answer.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    // NOTE: Of the text itself: by scrollWidth, what sticks out at the start (from right to left) would not count. Laid
    // out, not as it is drawn: the button may be scaled just now.
    const scale = answer.getBoundingClientRect().width / answer.offsetWidth;
    return text.getBoundingClientRect().width <= room * scale + 1 && answer.scrollHeight <= answer.clientHeight + 1;
  };
  box.classList.remove("tight");
  const scale = fitScale((s) => {
    box.style.setProperty("--fit", String(s));
    return answers.every(fits);
  });
  // NOTE: At the smallest size then, with the longest words broken.
  box.classList.toggle("tight", scale === null);
}

/** A banner across the middle of the screen, for a while. */
export function announce(hud: HTMLElement, text: string, kind: string, ms: number): void {
  const banner = document.createElement("div");
  banner.className = `banner ${kind}`;
  banner.textContent = text;
  banner.style.setProperty("--ms", `${ms}ms`);
  hud.querySelector(".banners")!.appendChild(banner);
  window.setTimeout(() => banner.remove(), ms + 50);
}

export function flashHint(hud: HTMLElement, text: string): void {
  const hint = hud.querySelector<HTMLElement>(".hint")!;
  hint.textContent = text;
  hint.classList.remove("teach", "show");
  void hint.offsetWidth;
  hint.classList.add("show");
}

/** After a miss: the prompt and its right answer. */
export function teach(hud: HTMLElement, q: Question): void {
  const hint = hud.querySelector<HTMLElement>(".hint")!;
  const prompt = document.createElement("span");
  const answer = document.createElement("span");
  renderInto(prompt, q.card.prompt);
  renderInto(answer, q.card.answer);
  hint.replaceChildren(prompt, document.createTextNode(" = "), answer);
  hint.classList.remove("show");
  hint.classList.add("teach");
  void hint.offsetWidth;
  hint.classList.add("show");
}

/** Set a bar of health; the red trail shrinks a moment later, as in the fighting games. */
export function setBar(hud: HTMLElement, selector: string, value: number): void {
  const bar = hud.querySelector<HTMLElement>(selector)!;
  bar.querySelector<HTMLElement>(".fill")!.style.width = `${value * 100}%`;
  window.setTimeout(() => (bar.querySelector<HTMLElement>(".trail")!.style.width = `${value * 100}%`), 400);
  bar.classList.toggle("low", value < 0.3);
}
