// "How to box": the intro, which opens by itself once for every new player and
// can be watched again from the levels. First where to stand (the camera tells
// the player to step closer, back or to the middle), then the six punches one
// by one: the player's boxer shows each, the player throws it until the camera
// recognizes it twice (a wrong punch says what it was and how to tell them
// apart), then all six once more in a mix, called one at a time. Every step can
// be skipped. With the keys instead of the camera, the keys throw the punches.

import { escapeHtml } from "../content/sanitize";
import { t, th } from "../i18n";
import { PUNCHES, punchLabel, type Punch } from "../quiz/punches";
import { now, type Move } from "../vision/client";
import type { Framing } from "../vision/framing";
import type { Arena } from "./arena";
import type { Sound } from "./audio";
import { HIT_REACTION } from "./fight";

type Step = { kind: "stand" } | { kind: "learn"; punch: Punch } | { kind: "mix"; calls: Punch[] } | { kind: "done" };

/** How many times the camera has to recognize a punch while learning it. */
const TIMES = 2;
/** How long the player stands well before the punches start, in seconds. */
const STAND_HOLD = 1.5;
/** Without a recognized punch for this long, the tip to really throw it shows. */
const STUCK_AFTER = 9;
/** Without a recognized punch for this long, on to the next step (a kid far from the keys cannot skip). */
const GIVE_UP_AFTER = 30;
/** How often the boxer shows the punch again while the player has not thrown it, in seconds. */
const DEMO_EVERY = 2.6;

const KIND = (p: string) => (p.startsWith("hook") ? "hook" : p.startsWith("uppercut") ? "uppercut" : "jab");
const SIDE = (p: string) => (p.endsWith("left") ? "left" : "right");

/** The keys, as in the flashcards: the rows of a level of six answers. */
const KEYS: Record<string, Punch> = {
  KeyQ: "hook_left",
  KeyE: "hook_right",
  KeyA: "straight_left",
  KeyD: "straight_right",
  KeyZ: "uppercut_left",
  KeyC: "uppercut_right",
};

export interface CoachContext {
  arena: Arena;
  sound: Sound;
  /** Whether the camera is on (else the keys throw the punches, and where to stand is skipped). */
  camera: boolean;
  /** Where the player stands, as the camera sees it now. */
  framing: () => Framing;
  onDone: () => void;
  onLeave: () => void;
}

export class Coach {
  private steps: Step[];
  private index = 0;
  private stepStart = 0;
  /** Within a step: the punches recognized (learn) or the calls done (mix). */
  private count = 0;
  private okSince: number | null = null;
  private lastDemo = 0;
  private lastSuccess = 0;
  private pausedAt: number | null = null;
  private timers: number[] = [];
  private readonly hud: HTMLElement;
  private readonly onKey = (e: KeyboardEvent) => this.key(e);

  constructor(private readonly c: CoachContext) {
    const mix = [...PUNCHES].sort(() => Math.random() - 0.5);
    this.steps = [
      ...(c.camera ? [{ kind: "stand" } as Step] : []),
      ...PUNCHES.map((punch): Step => ({ kind: "learn", punch })),
      { kind: "mix", calls: mix },
      { kind: "done" },
    ];
    this.hud = document.getElementById("hud")!;
    window.addEventListener("keydown", this.onKey);
  }

  /** Whether a dialog is open (the pause, or the end): then the camera is behind it and the player points. */
  get paused(): boolean {
    return this.pausedAt !== null || this.step.kind === "done";
  }

  /** While placing the player, the camera picture covers the screen. */
  get bigCamera(): boolean {
    return this.step.kind === "stand";
  }

  private get step(): Step {
    return this.steps[this.index];
  }

  start(): void {
    this.c.arena.player.resetPose();
    this.c.arena.opponent.resetPose();
    this.c.arena.setCamera("coach");
    this.hud.classList.add("visible");
    this.enter(0);
  }

  dispose(): void {
    this.timers.forEach((timer) => clearTimeout(timer));
    this.timers = [];
    window.removeEventListener("keydown", this.onKey);
    this.hud.classList.remove("visible");
    this.hud.replaceChildren();
  }

  /** A punch from the camera (or the keys). */
  move(move: Move): void {
    if (this.paused || !(PUNCHES as readonly string[]).includes(move.name)) {
      return;
    }
    const thrown = move.name as Punch;
    const step = this.step;
    if (step.kind === "learn") {
      this.judge(thrown, step.punch, TIMES);
    } else if (step.kind === "mix") {
      this.judge(thrown, step.calls[this.count], step.calls.length);
    }
  }

  update(): void {
    if (this.paused) {
      return;
    }
    const t0 = now();
    const step = this.step;
    if (step.kind === "stand") {
      const framing = this.c.framing();
      this.showFraming(framing);
      if (framing === "ok") {
        this.okSince ??= t0;
        if (t0 - this.okSince >= STAND_HOLD) {
          this.c.sound.right();
          this.next();
        }
      } else {
        this.okSince = null;
      }
      return;
    }
    if (step.kind === "learn") {
      const player = this.c.arena.player;
      // NOTE: The boxer shows the punch again and again until the player threw it once.
      if (this.count === 0 && !player.busy && t0 - this.lastDemo > DEMO_EVERY) {
        this.lastDemo = t0;
        this.c.sound.whoosh();
        player.play(step.punch);
      }
    }
    const idle = t0 - Math.max(this.stepStart, this.lastSuccess);
    if ((step.kind === "learn" || step.kind === "mix") && this.c.camera && idle > GIVE_UP_AFTER) {
      this.next();
      return;
    }
    if ((step.kind === "learn" || step.kind === "mix") && idle > STUCK_AFTER) {
      const tip = this.hud.querySelector<HTMLElement>(".coach-tip");
      if (tip !== null && !tip.classList.contains("stuck")) {
        tip.classList.add("stuck");
        tip.textContent = this.c.camera ? t("coach.stuck") : t("coach.stuck_keys");
      }
    }
  }

  private judge(thrown: Punch, wanted: Punch, needed: number): void {
    const tip = this.hud.querySelector<HTMLElement>(".coach-tip")!;
    if (thrown !== wanted) {
      this.c.sound.wrong();
      this.c.arena.player.play("blocked");
      tip.classList.remove("stuck", "good");
      tip.classList.add("wrong");
      tip.textContent = mistake(thrown, wanted);
      this.flash(tip);
      return;
    }
    this.count++;
    this.lastSuccess = now();
    this.land(wanted);
    tip.classList.remove("stuck", "wrong");
    tip.classList.add("good");
    tip.textContent = this.count >= needed ? t("coach.great") : t("coach.again");
    this.flash(tip);
    this.renderPips(needed);
    if (this.step.kind === "mix" && this.count < needed) {
      this.later(900, () => this.renderCall());
    }
    if (this.count >= needed) {
      this.later(1300, () => this.next());
    }
  }

  /** The player's boxer lands the punch on the opponent. */
  private land(punch: Punch): void {
    const { arena, sound } = this.c;
    sound.right();
    sound.whoosh();
    arena.player.play(punch, () => {
      arena.impact(arena.opponent.headWorld(), 0xffd23f, 1);
      arena.opponent.hitFlash();
      arena.opponent.play(HIT_REACTION[punch]);
      sound.punch(false);
    });
  }

  private next(): void {
    this.enter(this.index + 1);
  }

  private enter(index: number): void {
    this.timers.forEach((timer) => clearTimeout(timer));
    this.timers = [];
    this.index = Math.min(index, this.steps.length - 1);
    this.count = 0;
    this.okSince = null;
    this.stepStart = now();
    this.lastSuccess = 0;
    this.lastDemo = 0;
    this.c.arena.setCamera(this.step.kind === "done" ? "menu" : "coach");
    this.render();
    if (this.step.kind === "done") {
      this.c.sound.fanfare();
    } else if (this.step.kind === "learn" || this.step.kind === "mix") {
      this.c.sound.bell(1);
    }
  }

  private skip(): void {
    this.resume();
    this.next();
  }

  private key(e: KeyboardEvent): void {
    if (e.code === "Escape") {
      e.preventDefault();
      if (this.step.kind === "done") {
        this.c.onDone();
      } else if (this.pausedAt !== null) {
        this.resume();
      } else {
        this.pause();
      }
      return;
    }
    if (e.code === "Enter" || e.code === "Space") {
      e.preventDefault();
      if (this.step.kind === "done") {
        this.c.onDone();
      } else if (this.pausedAt === null) {
        this.skip();
      }
      return;
    }
    if (e.code === "KeyM") {
      this.c.sound.toggleMute();
      return;
    }
    const punch = KEYS[e.code];
    if (punch !== undefined) {
      e.preventDefault();
      this.move({ time: now(), name: punch, probability: 1, player: 0 });
    }
  }

  private pause(): void {
    this.pausedAt = now();
    this.hud.querySelector(".pause")!.classList.add("visible");
  }

  private resume(): void {
    if (this.pausedAt !== null) {
      // NOTE: The time paused does not count as stuck.
      const pausedFor = now() - this.pausedAt;
      this.stepStart += pausedFor;
      this.lastSuccess += this.lastSuccess > 0 ? pausedFor : 0;
      this.pausedAt = null;
    }
    this.hud.querySelector(".pause")?.classList.remove("visible");
  }

  private later(ms: number, f: () => void): void {
    this.timers.push(window.setTimeout(f, ms));
  }

  private flash(el: HTMLElement): void {
    el.classList.remove("pop");
    void el.offsetWidth;
    el.classList.add("pop");
  }

  // ---------------------------------------------------------------- the screen

  private render(): void {
    const step = this.step;
    const total = this.steps.filter((s) => s.kind === "learn" || s.kind === "mix").length;
    const position = this.steps.slice(0, this.index + 1).filter((s) => s.kind === "learn" || s.kind === "mix").length;
    let body = "";
    switch (step.kind) {
      case "stand":
        body = `
          <div class="coach-card stand">
            <div class="coach-title">${escapeHtml(t("coach.stand.title"))}</div>
            <div class="coach-text">${escapeHtml(t("coach.stand.text"))}</div>
            <div class="coach-framing"></div>
          </div>`;
        break;
      case "learn": {
        const kind = KIND(step.punch);
        body = `
          <div class="coach-card learn">
            <div class="coach-step">${escapeHtml(t("coach.step", { n: position, total }))}</div>
            <div class="coach-title"><span class="glove ${SIDE(step.punch) === "left" ? "l" : "r"} ${kind === "uppercut" ? "upper" : kind}"></span>${escapeHtml(punchLabel(step.punch))}</div>
            <div class="coach-text">${escapeHtml(t(`coach.how.${kind}`))}</div>
            <div class="coach-text side">${escapeHtml(t(`coach.hand.${SIDE(step.punch)}`))}</div>
            <div class="coach-now">${escapeHtml(this.c.camera ? t("coach.now", { n: TIMES }) : t("coach.now_keys", { key: keyOf(step.punch) }))}</div>
            <div class="pips"></div>
          </div>`;
        break;
      }
      case "mix":
        body = `
          <div class="coach-card mix">
            <div class="coach-step">${escapeHtml(t("coach.step", { n: position, total }))}</div>
            <div class="coach-text">${escapeHtml(t("coach.mix"))}</div>
            <div class="coach-title call"></div>
            <div class="pips"></div>
          </div>`;
        break;
      case "done":
        break;
    }
    const done = `
      <div class="pause coach-done visible"><div class="panel">
        <h2>${escapeHtml(t("coach.done.title"))}</h2>
        <p>${escapeHtml(t("coach.done.text"))}</p>
        <div class="coach-layout">
          <span class="row"><b>${escapeHtml(t("coach.layout.hooks"))}</b></span>
          <span class="row"><b>${escapeHtml(t("coach.layout.jabs"))}</b></span>
          <span class="row"><b>${escapeHtml(t("coach.layout.uppercuts"))}</b></span>
        </div>
        <button class="primary finish">${escapeHtml(t("coach.done.button"))}</button>
      </div></div>`;
    const pause = `
      <div class="pause"><div class="panel">
        <h2>${escapeHtml(t("fight.paused"))}</h2>
        <button class="resume">${escapeHtml(t("fight.resume"))}</button>
        <button class="skip">${escapeHtml(t("coach.skip_step"))}</button>
        <button class="leave">${escapeHtml(t("coach.leave"))}</button>
      </div></div>`;
    // NOTE: Only our own markup, every text escaped.
    this.hud.innerHTML = `
      <div class="coach ${step.kind}">
        ${body}
        <div class="coach-tip"></div>
        ${step.kind === "done" ? "" : `<button class="coach-skip">${escapeHtml(t("coach.skip"))} ⏭</button>`}
        ${step.kind === "done" ? "" : `<button class="pause-button" title="${th("fight.pause")}" aria-label="${th("fight.pause")}">❚❚</button>`}
      </div>
      ${step.kind === "done" ? done : pause}`;
    this.hud.querySelector(".coach-skip")?.addEventListener("click", () => this.skip());
    this.hud.querySelector(".resume")?.addEventListener("click", () => this.resume());
    // NOTE: Without a keyboard (a phone, a tablet), there is no Escape: the button pauses.
    this.hud.querySelector(".pause-button")?.addEventListener("click", () => this.pause());
    this.hud.querySelector(".pause .skip")?.addEventListener("click", () => this.skip());
    this.hud.querySelector(".leave")?.addEventListener("click", () => this.c.onLeave());
    this.hud.querySelector(".finish")?.addEventListener("click", () => this.c.onDone());
    if (step.kind === "learn") {
      this.renderPips(TIMES);
    } else if (step.kind === "mix") {
      this.renderPips(step.calls.length);
      this.renderCall();
    }
  }

  private renderPips(needed: number): void {
    const pips = this.hud.querySelector(".pips");
    if (pips !== null) {
      pips.innerHTML = Array.from({ length: needed }, (_, i) => `<span class="pip ${i < this.count ? "on" : ""}"></span>`).join("");
    }
  }

  private renderCall(): void {
    const step = this.step;
    const call = this.hud.querySelector<HTMLElement>(".call");
    if (step.kind !== "mix" || call === null || this.count >= step.calls.length) {
      return;
    }
    const punch = step.calls[this.count];
    const kind = KIND(punch);
    call.innerHTML = `<span class="glove ${SIDE(punch) === "left" ? "l" : "r"} ${kind === "uppercut" ? "upper" : kind}"></span>${escapeHtml(punchLabel(punch))}${
      this.c.camera ? "" : ` <small>(${escapeHtml(keyOf(punch))})</small>`
    }`;
    this.flash(call);
  }

  private shownFraming: Framing | null = null;

  private showFraming(framing: Framing): void {
    if (framing === this.shownFraming) {
      return;
    }
    this.shownFraming = framing;
    const el = this.hud.querySelector<HTMLElement>(".coach-framing");
    if (el !== null) {
      el.className = `coach-framing ${framing}`;
      el.textContent = t(`framing.${framing}`);
    }
  }
}

function keyOf(punch: Punch): string {
  return Object.entries(KEYS)
    .find(([, p]) => p === punch)![0]
    .slice(3);
}

/** What the player threw instead, and how to tell the two apart. */
export function mistake(thrown: Punch, wanted: Punch): string {
  if (KIND(thrown) === KIND(wanted)) {
    return t(`coach.mistake.hand.${SIDE(wanted)}`);
  }
  return t(`coach.mistake.${KIND(wanted)}.${KIND(thrown)}`, { thrown: punchLabel(thrown) });
}
