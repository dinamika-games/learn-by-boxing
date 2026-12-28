// A fight of two players. Both see the same question and throw their punches,
// each in their own half of the camera picture (or on their own keys). Two ways
// to play:
//
// * sparring: the two box each other, the first on the left (the player's
//   boxer), the second on the right (in the place of the opponent). Both answer
//   every question; once both did (or the time is up), every right answer lands
//   a punch on the other, the quicker first;
// * first decides: the two play together for one boxer (on the left), against
//   the computer's, the opponent of the level. The first punch of either decides
//   for both: right, and their boxer lands it; wrong (or too late), and the
//   opponent lands one on their boxer.
//
// Every player keeps their own stats of the cards and their own timing; the
// time to answer is the longer of the two. The levels open only in the fights
// of one player against the boxers of the levels.

import { poolCards, type Deck, type Level } from "../content/model";
import { escapeHtml } from "../content/sanitize";
import { t, th } from "../i18n";
import { PUNCHES, duelKeyLabelOf, duelKeyMap, punchesOf, type Punch } from "../quiz/punches";
import { Quiz, mergeStat, mergeStats, recordAnswer, type CardStat, type Question } from "../quiz/quiz";
import { adaptTiming, type InputMode } from "../quiz/timing";
import type { DeckProgress, Session } from "../storage";
import { now, type Move } from "../vision/client";
import type { Arena } from "./arena";
import type { Sound } from "./audio";
import type { Boxer } from "./boxer";
import type { Opponent } from "./characters";
import { COUNTER_DAMAGE, HIT_REACTION, announce, flashHint, flashHurt, greet, optionsMarkup, renderQuestion, setBar, teach, whereOf } from "./fight";

export interface DuelPlayer {
  /** The name of the boxer. */
  name: string;
  /** The session of the two (for its totals). */
  session: Session;
  progress: DeckProgress;
}

export interface DuelStats {
  hits: number;
  misses: number;
  bestCombo: number;
}

const newStats = (): DuelStats => ({ hits: 0, misses: 0, bestCombo: 0 });

export interface DuelResult {
  /** The side of the winner: 0 on the left, 1 on the right (against the computer: 0 the two players, 1 the computer). */
  winner: number;
  /** What each player did; against the computer, of the questions they decided. */
  players: DuelStats[];
  /** Against the computer: what the two did together, with the questions which neither answered in time. */
  together: DuelStats;
}

type Phase = "intro" | "question" | "resolving" | "over" | "paused";

/** The punches of the level, said in words, for the hint on another punch. */
const ONLY: Record<number, string> = { 2: "fight.only.2", 4: "fight.only.4", 6: "fight.only.6" };

export class Duel {
  private phase: Phase = "intro";
  private readonly quiz: Quiz;
  private readonly stats: Record<string, CardStat>;
  private question: Question | null = null;
  private shownAt = 0;
  private deadline = 0;
  /** The time to answer of the question without the extra seconds of the deck: the quick (critical) punches are told by it. */
  private limit = 0;
  private lastTick = 0;
  private pausedAt = 0;
  private readonly hitsNeeded: number;
  /** The health and the combo of the boxer of each side. */
  private readonly health = [1, 1];
  private readonly combo = [0, 0];
  /** The answer of each player to the question: a slot, null (none yet), and how long it took. */
  private picks: ({ slot: number; seconds: number } | null)[] = [null, null];
  private readonly result: DuelResult = { winner: -1, players: [newStats(), newStats()], together: newStats() };
  private timers: number[] = [];
  private readonly hud: HTMLElement;
  private readonly level: Level;
  private readonly punches: readonly Punch[];
  private readonly keys: Record<string, { player: number; slot: number }>;
  private readonly onKey = (e: KeyboardEvent) => this.key(e);

  constructor(
    private readonly arena: Arena,
    private readonly sound: Sound,
    private readonly players: [DuelPlayer, DuelPlayer],
    private readonly deck: Deck,
    private readonly levelIndex: number,
    /** The computer's boxer, whom the two box together (the first decides); null: the two spar with each other. */
    private readonly opponent: Opponent | null,
    private readonly input: InputMode,
    private readonly save: () => void,
    private readonly onOver: (result: DuelResult) => void,
    private readonly onLeave: () => void,
  ) {
    this.level = deck.levels[levelIndex];
    const pool = poolCards(deck, levelIndex);
    // NOTE: The cards either of them has trouble with come more often (updated as they answer, see record()).
    this.stats = mergeStats(players[0].progress.stats, players[1].progress.stats);
    this.quiz = new Quiz(pool, this.stats, this.level.choices);
    this.punches = punchesOf(this.level.choices);
    this.keys = duelKeyMap(this.level.choices);
    const own = pool.filter((p) => p.own).length;
    this.hitsNeeded = Math.round(Math.min(12, Math.max(6, 4 + own / 2.5)));
    this.hud = document.getElementById("hud")!;
    this.buildHud();
    window.addEventListener("keydown", this.onKey);
  }

  /** Whether the pause dialog is open (then the players point at its buttons). */
  get paused(): boolean {
    return this.phase === "paused";
  }

  start(): void {
    this.arena.player.resetPose();
    this.arena.opponent.resetPose();
    this.arena.setCamera("intro");
    this.hud.classList.add("visible");
    this.updateBars();
    this.announce(t(this.opponent === null ? "duel.sparring" : "duel.first"), "round", 1300);
    // NOTE: First the two touch gloves, in greeting (scripted: the players do nothing).
    this.later(250, () => greet(this.arena, this.sound));
    this.later(1700, () => {
      this.sound.bell(1);
      this.announce(t("fight.fight"), "fight", 900);
      this.arena.setCamera("fight");
    });
    this.later(2600, () => this.ask());
  }

  dispose(): void {
    this.timers.forEach((timer) => clearTimeout(timer));
    this.timers = [];
    window.removeEventListener("keydown", this.onKey);
    this.hud.classList.remove("visible", "duel");
    this.hud.replaceChildren();
  }

  /** A move from the camera, of either player. */
  move(move: Move): void {
    if (this.phase !== "question" || move.time < this.shownAt + 0.15) {
      return;
    }
    const slot = this.punches.indexOf(move.name as Punch);
    if (slot < 0) {
      if ((PUNCHES as readonly string[]).includes(move.name)) {
        flashHint(this.hud, `${this.players[move.player]?.name ?? ""}: ${t(ONLY[this.level.choices])}`);
      }
      return;
    }
    this.pick(move.player, slot);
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
      if (this.opponent === null) {
        this.resolveSparring();
      } else {
        this.resolveFirst(null);
      }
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
    const picked = this.keys[e.code];
    if (picked !== undefined && this.phase === "question") {
      e.preventDefault();
      this.pick(picked.player, picked.slot);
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
    this.picks = [null, null];
    this.shownAt = now();
    // NOTE: The longer time of the two, so that the slower one can answer too.
    this.limit = Math.max(...this.players.map((p) => p.progress.timing[this.input].limit));
    this.deadline = this.shownAt + this.limit + this.deck.extraSeconds;
    this.lastTick = -1;
    renderQuestion(this.hud, this.question);
    this.hud.querySelectorAll(".option .picks").forEach((el) => el.replaceChildren());
    this.hud.querySelectorAll(".fighter").forEach((el) => el.classList.remove("answered"));
    this.hud.querySelectorAll(".member").forEach((el) => el.classList.remove("decided"));
  }

  /** A player picks the answer of a slot. */
  private pick(player: number, slot: number): void {
    if (this.phase !== "question" || this.picks[player] !== null || player < 0 || player > 1) {
      return;
    }
    this.picks[player] = { slot, seconds: now() - this.shownAt };
    if (this.opponent !== null) {
      this.resolveFirst(player);
      return;
    }
    // NOTE: In sparring, the other must not see which answer was picked: only that one was.
    this.hud.querySelector(`.fighter.p${player + 1}`)!.classList.add("answered");
    this.sound.tick();
    if (this.picks.every((p) => p !== null)) {
      this.resolveSparring();
    }
  }

  /** Every player who answered (or, with `all`, every player) keeps the answer in their stats and timing. */
  private record(q: Question, all: boolean): void {
    this.players.forEach((p, i) => {
      const pick = this.picks[i];
      if (pick === null && !all) {
        return;
      }
      const right = pick !== null && pick.slot === q.answer;
      const timing = p.progress.timing[this.input];
      p.progress.timing[this.input] = adaptTiming(timing, this.input, right, pick === null ? null : pick.seconds);
      recordAnswer(p.progress.stats, q.card.id, right);
      p.session.totals.punches += pick === null ? 0 : 1;
    });
    const merged = mergeStat(this.players[0].progress.stats[q.card.id], this.players[1].progress.stats[q.card.id]);
    if (merged !== undefined) {
      this.stats[q.card.id] = merged;
    }
    this.save();
  }

  /** Mark the right answer, and the pick of each player on its answer. */
  private reveal(q: Question): void {
    this.phase = "resolving";
    this.hud.querySelector(".options")!.classList.remove("live");
    const picked = new Set(this.picks.filter((p) => p !== null).map((p) => p!.slot));
    this.hud.querySelectorAll<HTMLElement>(".option").forEach((el) => {
      const i = Number(el.dataset.slot);
      el.classList.add(i === q.answer ? "right" : picked.has(i) ? "wrong" : "dim");
    });
    this.picks.forEach((pick, player) => {
      if (pick !== null) {
        const badge = document.createElement("span");
        badge.className = `pick p${player + 1}`;
        badge.textContent = String(player + 1);
        this.hud.querySelector(`.option[data-slot="${pick.slot}"] .picks`)!.appendChild(badge);
        // NOTE: Together, the name of who decided stands out.
        this.hud.querySelector(`.member.p${player + 1}`)?.classList.add("decided");
      }
    });
  }

  /** Both answered, or the time is up: every right answer lands, the quicker first. */
  private resolveSparring(): void {
    const q = this.question!;
    this.reveal(q);
    this.record(q, true);
    const hitters = [0, 1]
      .filter((i) => this.picks[i]?.slot === q.answer)
      .sort((a, b) => this.picks[a]!.seconds - this.picks[b]!.seconds);
    for (const i of [0, 1].filter((i) => !hitters.includes(i))) {
      this.result.players[i].misses++;
      this.combo[i] = 0;
    }
    hitters.forEach((player, k) => {
      this.later(k * 700, () => {
        if (this.phase !== "over") {
          this.land(player, player, this.punches[this.picks[player]!.slot], this.picks[player]!.seconds / this.limit);
        }
      });
    });
    if (hitters.length < 2) {
      this.teach(q);
      if (hitters.length === 0) {
        this.sound.wrong();
        this.announce(this.picks.every((p) => p === null) ? t("fight.too_slow") : t("fight.miss"), "miss", 900);
      }
    }
    this.later(hitters.length === 2 ? 1800 : hitters.length === 1 ? 1600 : 2400, () => this.ask());
  }

  /** The first punch decides for both players (or none did, when the time is up). */
  private resolveFirst(player: number | null): void {
    const q = this.question!;
    this.reveal(q);
    this.record(q, player === null);
    const pick = player === null ? null : this.picks[player];
    if (player !== null && pick !== null && pick.slot === q.answer) {
      this.land(0, player, this.punches[pick.slot], pick.seconds / this.limit);
      this.later(1100, () => this.ask());
      return;
    }
    // NOTE: The time up is a miss of the two together, of neither alone.
    if (player !== null) {
      this.result.players[player].misses++;
    }
    this.result.together.misses++;
    this.combo[0] = 0;
    this.sound.wrong();
    this.announce(player === null ? t("fight.too_slow") : t("duel.miss", { name: this.players[player].name }), "miss", 900);
    this.teach(q);
    const counter = PUNCHES[Math.floor(Math.random() * PUNCHES.length)];
    this.later(250, () => this.strike(1, counter, COUNTER_DAMAGE, true, () => {}));
    this.later(2400, () => this.ask());
  }

  /** The boxer on the left (0) or on the right (1). */
  private boxer(side: number): Boxer {
    return side === 0 ? this.arena.player : this.arena.opponent;
  }

  /**
   * The right answer of a player lands, by the boxer of a side (their own, or the one the two share); `speed` is the
   * share of the time it took, without the extra seconds of the deck (a quick one is critical).
   */
  private land(side: number, player: number, punch: Punch, speed: number): void {
    const critical = speed < 0.35;
    const combo = ++this.combo[side];
    // NOTE: Together, the combo is of the two: it goes on whoever of them punches.
    const tallies = this.opponent === null ? [this.result.players[player]] : [this.result.players[player], this.result.together];
    for (const tally of tallies) {
      tally.hits++;
      tally.bestCombo = Math.max(tally.bestCombo, combo);
    }
    this.players[player].session.totals.hits++;
    this.sound.right();
    const damage = (1 / this.hitsNeeded) * (critical ? 1.5 : 1) * (1 + Math.min(0.3, (combo - 1) * 0.1));
    const name = this.players[player].name;
    this.strike(side, punch, damage, critical, () => {
      if (critical) {
        this.announce(t("duel.critical", { name }), "critical", 700);
      } else if (combo >= 2) {
        this.announce(this.opponent === null ? t("duel.combo", { name, n: combo }) : t("fight.combo", { n: combo }), "combo", 700);
      }
    });
  }

  /** The boxer of a side punches the other; `landed` is called as it lands, unless it ends the fight. */
  private strike(side: number, punch: Punch, damage: number, hard: boolean, landed: () => void): void {
    const other = 1 - side;
    this.sound.whoosh();
    this.boxer(side).play(punch, () => {
      if (this.phase === "over") {
        return;
      }
      this.health[other] = Math.max(0, this.health[other] - damage);
      this.updateBars();
      const target = this.boxer(other);
      this.arena.impact(target.headWorld(), side === 0 ? 0xff3355 : 0x3a7bff, hard ? 1.5 : 1);
      target.hitFlash();
      this.sound.punch(hard);
      if (this.opponent !== null && other === 0) {
        flashHurt();
      }
      if (this.health[other] <= 0.001) {
        this.finish(side);
        return;
      }
      target.play(HIT_REACTION[punch]);
      landed();
    });
  }

  private finish(winner: number): void {
    const lost = this.opponent !== null && winner === 1;
    this.phase = "over";
    this.timers.forEach((timer) => clearTimeout(timer));
    this.timers = [];
    this.hud.querySelector(".options")!.classList.add("gone");
    this.sound.bell(3);
    this.sound.cheer(lost ? 0.6 : 1.5);
    const won = this.boxer(winner);
    // NOTE: The referee raises the hand of the winner (see Arena.ceremony()).
    this.later(350, () => this.arena.ceremony(won));
    const text = this.opponent === null ? t("duel.wins", { name: this.players[winner].name }) : lost ? t("duel.together_lose") : t("duel.together_win");
    this.announce(text, lost ? "lose" : "win", 2600);
    this.result.winner = winner;
    // NOTE: Time to see the referee raise the hand of the winner.
    this.later(4800, () => {
      if (!lost) {
        this.sound.fanfare();
      }
      this.onOver(this.result);
    });
  }

  private announce(text: string, kind: string, ms: number): void {
    announce(this.hud, text, kind, ms);
  }

  private teach(q: Question): void {
    teach(this.hud, q);
  }

  private updateBars(): void {
    setBar(this.hud, ".bar.player", this.health[0]);
    setBar(this.hud, ".bar.opponent", this.health[1]);
  }

  private buildHud(): void {
    const choices = this.level.choices;
    const options = optionsMarkup(choices, (slot) => duelKeyLabelOf(choices, slot));
    const fighter = (i: number, side: string, bar: string) => `
        <div class="fighter ${side} p${i + 1}">
          <div class="name"><span class="tag">${i + 1}</span> ${escapeHtml(this.players[i].name)} <span class="lock">✓</span></div>
          <div class="bar ${bar}"><div class="trail"></div><div class="fill"></div></div>
        </div>`;
    /** Together: the two players share the boxer on the left, and the computer's is on the right. */
    const together = (opponent: Opponent) => {
      const member = (i: number) => `<span class="member p${i + 1}"><span class="tag">${i + 1}</span> ${escapeHtml(this.players[i].name)}</span>`;
      return [
        `
        <div class="fighter left together">
          <div class="name">${member(0)}${member(1)}</div>
          <div class="bar player"><div class="trail"></div><div class="fill"></div></div>
        </div>`,
        `
        <div class="fighter right">
          <div class="name">${escapeHtml(opponent.looks.name)} <small>“${escapeHtml(opponent.title)}”</small></div>
          <div class="bar opponent"><div class="trail"></div><div class="fill"></div></div>
        </div>`,
      ];
    };
    const [left, right] =
      this.opponent === null ? [fighter(0, "left", "player"), fighter(1, "right", "opponent")] : together(this.opponent);
    this.hud.classList.add("duel");
    // NOTE: Only our own markup goes through innerHTML; the names are escaped, the cards are rendered as nodes.
    this.hud.innerHTML = `
      <div class="top">
        ${left}
        <div class="clock"><svg viewBox="0 0 100 100"><circle class="track" cx="50" cy="50" r="44"/><circle class="arc" cx="50" cy="50" r="44"/></svg><span class="seconds"></span></div>
        ${right}
      </div>
      <div class="hint"></div>
      <div class="banners"></div>
      <div class="options c${choices} ${this.input}">
        <div class="prompt-wrap"><div class="prompt"${this.deck.lang ? ` lang="${escapeHtml(this.deck.lang)}"` : ""}></div><div class="where">${escapeHtml(whereOf(this.deck, this.levelIndex))}</div></div>
        ${options}
      </div>
      <button class="pause-button" title="${th("fight.pause")}" aria-label="${th("fight.pause")}">❚❚</button>
      <div class="pause"><div class="panel"><h2>${th("fight.paused")}</h2><button class="resume">${th("fight.resume")}</button><button class="leave">${th("fight.leave")}</button></div></div>
    `;
    // NOTE: Every answer shows who picked it, once the question is decided.
    this.hud.querySelectorAll<HTMLElement>(".option").forEach((el) => {
      const picks = document.createElement("span");
      picks.className = "picks";
      el.appendChild(picks);
    });
    this.hud.querySelector(".resume")!.addEventListener("click", () => this.togglePause());
    this.hud.querySelector(".pause-button")!.addEventListener("click", () => this.togglePause());
    this.hud.querySelector(".leave")!.addEventListener("click", () => this.onLeave());
  }
}
