// Learn by Boxing: the screens (the sessions, the decks, the levels, the fight
// and its result, the data), the camera panel, and the loop which drives the
// arena. The editor of the decks is in editor/editor.ts.

import "./style.css";
import { hasOneLevel, levelProblems, localized, poolCards, wellFilled, type Deck } from "./content/model";
import { escapeHtml, plainText } from "./content/sanitize";
import { contactLink } from "./contact";
import { Editor } from "./editor/editor";
import { download, pickBytes, pickFile } from "./editor/files";
import { AnkiRefused, loadSql, readAnkiPackage, type AnkiImport } from "./content/anki";
import { installMissing, loadLibrary, type LibraryEntry } from "./library";
import { PUNCHES, keyHelp, punchLabel, punchesOf, touchScreen, type Punch } from "./quiz/punches";
import { LANGUAGES, formatNumber, initLanguage, language, languageName, setLanguage, t, th, tn } from "./i18n";
import { Coach } from "./game/coach";
import { FramingTracker, StandingBy } from "./vision/framing";
import { Arena } from "./game/arena";
import { Sound } from "./game/audio";
import { OPPONENTS, PALETTES, PLAYER_LOOKS, opponentOf, playerLooks } from "./game/characters";
import { Fight, fitAnswers, type FightResult } from "./game/fight";
import { Duel, type DuelResult } from "./game/duel";
import { Flashcards } from "./game/flashcards";
import { loadBoxerModels } from "./game/boxerModel";
import { reviewCards, reviewCounts } from "./quiz/review";
import { playerRegion } from "./vision/pose";
import { Storage, openedLevels, progressOf, recordWin, type BoxerColors, type DeckProgress, type PlayMode, type Session, type SessionBoxer } from "./storage";
import { VisionClient, now, type Move } from "./vision/client";
import { HandPointer, StickyTargets, type Point, type Reach } from "./vision/pointer";
import { InsetPlacer, type Rect } from "./inset";

initLanguage();

const storage = new Storage();
const sound = new Sound();
const vision = new VisionClient();
const arena = new Arena(document.getElementById("stage")!, PLAYER_LOOKS, OPPONENTS[0].looks);
const screen = document.getElementById("screen")!;
const panel = document.getElementById("camera-panel") as HTMLCanvasElement;
const editor = new Editor(document.getElementById("editor")!, storage, () => titleScreen());

storage.onSaveError = (message) => alert(message);

let session: Session | null = null;
/** How many play, and how: one player against the boxers of the levels, or two, against each other or together (see game/duel.ts). */
let playMode: PlayMode = "single";
/** What is played: a fight (multiple choice), a duel of two players, the flashcards, or "How to box". */
let fight: Fight | Duel | Flashcards | Coach | null = null;
/** Where each player stands, as the camera sees them (see vision/framing.ts); the second only while two play. */
const framings = [new FramingTracker(), new FramingTracker()];
const framing = framings[0];
/** The last move of each player, for the camera panel. */
const lastMoves: ({ move: Move; at: number } | null)[] = [null, null];

vision.onMove = (move) => {
  lastMoves[move.player] = { move, at: now() };
  fight?.move(move);
};
vision.onStatus = () => {
  document.querySelectorAll<HTMLElement>(".vision-status").forEach((el) => (el.textContent = visionText()));
};

function visionText(): string {
  if (vision.state === "running") {
    if (!vision.seesPlayer) {
      return t("camera.status.unseen");
    }
    if (!vision.pointing && framing.framing !== "ok" && framing.framing !== "none") {
      return t("camera.status.framing", { hint: t(`framing.${framing.framing}`) });
    }
    return t(vision.backend === "webgpu" ? "camera.status.seen_gpu" : "camera.status.seen_cpu", { rate: formatNumber(vision.rate) });
  }
  return vision.statusText() || t("camera.status.off");
}

/** The framing of each player now, from their latest pose (none while pointing: then the camera looks for the hands). */
function updateFraming(): void {
  const width = vision.latest?.width ?? 640;
  const height = vision.latest?.height ?? 480;
  for (let i = 0; i < vision.players; i++) {
    const pose = vision.state === "running" && !vision.pointing ? vision.poseOf(i) : null;
    framings[i].update(now(), pose, width, height, vision.players > 1 ? playerRegion(i, vision.players, width) : undefined);
  }
}

window.addEventListener("pointerdown", () => sound.unlock());
window.addEventListener("keydown", () => sound.unlock());
// NOTE: The screen was resized or turned: the answers have other room.
window.addEventListener("resize", () => fitAnswers(document.getElementById("hud")!));

/** The countdown to the next level on the result screen, if any. */
let autoNext = 0;
/** Whether the loading of the rigged figures of the boxers is over (loaded or failed). */
let figuresDone = false;
const AUTO_NEXT_SECONDS = 15;

/**
 * Show a screen; with backdrop, over the picture of the arena instead of the 3D one.
 * NOTE: Only our own markup goes in here: every name and title in it is escaped, and the content of the cards is never
 * part of it (the fight renders the cards as sanitized nodes).
 */
function show(html: string, backdrop = false): void {
  clearInterval(autoNext);
  arena.endShowcase();
  editor.close();
  screen.innerHTML = html;
  screen.classList.add("visible");
  document.body.classList.toggle("backdrop", backdrop);
}

function hide(): void {
  clearInterval(autoNext);
  arena.endShowcase();
  document.body.classList.remove("backdrop");
  screen.classList.remove("visible");
  screen.replaceChildren();
}

function on(selector: string, event: string, handler: (el: HTMLElement, e: Event) => void): void {
  screen.querySelectorAll<HTMLElement>(selector).forEach((el) => el.addEventListener(event, (e) => handler(el, e)));
}

const stars = (n: number) => "★".repeat(n) + "☆".repeat(3 - n);

// ---------------------------------------------------------------- loading

/**
 * Whether a fight (or "How to box", or the flashcards) can start: once the figures of the boxers are loaded, and with
 * the camera, once the pose models run (or the camera failed: then the keys). Else "Loading…", until it can (then
 * `go`), or until the player goes `back`.
 */
function ready(camera: boolean, go: () => void, back: () => void): boolean {
  const done = () => figuresDone && (!camera || vision.state === "running" || vision.state === "failed");
  if (done()) {
    return true;
  }
  if (camera && vision.state === "off") {
    void vision.start();
  }
  show(`
    <div class="panel-screen loading-screen">
      <h2>${th("loading.title")}</h2>
      ${figuresDone ? "" : `<p class="how">${th("loading.figures")}</p>`}
      ${camera ? `<p class="how vision-status">${escapeHtml(visionText())}</p>` : ""}
      <div class="menu row"><button class="back">${th("common.back")}</button></div>
    </div>`);
  on(".back", "click", () => back());
  // NOTE: show() and hide() stop it, should the player go elsewhere.
  autoNext = window.setInterval(() => {
    if (done()) {
      clearInterval(autoNext);
      go();
    }
  }, 100);
  return false;
}

// ---------------------------------------------------------------- the title

function titleScreen(): void {
  vision.stop();
  arena.setCamera("menu");
  const last = storage.lastSession();
  show(`
    <div class="title-screen">
      <h1>${th("title.name")}</h1>
      <p class="tagline">${th("title.tagline")}</p>
      <div class="menu">
        ${last ? `<button class="primary continue">${th("title.continue", { name: last.name })}</button>` : ""}
        <button class="${last ? "" : "primary"} sessions">${last ? th("title.sessions") : th("title.start")}</button>
        <button class="edit">${th("title.edit")}</button>
        <button class="data">${th("title.data")}</button>
      </div>
      <button class="language" title="${th("title.language")}">🌐 ${escapeHtml(languageName())}</button>
      <p class="small">${th("title.privacy")}</p>
      <p class="small host">${th("title.host_html").replace("{contact}", '<span class="contact-slot"></span>')}</p>
    </div>`);
  screen.querySelector(".contact-slot")?.replaceWith(contactLink());
  on(".language", "click", () => languageScreen());
  on(".continue", "click", () => openSession(last!));
  on(".sessions", "click", () => sessionsScreen());
  on(".edit", "click", () => openEditor());
  on(".data", "click", () => dataScreen());
}

function languageScreen(): void {
  const rows = LANGUAGES.map(
    (l) => `<button class="language-choice ${l.code === language() ? "primary" : ""}" data-code="${escapeHtml(l.code)}" lang="${escapeHtml(l.code === "hbs" ? "sh" : l.code)}">${escapeHtml(l.name)}</button>`,
  ).join("");
  show(`
    <div class="panel-screen">
      <h2>🌐 ${th("title.language")}</h2>
      <div class="languages">${rows}</div>
      <button class="back">${th("common.back")}</button>
    </div>`);
  on(".language-choice", "click", (el) => {
    setLanguage(el.dataset.code!);
    titleScreen();
  });
  on(".back", "click", () => titleScreen());
}

function openEditor(): void {
  vision.stop();
  hide();
  editor.open();
}

// ---------------------------------------------------------------- the session: one player or two

/** The figure and the colors of a boxer of the session, for the arena. */
function looksOf(s: Session, boxer: number): ReturnType<typeof playerLooks> {
  const b = s.boxers[boxer];
  return { ...playerLooks(b.body, b.colors), name: b.name };
}

/**
 * A session opened: how to play it. The first boxer alone, against the boxers of the levels (which opens the
 * levels), or two players in the levels opened so far: the two boxers against each other, or the two together for the
 * first boxer against the boxers of the levels.
 */
function playersScreen(): void {
  const s = session!;
  vision.stop();
  arena.setCamera("menu");
  arena.setPlayer(looksOf(s, 0));
  if (s.paired) {
    arena.setOpponent(looksOf(s, 1));
  }
  const choice = (mode: PlayMode, icon: string, key: string) => `
        <button class="mode players-choice ${mode === s.mode ? "on" : ""}" data-mode="${mode}">
          <span class="icon">${icon}</span>
          <b>${th(`players.${key}`)}</b>
          <small>${th(`players.${key}_note`)}</small>
        </button>`;
  const boxer = (i: number) => `
        <button class="boxer-edit p${i + 1}" data-boxer="${i}" title="${th("boxer.change")}">
          <span class="tag">${i + 1}</span> ${escapeHtml(s.boxers[i].name)} 🎨
        </button>`;
  show(`
    <div class="panel-screen mode-screen players-screen">
      <h2>${escapeHtml(s.name)}</h2>
      <div class="modes">${choice("single", "🥊", "one")}${choice("sparring", "🤜", "sparring")}${choice("first", "👥🥊🤖", "first")}</div>
      <p class="small">${th("players.camera_note")}</p>
      <div class="boxer-edits"><span class="small">${th("players.boxers")}</span>${boxer(0)}${boxer(1)}</div>
      <div class="menu row"><button class="back">${th("title.sessions")}</button></div>
    </div>`);
  on(".players-choice", "click", (el) => {
    s.mode = el.dataset.mode as PlayMode;
    playMode = s.mode;
    storage.touch(s);
    if (s.mode === "single") {
      const deck = storage.deck(s.deckId);
      // NOTE: Of a deck with a single level, there is nothing to choose: back to the decks, at that one.
      deck === null ? decksScreen() : hasOneLevel(deck) ? decksScreen(deck.id) : modeScreen(shown(deck));
    } else if (s.mode === "first") {
      // NOTE: Together the two have one boxer, the first of the session: just that one to pick, and the names of both.
      boxersScreen(s, [0], {
        title: t("players.first"),
        button: "start",
        shared: true,
        done: () => duelDecksScreen(),
        back: () => playersScreen(),
      });
    } else {
      // NOTE: Before two box each other, both boxers side by side: who is who, and how they look (picked as they were last).
      boxersScreen(s, [0, 1], {
        title: t("players.sparring"),
        button: "start",
        done: () => duelDecksScreen(),
        back: () => playersScreen(),
      });
    }
  });
  on(".boxer-edit", "click", (el) =>
    boxersScreen(s, [Number(el.dataset.boxer)], { title: s.name, button: "save", done: () => playersScreen(), back: () => playersScreen() }),
  );
  on(".back", "click", () => sessionsScreen());
}

/** A deck as it is shown and played: in the language of the game, if the deck has it (see `localized`). Never store it. */
function shown(deck: Deck): Deck {
  return localized(deck, language());
}

/** The names of the two players, for the heads of the screens: against each other, or together. */
function pairNames(): string {
  const [a, b] = session!.boxers;
  return t(playMode === "first" ? "pair.together" : "pair.names", { left: a.name, right: b.name });
}

/** The decks for two players; `last`: the deck they come back from, to scroll to. */
function duelDecksScreen(last?: string): void {
  vision.stop();
  arena.setCamera("menu");
  const cards = storage.decks
    .map(shown)
    .map(
      (deck) => `
      <button class="deck" data-id="${escapeHtml(deck.id)}">
        <b>${escapeHtml(deck.title)}</b>
        <span>${escapeHtml(hasOneLevel(deck) ? onlyLevelText(deck) : tn("decks.levels", deck.levels.length))}</span>
        <small>${escapeHtml(deck.description.slice(0, 140))}</small>
      </button>`,
    )
    .join("");
  show(`
    <div class="panel-screen wide decks-screen">
      <div class="levels-head">
        <h2>${escapeHtml(pairNames())}</h2>
        ${inputTabs()}
      </div>
      ${session!.input === "keys" ? `<p class="how">${th("pair.keys")}</p>` : ""}
      <div class="decks">${cards || `<p class="small">${th("decks.none")}</p>`}</div>
      <div class="menu row"><button class="back">${th("common.back")}</button></div>
    </div>`, true);
  onInput(() => duelDecksScreen());
  on(".deck", "click", (el) => {
    const deck = shown(storage.deck(el.dataset.id!)!);
    hasOneLevel(deck) ? playOnlyLevel(deck, () => startDuel(deck, 0)) : duelLevelsScreen(deck);
  });
  on(".back", "click", () => playersScreen());
  scrollToDeck(last);
}

/** How far the session got in a deck: the levels opened in the fights of one player. */
function pairOpened(deck: Deck): number {
  return openedLevels(progressOf(session!, deck.id), deck);
}

function duelLevelsScreen(deck: Deck): void {
  const a = session!;
  arena.setCamera("menu");
  vision.setPlayers(2);
  if (a.input === "camera") {
    void vision.start();
  }
  const opened = pairOpened(deck);
  const cards = deck.levels
    .map((level, i) => {
      const open = i < opened;
      const playable = poolCards(deck, i).length > 0;
      const sample = level.cards
        .slice(0, 4)
        .map((c) => plainText(c.prompt))
        .join(" · ");
      return `
      <button class="level ${open ? "open" : "locked"}" data-index="${i}" ${open && playable ? "" : "disabled"}>
        <span class="number">${i + 1}</span>
        <span class="sample"${deck.lang ? ` lang="${escapeHtml(deck.lang)}"` : ""}>${open ? escapeHtml(sample) || "—" : "🔒"}</span>
        <span class="title">${escapeHtml(level.title)}</span>
        <span class="vs">${playMode === "first" ? th("levels.versus", { name: opponentOf(i, deck.levels.length).looks.name, choices: level.choices }) : th("pair.choices", { choices: level.choices })}</span>
        <span class="stars">${!playable ? th("common.no_cards") : open ? "" : th("levels.win_to_open", { n: i })}</span>
      </button>`;
    })
    .join("");
  show(`
    <div class="panel-screen wide levels-screen">
      <div class="levels-head">
        <h2>${escapeHtml(pairNames())} · ${escapeHtml(deck.title)}</h2>
        ${inputTabs()}
      </div>
      <p class="how">${a.input === "camera" ? `<span class="vision-status">${escapeHtml(visionText())}</span>` : th("pair.keys")}</p>
      <div class="levels">${cards}</div>
      <div class="menu row"><button class="back">${th("common.back")}</button></div>
    </div>`, true);
  onInput(() => duelLevelsScreen(deck));
  on(".level.open", "click", (el) => startDuel(deck, Number(el.dataset.index)));
  on(".back", "click", () => duelDecksScreen());
}

function startDuel(deck: Deck, index: number): void {
  const s = session!;
  if (poolCards(deck, index).length === 0 || playMode === "single") {
    levelsOrDecks(deck);
    return;
  }
  if (!ready(s.input === "camera", () => startDuel(deck, index), () => levelsOrDecks(deck))) {
    return;
  }
  hide();
  arena.setPlayer(looksOf(s, 0));
  // NOTE: Together, the two box the opponent of the level.
  const opponent = playMode === "first" ? opponentOf(index, deck.levels.length) : null;
  arena.setOpponent(opponent?.looks ?? looksOf(s, 1));
  vision.setPlayers(2);
  vision.setMoves(punchesOf(deck.levels[index].choices));
  vision.reset();
  const leave = (next: () => void) => {
    fight?.dispose();
    fight = null;
    arena.player.resetPose();
    arena.opponent.resetPose();
    next();
  };
  fight = new Duel(
    arena,
    sound,
    [
      { name: s.boxers[0].name, session: s, progress: progressOf(s, deck.id, 0) },
      { name: s.boxers[1].name, session: s, progress: progressOf(s, deck.id, 1) },
    ],
    deck,
    index,
    opponent,
    s.input,
    () => storage.touch(s),
    (result) => leave(() => (opponent === null ? endDuel(deck, index, result) : endTogether(deck, index, result))),
    () => leave(() => levelsOrDecks(deck)),
  );
  fight.start();
}

/** The end of a sparring: who of the two won. */
function endDuel(deck: Deck, index: number, result: DuelResult): void {
  const s = session!;
  const players = s.boxers;
  s.totals.fights++;
  players[result.winner].wins++;
  storage.touch(s);
  const lines = result.players
    .map(
      (p, i) =>
        `<p class="duel-line p${i + 1}"><span class="tag">${i + 1}</span> <b>${escapeHtml(players[i].name)}</b>${i === result.winner ? " 🏆" : ""} <small>${escapeHtml(tn("sessions.wins", players[i].wins))}</small><br />${th("result.stats", { hits: p.hits, misses: p.misses, combo: p.bestCombo })}</p>`,
    )
    .join("");
  show(`
    <div class="panel-screen result won duel-result">
      <h2>${th("duel.wins", { name: players[result.winner].name })}</h2>
      ${lines}
      ${duelMenu(deck, index, "result.rematch")}
    </div>`);
  onDuelMenu(deck, index);
}

/** The end of a fight of the two together against the computer: what they did together, and what each decided. */
function endTogether(deck: Deck, index: number, result: DuelResult): void {
  const s = session!;
  const won = result.winner === 0;
  s.totals.fights++;
  s.totals.wins += won ? 1 : 0;
  storage.touch(s);
  const all = result.together;
  const lines = result.players
    .map(
      (p, i) =>
        `<p class="duel-line p${i + 1}"><span class="tag">${i + 1}</span> <b>${escapeHtml(s.boxers[i].name)}</b> <small>${th("result.decided", { hits: p.hits, misses: p.misses })}</small></p>`,
    )
    .join("");
  show(`
    <div class="panel-screen result ${won ? "won" : "lost"} duel-result">
      <h2>${th(won ? "duel.together_win" : "duel.together_lose")}</h2>
      <p>${th("result.stats", { hits: all.hits, misses: all.misses, combo: all.bestCombo })}</p>
      ${lines}
      ${won ? "" : `<p>${th("result.together_lost")}</p>`}
      ${duelMenu(deck, index, won ? "result.again" : "result.rematch")}
    </div>`);
  onDuelMenu(deck, index);
}

/** The buttons after a fight of two players; the next level only if it is open already. */
function duelMenu(deck: Deck, index: number, again: string): string {
  const hasNext = index + 1 < pairOpened(deck) && poolCards(deck, index + 1).length > 0;
  return `
      <div class="menu">
        <button class="primary again">${th(again)}</button>
        ${hasNext ? `<button class="next">${th("result.next")}</button>` : ""}
        <button class="levels-button">${th(hasOneLevel(deck) ? "common.decks" : "result.levels")}</button>
      </div>`;
}

function onDuelMenu(deck: Deck, index: number): void {
  on(".again", "click", () => startDuel(deck, index));
  on(".next", "click", () => startDuel(deck, index + 1));
  on(".levels-button", "click", () => {
    arena.player.resetPose();
    arena.opponent.resetPose();
    levelsOrDecks(deck);
  });
}

// ---------------------------------------------------------------- the sessions

function sessionsScreen(): void {
  const rows = storage
    .sessions()
    .map((s) => {
      const played = Object.keys(s.progress).filter((id) => storage.deck(id) !== null).length;
      return `
      <div class="session-row" data-id="${escapeHtml(s.id)}">
        <button class="open">
          <b>${escapeHtml(s.name)}</b>
          <span>${escapeHtml(s.paired ? t("pair.names", { left: s.boxers[0].name, right: s.boxers[1].name }) : s.boxers[0].name)} · ${escapeHtml(tn("sessions.decks", played))}</span>
          <small>${new Date(s.updated).toLocaleString()}</small>
        </button>
        <button class="delete" title="${th("common.delete")}">🗑</button>
      </div>`;
    })
    .join("");
  show(`
    <div class="panel-screen">
      <h2>${th("sessions.title")}</h2>
      <p class="small">${th("sessions.intro")}</p>
      <form class="new-session">
        <input name="name" maxlength="24" placeholder="${th("sessions.name_placeholder")}" autocomplete="off" />
        <button class="primary" type="submit">${th("sessions.new")}</button>
      </form>
      <div class="session-list">${rows || `<p class="small">${th("sessions.none")}</p>`}</div>
      <button class="back">${th("common.back")}</button>
    </div>`);
  screen.querySelector<HTMLInputElement>("input")!.focus();
  on(".new-session", "submit", (form, e) => {
    e.preventDefault();
    const name = (form.querySelector("input") as HTMLInputElement).value;
    const created = storage.createSession(name || t("sessions.default_name"));
    session = created;
    // NOTE: A new session starts with its first boxer: their name, their figure and their colors.
    boxersScreen(created, [0], {
      title: created.name,
      button: "start",
      done: () => openSession(created),
      back: () => {
        storage.deleteSession(created.id);
        session = null;
        sessionsScreen();
      },
    });
  });
  on(".session-row .open", "click", (el) => openSession(storage.session(el.parentElement!.dataset.id!)!));
  on(".session-row .delete", "click", (el) => {
    const s = storage.session(el.parentElement!.dataset.id!)!;
    if (confirm(t("sessions.delete_confirm", { name: s.name }))) {
      storage.deleteSession(s.id);
      if (session?.id === s.id) {
        session = null;
      }
      sessionsScreen();
    }
  });
  on(".back", "click", () => titleScreen());
}

/**
 * The boxers of the session, to pick: each in a panel of their own (the first on the left, the second on the right),
 * with their name, the male or the female figure, and the colors of the hair, the shorts, the gloves and the shoes.
 * The two boxers stand in the ring between the panels (above them, on a narrow screen) and show every pick at once.
 * With `shared`, two players share the one boxer to pick: the panel asks for the names of both.
 */
function boxersScreen(
  s: Session,
  which: number[],
  then: { title: string; button: "start" | "save"; shared?: boolean; done: () => void; back: () => void },
): void {
  const shown = [arena.player.looks, arena.opponent.looks];
  const picks = s.boxers.map((b) => ({ body: b.body, colors: { ...b.colors } }));
  const choice = (b: SessionBoxer["body"], icon: string) => `
          <button class="mode boxer-choice" data-body="${b}">
            <span class="icon">${icon}</span>
            <b>${th(`boxer.${b}`)}</b>
          </button>`;
  const hex = (color: number) => `#${color.toString(16).padStart(6, "0")}`;
  const rows = (Object.keys(PALETTES) as (keyof BoxerColors)[])
    .map(
      (part) => `
          <div class="color-row">
            <span class="color-label">${th(`boxer.${part}`)}</span>
            <div class="swatches">${PALETTES[part]
              .map((c, i) => `<button class="swatch" data-part="${part}" data-color="${c}" style="--swatch: ${hex(c)}" aria-label="${th(`boxer.${part}`)} ${i + 1}"></button>`)
              .join("")}</div>
          </div>`,
    )
    .join("");
  const name = (i: number, placeholder: string) =>
    `<input class="boxer-name" data-boxer="${i}" maxlength="24" value="${escapeHtml(s.boxers[i].name)}" placeholder="${placeholder}" autocomplete="off" />`;
  const names = [0, 1].map((i) => `<label class="p${i + 1}"><span class="tag">${i + 1}</span>${name(i, th("boxer.player", { n: i + 1 }))}</label>`).join("");
  const panel = (i: number) => `
        <section class="boxer-panel p${i + 1}" data-boxer="${i}">
          <h3>${then.shared ? th("boxer.shared") : `<span class="tag">${i + 1}</span> ${th(i === 0 ? "boxer.left" : "boxer.right")}`}</h3>
          <div class="boxer-figure" data-boxer="${i}" title="${th("boxer.turn")}"></div>
          ${then.shared ? `<div class="player-names">${names}</div>` : name(i, th("boxer.name_placeholder"))}
          <div class="figures">${choice("male", "🧔")}${choice("female", "👩")}</div>
          <div class="colors">${rows}</div>
        </section>`;
  show(`
    <div class="boxers-screen n${which.length}">
      <h2>${escapeHtml(then.title)}</h2>
      <div class="boxer-panels">${which.map(panel).join("")}</div>
      <div class="menu row">
        <button class="back">${th("common.back")}</button>
        <button class="primary done">${th(`boxer.${then.button}`)}</button>
      </div>
    </div>`);
  // NOTE: Each boxer alone in their panel, turning (a drag turns them by hand), instead of the ring.
  const figures = [0, 1].map((i) => screen.querySelector<HTMLElement>(`.boxer-figure[data-boxer="${i}"]`));
  arena.showcase(figures, screen.querySelector<HTMLElement>(".boxer-panels")!);
  for (const [i, figure] of figures.entries()) {
    let x: number | null = null;
    figure?.addEventListener("pointerdown", (e) => {
      x = e.clientX;
      figure.setPointerCapture(e.pointerId);
    });
    figure?.addEventListener("pointermove", (e) => {
      if (x !== null) {
        arena.turnShowcase(i, ((e.clientX - x) / Math.max(1, figure.clientWidth)) * Math.PI * 2);
        x = e.clientX;
      }
    });
    figure?.addEventListener("pointerup", () => (x = null));
    figure?.addEventListener("pointercancel", () => (x = null));
  }
  const panelOf = (el: HTMLElement) => el.closest<HTMLElement>(".boxer-panel")!;
  const nameOf = (i: number) => screen.querySelector<HTMLInputElement>(`.boxer-name[data-boxer="${i}"]`)!.value.trim() || s.boxers[i].name;
  const update = (i: number) => {
    const root = screen.querySelector<HTMLElement>(`.boxer-panel[data-boxer="${i}"]`)!;
    const pick = picks[i];
    root.querySelectorAll<HTMLElement>(".boxer-choice").forEach((el) => el.classList.toggle("on", el.dataset.body === pick.body));
    root.querySelectorAll<HTMLElement>(".swatch").forEach((el) => {
      const on = pick.colors[el.dataset.part as keyof BoxerColors] === Number(el.dataset.color);
      el.classList.toggle("on", on);
      el.setAttribute("aria-pressed", String(on));
    });
    const looks = { ...playerLooks(pick.body, pick.colors), name: nameOf(i) };
    i === 0 ? arena.setPlayer(looks) : arena.setOpponent(looks);
  };
  // NOTE: Both stand in the ring, the one not picked here as they are.
  for (const i of [0, 1]) {
    if (which.includes(i)) {
      update(i);
    } else if (i === 1) {
      arena.setOpponent(looksOf(s, 1));
    } else {
      arena.setPlayer(looksOf(s, 0));
    }
  }
  if (then.button === "start" && which.length === 1) {
    screen.querySelector<HTMLInputElement>(".boxer-name")!.select();
  }
  on(".boxer-choice", "click", (el) => {
    const i = Number(panelOf(el).dataset.boxer);
    picks[i].body = el.dataset.body as SessionBoxer["body"];
    update(i);
  });
  on(".swatch", "click", (el) => {
    const i = Number(panelOf(el).dataset.boxer);
    picks[i].colors[el.dataset.part as keyof BoxerColors] = Number(el.dataset.color);
    update(i);
  });
  on(".done", "click", () => {
    for (const i of which) {
      const boxer = s.boxers[i];
      boxer.name = nameOf(i);
      boxer.body = picks[i].body;
      boxer.colors = picks[i].colors;
    }
    if (then.shared) {
      s.boxers[1].name = nameOf(1);
    }
    if (which.includes(1)) {
      s.paired = true;
    }
    storage.touch(s);
    then.done();
  });
  on(".back", "click", () => {
    arena.setPlayer(shown[0]);
    arena.setOpponent(shown[1]);
    then.back();
  });
}

function openSession(s: Session): void {
  session = s;
  playMode = s.mode;
  storage.touch(s);
  playersScreen();
}

// ---------------------------------------------------------------- the decks

/** The decks for one player; `last`: the deck they come back from, to scroll to. */
function decksScreen(last?: string): void {
  const s = session!;
  vision.stop();
  arena.setCamera("menu");
  const cards = storage.decks
    .map(shown)
    .map((deck) => {
      const progress = s.progress[deck.id];
      const won = progress === undefined ? 0 : deck.levels.filter((l) => (progress.stars[l.id] ?? 0) > 0).length;
      if (hasOneLevel(deck)) {
        // NOTE: The fight starts right from here, so what the screens of the other decks offer is here too: the opponent,
        // the stars and the flashcards.
        const best = poolCards(deck, 0).length > 0 ? `<span class="stars">${stars(progress?.stars[deck.levels[0].id] ?? 0)}</span>` : "";
        return `
      <div class="deck-only">
        <button class="deck" data-id="${escapeHtml(deck.id)}">
          <b>${escapeHtml(deck.title)}</b>
          <span>${escapeHtml(onlyLevelText(deck))}</span>
          ${best}
          <small>${escapeHtml(deck.description.slice(0, 140))}</small>
        </button>
        <button class="deck-flashcards" data-id="${escapeHtml(deck.id)}" ${reviewCards(deck).length > 0 ? "" : "disabled"}>🃏 ${th("mode.flashcards")}</button>
      </div>`;
      }
      return `
      <button class="deck" data-id="${escapeHtml(deck.id)}">
        <b>${escapeHtml(deck.title)}</b>
        <span>${escapeHtml(tn("decks.levels", deck.levels.length))} · ${escapeHtml(tn("decks.won", won))}</span>
        <small>${escapeHtml(deck.description.slice(0, 140))}</small>
      </button>`;
    })
    .join("");
  show(`
    <div class="panel-screen wide decks-screen">
      <div class="levels-head">
        <h2>${th("decks.title", { name: s.name })}</h2>
        ${inputTabs()}
        <button class="coach-open">🥊 ${th("coach.open")}</button>
      </div>
      ${s.input === "keys" ? `<p class="how">${escapeHtml(keysText(t("levels.keys_mixed")))}</p>` : ""}
      <div class="decks">${cards || `<p class="small">${th("decks.none")}</p>`}</div>
      <div class="menu row">
        <button class="library">${th("decks.library")}</button>
        <button class="anki">${th("decks.anki")}</button>
        <button class="edit">${th("title.edit")}</button>
        <button class="back">${th("common.back")}</button>
      </div>
    </div>`, true);
  onInput(() => decksScreen());
  const open = (el: HTMLElement) => {
    const deck = shown(storage.deck(el.dataset.id!)!);
    s.deckId = deck.id;
    storage.touch(s);
    return deck;
  };
  on(".deck", "click", (el) => {
    const deck = open(el);
    hasOneLevel(deck) ? playOnlyLevel(deck, () => startFight(deck, 0)) : modeScreen(deck);
  });
  on(".deck-flashcards", "click", (el) => flashcardsScreen(open(el)));
  on(".coach-open", "click", () => startCoach(() => decksScreen(), () => decksScreen()));
  on(".library", "click", () => libraryScreen(() => decksScreen()));
  on(".anki", "click", () => void ankiScreen());
  on(".edit", "click", () => openEditor());
  on(".back", "click", () => playersScreen());
  scrollToDeck(last);
}

/** Back among the decks, at the one the players come from: the next quiz of a class is right beside it. */
function scrollToDeck(id: string | undefined): void {
  [...screen.querySelectorAll<HTMLElement>(".deck")].find((el) => id !== undefined && el.dataset.id === id)?.scrollIntoView({ block: "center" });
}

// ---------------------------------------------------------------- a deck with a single level

// NOTE: With a single level, there is nothing to choose after the deck: the fight starts right from the decks and goes
// back to them, without the screens of the mode and of the levels.

/** What a deck with a single level offers, on its card: the opponent (if any) and the number of answers. */
function onlyLevelText(deck: Deck): string {
  if (poolCards(deck, 0).length === 0) {
    return t("common.no_cards");
  }
  const { choices } = deck.levels[0];
  return playMode === "sparring" ? t("pair.choices", { choices }) : t("levels.versus", { name: opponentOf(0, 1).looks.name, choices });
}

/** Where the players choose what to play next, after a fight of the deck: its levels, or the decks if it has just one. */
function levelsOrDecks(deck: Deck): void {
  if (playMode === "single") {
    hasOneLevel(deck) ? decksScreen(deck.id) : levelsScreen(deck);
  } else {
    hasOneLevel(deck) ? duelDecksScreen(deck.id) : duelLevelsScreen(deck);
  }
}

/** The deck was picked: on to the fight of its only level, by itself; it stops only for what keeps the players from boxing. */
function playOnlyLevel(deck: Deck, start: () => void): void {
  if (wellFilled(deck, 0)) {
    awaitPlayers(deck, start);
    return;
  }
  const empty = poolCards(deck, 0).length === 0;
  const problems = empty ? [t("common.no_cards")] : levelProblems(deck, 0, plainText);
  show(`
    <div class="panel-screen deck-problems">
      <h2>${escapeHtml(deck.title)}</h2>
      ${problems.map((p) => `<p>${escapeHtml(p)}</p>`).join("")}
      <div class="menu row">
        ${empty ? "" : `<button class="primary start">${th("title.start")}</button>`}
        <button class="edit">${th("title.edit")}</button>
        <button class="back">${th("common.back")}</button>
      </div>
    </div>`, true);
  on(".start", "click", () => awaitPlayers(deck, start));
  on(".edit", "click", () => openEditor());
  on(".back", "click", () => levelsOrDecks(deck));
}

/** With the camera: start it, then wait until the players stepped back from the computer. With the keys: start at once. */
function awaitPlayers(deck: Deck, start: () => void): void {
  const s = session!;
  if (s.input === "keys") {
    start();
    return;
  }
  vision.setPlayers(playMode === "single" ? 1 : 2);
  // NOTE: This tries a camera which failed before again, too.
  void vision.start();
  standScreen(deck, start);
}

function standScreen(deck: Deck, start: () => void): void {
  const s = session!;
  const back = () => levelsOrDecks(deck);
  if (!ready(true, () => standScreen(deck, start), back)) {
    return;
  }
  if (vision.state === "failed") {
    show(`
      <div class="panel-screen">
        <h2>📷 ${th("camera.label.no_camera")}</h2>
        <p><span class="vision-status">${escapeHtml(visionText())}</span></p>
        <div class="menu row">
          <button class="primary keys">⌨ ${th("levels.keys")}</button>
          <button class="back">${th("common.back")}</button>
        </div>
      </div>`);
    on(".keys", "click", () => {
      s.input = "keys";
      storage.touch(s);
      vision.stop();
      start();
    });
    on(".back", "click", back);
    return;
  }
  if (playMode === "single" && !s.coached) {
    // NOTE: "How to box" comes first and says where to stand itself.
    start();
    return;
  }
  show(`
    <div class="panel-screen stand-screen">
      <h2>${th("coach.stand.title")}</h2>
      <p>${th("coach.stand.text")}</p>
      ${playMode === "single" ? "" : `<p>${th("players.camera_note")}</p>`}
      <p><span class="vision-status">${escapeHtml(visionText())}</span></p>
      <div class="menu row">
        <button class="primary start">${th("title.start")}</button>
        <button class="back">${th("common.back")}</button>
      </div>
    </div>`);
  on(".start", "click", () => start());
  on(".back", "click", back);
  const standing = new StandingBy();
  // NOTE: show() and hide() stop it, should the player go elsewhere.
  autoNext = window.setInterval(() => {
    if (standing.update(now(), framings.slice(0, vision.players).map((f) => f.framing))) {
      clearInterval(autoNext);
      start();
    }
  }, 100);
}

// ---------------------------------------------------------------- the import from Anki

async function ankiScreen(): Promise<void> {
  const s = session!;
  const back = () => decksScreen();
  let file: { name: string; bytes: Uint8Array } | null;
  try {
    file = await pickBytes(".apkg,.colpkg");
  } catch (error) {
    alert(String(error instanceof Error ? error.message : error));
    return;
  }
  if (file === null) {
    return;
  }
  show(`<div class="panel-screen"><h2>${th("decks.anki")}</h2><p>${th("ankiscreen.reading", { file: file.name })}</p></div>`);
  let imported: AnkiImport;
  try {
    imported = await readAnkiPackage(file.bytes, await loadSql());
  } catch (error) {
    const refused = error instanceof AnkiRefused;
    show(`
      <div class="panel-screen anki-screen">
        <h2>${th("ankiscreen.not_imported")}</h2>
        ${
          refused
            ? `<p>${th("ankiscreen.refused", { file: file.name })}</p>
               <ul class="problems">${(error as AnkiRefused).problems.map((p) => `<li>${escapeHtml(p)}</li>`).join("")}</ul>`
            : `<p>${escapeHtml(error instanceof Error ? error.message : String(error))}</p>`
        }
        <p class="small">${th("ankiscreen.covered")}</p>
        <button class="back">${th("common.back")}</button>
      </div>`);
    on(".back", "click", back);
    return;
  }
  const there = imported.decks.filter((d) => storage.deck(d.id) !== undefined);
  if (there.length > 0 && !confirm(t("ankiscreen.again_confirm", { decks: there.map((d) => `"${d.title}"`).join(", ") }))) {
    back();
    return;
  }
  let saved = true;
  for (const deck of imported.decks) {
    saved = storage.putDeck(deck) && saved;
    Object.assign(progressOf(s, deck.id).review, imported.review[deck.id]);
  }
  s.deckId = imported.decks[0].id;
  storage.touch(s);
  show(`
    <div class="panel-screen anki-screen">
      <h2>${th("ankiscreen.imported")}</h2>
      <p>${imported.decks.map((d) => `<b>${escapeHtml(d.title)}</b>`).join(", ")}: ${th("ankiscreen.imported_counts", { cards: imported.fresh + imported.started, started: imported.started, fresh: imported.fresh })}</p>
      ${saved ? "" : `<p class="unlocked">${th("ankiscreen.storage_full")}</p>`}
      <p class="small">${th("ankiscreen.learn_them")}</p>
      <button class="primary back">${th("common.decks")}</button>
    </div>`);
  on(".back", "click", back);
}

async function libraryScreen(back: () => void): Promise<void> {
  show(`<div class="panel-screen"><h2>${th("library.title")}</h2><p>${th("common.loading")}</p></div>`);
  let entries: LibraryEntry[];
  try {
    entries = await loadLibrary();
  } catch (error) {
    show(`<div class="panel-screen"><h2>${th("library.title")}</h2><p>${th("library.failed", { error: String(error) })}</p><button class="back">${th("common.back")}</button></div>`);
    on(".back", "click", back);
    return;
  }
  const rows = entries
    .map(
      (e, i) => `
      <div class="session-row">
        <button class="open" data-index="${i}">
          <b>${escapeHtml(e.title)}</b>
          <span>${escapeHtml(e.description)}</span>
          <small>${storage.decks.some((d) => d.id === e.id) ? th("library.loaded") : th("library.not_loaded")}</small>
        </button>
      </div>`,
    )
    .join("");
  show(`
    <div class="panel-screen">
      <h2>${th("library.title")}</h2>
      <p class="small">${th("library.intro")}</p>
      <div class="session-list">${rows}</div>
      <button class="back">${th("common.back")}</button>
    </div>`);
  on(".open", "click", async (el) => {
    const entry = entries[Number(el.dataset.index)];
    if (storage.decks.some((d) => d.id === entry.id) && !confirm(t("library.again_confirm", { title: entry.title }))) {
      return;
    }
    try {
      storage.putDeck(await entry.load());
      if (!storage.store.installed.includes(entry.file)) {
        storage.store.installed.push(entry.file);
        storage.save();
      }
      libraryScreen(back);
    } catch (error) {
      alert(t("library.deck_failed", { error: String(error) }));
    }
  });
  on(".back", "click", back);
}

// ---------------------------------------------------------------- the levels

function levelsScreen(deck: Deck): void {
  const s = session!;
  arena.setCamera("menu");
  const progress = progressOf(s, deck.id);
  progress.opened = openedLevels(progress, deck);
  vision.setPlayers(1);
  if (s.input === "camera") {
    void vision.start();
  }
  const cards = deck.levels
    .map((level, i) => {
      const open = i < progress.opened;
      const playable = poolCards(deck, i).length > 0;
      const won = progress.stars[level.id] ?? 0;
      const next = open && won === 0;
      const opponent = opponentOf(i, deck.levels.length);
      const sample = level.cards
        .slice(0, 4)
        .map((c) => plainText(c.prompt))
        .join(" · ");
      return `
      <button class="level ${open ? "open" : "locked"} ${next ? "next" : ""}" data-index="${i}" ${open && playable ? "" : "disabled"}>
        <span class="number">${i + 1}</span>
        <span class="sample"${deck.lang ? ` lang="${escapeHtml(deck.lang)}"` : ""}>${open ? escapeHtml(sample) || "—" : "🔒"}</span>
        <span class="title">${escapeHtml(level.title)}</span>
        <span class="vs">${th("levels.versus", { name: opponent.looks.name, choices: level.choices })}</span>
        <span class="stars">${!playable ? th("common.no_cards") : open ? stars(won) : th("levels.win_to_open", { n: i })}</span>
      </button>`;
    })
    .join("");
  show(`
    <div class="panel-screen wide levels-screen">
      ${playHead(deck)}
      <div class="levels">${cards}</div>
      <div class="menu row">
        <button class="coach-open">🥊 ${th("coach.open")}</button>
        <button class="back">${th("common.back")}</button>
      </div>
    </div>`, true);
  onInput(() => levelsScreen(deck));
  on(".level.open", "click", (el) => startFight(deck, Number(el.dataset.index)));
  on(".coach-open", "click", () => startCoach(() => levelsScreen(deck), () => levelsScreen(deck)));
  on(".back", "click", () => modeScreen(deck));
}

/** The head of the levels and of the flashcards: the player and the deck, how they play (camera or keys), and a line of help. */
function playHead(deck: Deck): string {
  const s = session!;
  const counts = [...new Set(deck.levels.map((l) => l.choices))];
  const keys = counts.length === 1 ? keyHelp(counts[0]) : t("levels.keys_mixed");
  return `
      <div class="levels-head">
        <h2>${escapeHtml(s.name)} · ${escapeHtml(deck.title)}</h2>
        ${inputTabs()}
      </div>
      <p class="how">${
        s.input === "camera"
          ? `<span class="vision-status">${escapeHtml(visionText())}</span>`
          : escapeHtml(keysText(keys))
      }</p>`;
}

/** The help of one player without the camera: on the keys, or on a touch screen, to tap. */
function keysText(keys: string): string {
  return touchScreen() ? t("levels.how_touch") : t("levels.how_keys", { keys });
}

/** How they play: with the camera or the keys (see onInput). */
function inputTabs(): string {
  const { input } = session!;
  return `
        <div class="tabs input">
          <button class="tab ${input === "camera" ? "active" : ""}" data-input="camera">📷 ${th("levels.camera")}</button>
          <button class="tab ${input === "keys" ? "active" : ""}" data-input="keys">⌨ ${th("levels.keys")}</button>
        </div>`;
}

function onInput(again: () => void): void {
  const s = session!;
  on(".tab[data-input]", "click", (el) => {
    s.input = el.dataset.input as Session["input"];
    storage.touch(s);
    if (s.input === "keys") {
      vision.stop();
    }
    again();
  });
}

// ---------------------------------------------------------------- levels or flashcards

/** A deck is played in one of two ways: its levels (fights of multiple choice) or its flashcards (as in Anki). */
function modeScreen(deck: Deck): void {
  const s = session!;
  vision.stop();
  arena.setCamera("menu");
  const progress = progressOf(s, deck.id);
  const won = deck.levels.filter((l) => (progress.stars[l.id] ?? 0) > 0).length;
  const cards = reviewCards(deck);
  const c = reviewCounts(cards, progress.review, progress.reviewDay, Date.now());
  const due = c.fresh + c.learning + c.review;
  show(`
    <div class="panel-screen mode-screen">
      <h2>${escapeHtml(deck.title)}</h2>
      <div class="modes">
        <button class="mode levels-mode" ${deck.levels.length > 0 ? "" : "disabled"}>
          <span class="icon">🥊</span>
          <b>${th("mode.levels")}</b>
          <small>${escapeHtml(tn("decks.levels", deck.levels.length))} · ${escapeHtml(tn("decks.won", won))}</small>
        </button>
        <button class="mode flashcards-mode ${due > 0 ? "due" : ""}" ${cards.length > 0 ? "" : "disabled"}>
          <span class="icon">🃏</span>
          <b>${th("mode.flashcards")}</b>
          <small>${cards.length === 0 ? th("common.no_cards") : `${th("flashcards.new", { count: c.fresh })} · ${th("flashcards.to_review", { count: c.learning + c.review })}`}</small>
        </button>
      </div>
      <div class="menu row"><button class="back">${th("common.decks")}</button></div>
    </div>`, true);
  on(".levels-mode", "click", () => levelsScreen(deck));
  on(".flashcards-mode", "click", () => flashcardsScreen(deck));
  on(".back", "click", () => decksScreen());
}

// ---------------------------------------------------------------- the flashcards

function flashcardsScreen(deck: Deck): void {
  const s = session!;
  arena.setCamera("menu");
  vision.setPlayers(1);
  if (s.input === "camera") {
    void vision.start();
  }
  show(`
    <div class="panel-screen wide levels-screen flashcards-screen">
      ${playHead(deck)}
      ${flashcardsPanel(deck, progressOf(s, deck.id))}
      <div class="menu row">
        <button class="coach-open">🥊 ${th("coach.open")}</button>
        <button class="back">${th("common.back")}</button>
      </div>
    </div>`, true);
  onInput(() => flashcardsScreen(deck));
  on(".flashcards-start", "click", () => startFlashcards(deck));
  on(".coach-open", "click", () => startCoach(() => flashcardsScreen(deck), () => levelsOrDecks(deck)));
  on(".back", "click", () => (hasOneLevel(deck) ? decksScreen(deck.id) : modeScreen(deck)));
}

function flashcardsPanel(deck: Deck, progress: DeckProgress): string {
  const cards = reviewCards(deck);
  if (cards.length === 0) {
    return `<div class="flashcards-panel"><p>${th("common.no_cards")}</p></div>`;
  }
  const c = reviewCounts(cards, progress.review, progress.reviewDay, Date.now());
  return `
      <div class="flashcards-panel">
        <div class="counts">
          <span class="fresh">${th("flashcards.new", { count: c.fresh })}</span>
          <span class="due">${th("flashcards.learning", { count: c.learning })}</span>
          <span class="later">${th("flashcards.to_review", { count: c.review })}</span>
        </div>
        <button class="flashcards-start ${c.fresh + c.learning + c.review > 0 ? "due" : ""}">▶ ${th("title.start")}</button>
        <div class="grades">
          <span class="good">${th("flashcards.grade.good")}</span>
          <span class="hard">${th("flashcards.grade.hard")}</span>
          <span class="again">${th("flashcards.grade.again")}</span>
        </div>
      </div>`;
}

function startFlashcards(deck: Deck): void {
  const s = session!;
  if (!ready(s.input === "camera", () => startFlashcards(deck), () => flashcardsScreen(deck))) {
    return;
  }
  arena.setPlayer(looksOf(s, 0));
  hide();
  arena.setOpponent(opponentOf(0, deck.levels.length).looks);
  vision.setPlayers(1);
  // NOTE: All the punches count: the uppercuts, the hooks and the jabs grade the cards.
  vision.setMoves(PUNCHES);
  vision.reset();
  fight = new Flashcards(arena, sound, s, progressOf(s, deck.id), deck, () => storage.touch(s), () => {
    fight?.dispose();
    fight = null;
    storage.touch(s);
    arena.player.resetPose();
    arena.opponent.resetPose();
    flashcardsScreen(deck);
  });
  fight.start();
}

// ---------------------------------------------------------------- how to box

/** "How to box", with the first opponent; `then` after it, `back` if the player leaves it. */
function startCoach(then: () => void, back: () => void): void {
  const s = session!;
  if (!ready(s.input === "camera", () => startCoach(then, back), back)) {
    return;
  }
  arena.setPlayer(looksOf(s, 0));
  s.coached = true;
  storage.touch(s);
  hide();
  arena.setOpponent(OPPONENTS[0].looks);
  vision.setPlayers(1);
  if (s.input === "camera") {
    void vision.start();
  }
  // NOTE: All six punches decide: a wrong one says which it was.
  vision.setMoves(PUNCHES);
  vision.reset();
  const leave = (next: () => void) => {
    fight?.dispose();
    fight = null;
    arena.player.resetPose();
    arena.opponent.resetPose();
    next();
  };
  fight = new Coach({
    arena,
    sound,
    camera: s.input === "camera",
    framing: () => framing.framing,
    onDone: () => leave(then),
    onLeave: () => leave(back),
  });
  fight.start();
}

// ---------------------------------------------------------------- the fight

function startFight(deck: Deck, index: number): void {
  const s = session!;
  arena.setPlayer(looksOf(s, 0));
  const opponent = opponentOf(index, deck.levels.length);
  if (poolCards(deck, index).length === 0) {
    levelsOrDecks(deck);
    return;
  }
  // NOTE: The first fight with the camera starts with "How to box".
  if (s.input === "camera" && !s.coached) {
    startCoach(() => startFight(deck, index), () => levelsOrDecks(deck));
    return;
  }
  if (!ready(s.input === "camera", () => startFight(deck, index), () => levelsOrDecks(deck))) {
    return;
  }
  hide();
  arena.setOpponent(opponent.looks);
  vision.setPlayers(1);
  // NOTE: Only the punches of the level: a move of the arm decides among them (not a kick, say, which the game ignores).
  vision.setMoves(punchesOf(deck.levels[index].choices));
  vision.reset();
  fight = new Fight(
    arena,
    sound,
    s,
    progressOf(s, deck.id),
    deck,
    index,
    opponent,
    () => storage.touch(s),
    (result) => endFight(deck, index, result),
    () => leaveFight(deck),
  );
  fight.start();
}

function leaveFight(deck: Deck): void {
  fight?.dispose();
  fight = null;
  arena.player.resetPose();
  arena.opponent.resetPose();
  levelsOrDecks(deck);
}

function endFight(deck: Deck, index: number, result: FightResult): void {
  const s = session!;
  const levels = deck.levels;
  fight?.dispose();
  fight = null;
  s.totals.fights++;
  let opened = false;
  if (result.won) {
    s.totals.wins++;
    opened = recordWin(progressOf(s, deck.id), index, levels[index].id, result.stars, levels.length);
  }
  storage.touch(s);
  const hasNext = result.won && index + 1 < levels.length && poolCards(deck, index + 1).length > 0;
  show(`
    <div class="panel-screen result ${result.won ? "won" : "lost"}">
      <h2>${result.won ? th("fight.win") : th("fight.lose")}</h2>
      ${result.won ? `<div class="big-stars">${stars(result.stars)}</div>` : ""}
      <p>${th("result.stats", { hits: result.hits, misses: result.misses, combo: result.bestCombo })}</p>
      ${opened ? `<p class="unlocked">${th("result.opened", { n: index + 2, title: levels[index + 1].title })}</p>` : ""}
      ${!result.won ? `<p>${th("result.lost")}</p>` : ""}
      <div class="menu">
        ${hasNext ? `<button class="primary next">${th("result.next")} <span class="countdown">(${AUTO_NEXT_SECONDS})</span></button>` : ""}
        <button class="${hasNext ? "" : "primary"} again">${result.won ? th("result.again") : th("result.rematch")}</button>
        <button class="levels-button">${th(hasOneLevel(deck) ? "common.decks" : "result.levels")}</button>
      </div>
    </div>`);
  on(".next", "click", () => startFight(deck, index + 1));
  on(".again", "click", () => startFight(deck, index));
  if (hasNext) {
    // NOTE: On to the next level by itself, so that the player can keep their fists up.
    let left = AUTO_NEXT_SECONDS;
    autoNext = window.setInterval(() => {
      left--;
      const countdown = screen.querySelector(".countdown");
      if (countdown !== null) {
        countdown.textContent = `(${left})`;
      }
      if (left <= 0) {
        startFight(deck, index + 1);
      }
    }, 1000);
  }
  on(".levels-button", "click", () => {
    arena.player.resetPose();
    arena.opponent.resetPose();
    levelsOrDecks(deck);
  });
}

// ---------------------------------------------------------------- backing up and restoring everything

function dataScreen(): void {
  vision.stop();
  const decks = storage.decks.length;
  const sessions = storage.store.sessions.length;
  const size = new Blob([storage.exportAll()]).size;
  show(`
    <div class="panel-screen">
      <h2>${th("title.data")}</h2>
      <p>${th("data.summary", { decks: tn("sessions.decks", decks), sessions: tn("data.sessions", sessions), size: formatNumber(size / 1024) })}</p>
      <div class="menu">
        <button class="primary export">${th("data.export")}</button>
        <button class="import-merge">${th("data.merge")}</button>
        <button class="import-replace">${th("data.replace")}</button>
        <button class="back">${th("common.back")}</button>
      </div>
    </div>`);
  on(".export", "click", () => {
    const date = new Date().toISOString().slice(0, 10);
    download(`learn-by-boxing-${date}.json`, storage.exportAll(), "application/json");
  });
  const load = async (mode: "merge" | "replace") => {
    const file = await pickFile(".json,application/json");
    if (file === null) {
      return;
    }
    try {
      const data = JSON.parse(file.text);
      if (mode === "replace" && !confirm(t("data.replace_confirm"))) {
        return;
      }
      storage.importAll(data, mode);
      session = null;
      alert(t("data.loaded"));
      dataScreen();
    } catch (error) {
      alert(t("data.failed", { file: file.name, error: error instanceof Error ? error.message : String(error) }));
    }
  };
  on(".import-merge", "click", () => void load("merge"));
  on(".import-replace", "click", () => void load("replace"));
  on(".back", "click", () => titleScreen());
}

// ---------------------------------------------------------------- the camera panel

const BONES = [
  [5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [0, 5], [0, 6],
];

/** A phone: the same screens as in style.css. */
const PHONE = matchMedia("(max-width: 640px), (max-height: 500px)");
/** What the miniature of the camera must not cover: what the player reads or taps. */
const READ_OR_TAPPED = [
  ".top", ".pause-button", ".prompt-wrap", ".option",
  ".flash-top", ".flash-status", ".flash .prompt", ".flash-answer .answer", ".flash-grades", ".flash-next", ".flash-done",
  ".coach-card", ".coach-skip", ".coach-tip",
].join(", ");
const placer = new InsetPlacer();
/** What the place was made for: the fight and the screen. */
let placedFor: { fight: unknown; width: number; height: number; players: number } | null = null;
let panelPlacedAt = 0;

/**
 * In a fight, the flashcards and "How to box", the miniature of the camera goes where it covers neither what the
 * player reads or taps nor, if there is room, the boxers (see inset.ts). It looks again a few times a second, as the
 * card and the answers change with the question, but moves only if it would be in the way. In the dialogs the camera
 * covers the screen (see style.css).
 */
function placePanel(big: boolean): void {
  if (big || !panel.classList.contains("visible")) {
    // NOTE: The placer keeps the place, so that the miniature comes back to it after a pause.
    for (const property of ["left", "top", "width"]) {
      panel.style.removeProperty(property);
    }
    panel.classList.remove("placed");
    panelPlacedAt = 0;
    return;
  }
  const width = window.innerWidth;
  const height = window.innerHeight;
  const players = vision.players;
  const anew = placedFor === null || placedFor.fight !== fight || placedFor.width !== width || placedFor.height !== height || placedFor.players !== players;
  const at = performance.now();
  if (!anew && at - panelPlacedAt < 100) {
    return;
  }
  panelPlacedAt = at;
  if (anew) {
    placedFor = { fight, width, height, players };
    placer.reset();
  }
  const obstacles: Rect[] = [];
  document.querySelectorAll<HTMLElement>(`#hud :is(${READ_OR_TAPPED})`).forEach((el) => {
    const r = el.getBoundingClientRect();
    if (r.width > 0 && r.height > 0) {
      // NOTE: As it is laid out, not as it pops up or shakes just now (that goes about its middle); an answer with
      // room to grow, as it does when it is the right one.
      const grown = el.classList.contains("option") ? 1.06 : 1;
      const x = (r.left + r.right) / 2;
      const y = (r.top + r.bottom) / 2;
      const w = (el.offsetWidth * grown) / 2;
      const h = (el.offsetHeight * grown) / 2;
      obstacles.push({ left: x - w, top: y - h, right: x + w, bottom: y + h });
    }
  });
  const rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
  // NOTE: Two players share the picture, each in a half of it: it is bigger for them.
  const two = players > 1;
  const biggest = Math.min((PHONE.matches ? 14 : two ? 20 : 16) * rem, 0.46 * width, (0.46 * height) / 0.75);
  const useful = Math.min((PHONE.matches ? (two ? 8 : 6) : two ? 12 : 9) * rem, biggest);
  const widths: number[] = [];
  for (let w = biggest; w > useful; w -= rem / 2) {
    widths.push(w);
  }
  widths.push(useful);
  for (let w = useful - rem / 2; w >= 5 * rem; w -= rem / 2) {
    widths.push(w);
  }
  const figures = arena.figuresInFight(fight instanceof Coach ? "coach" : "fight");
  const place = placer.place({ width, height, obstacles, figures, widths, useful, aspect: 240 / 320, margin: 8 });
  // NOTE: Without any room, it does not show: it never covers an answer.
  panel.classList.toggle("placed", place !== null);
  if (place !== null) {
    panel.style.left = `${place.x}px`;
    panel.style.top = `${place.y}px`;
    panel.style.width = `${place.w}px`;
  }
}

function drawPanel(): void {
  const active = vision.state !== "off";
  const dialog = fight === null || fight.paused;
  // NOTE: While "How to box" places the player, the camera covers the screen too, but they box rather than point.
  const big = dialog || (fight instanceof Coach && fight.bigCamera);
  panel.classList.toggle("visible", active && (fight !== null || screen.classList.contains("visible")));
  // NOTE: In the dialogues the camera covers the whole screen, see-through, behind them: the player points at what they see.
  panel.classList.toggle("full", big);
  panel.classList.toggle("placing", big && !dialog);
  document.body.classList.toggle("camera-behind", active && dialog && panel.classList.contains("visible"));
  placePanel(big);
  if (!active) {
    return;
  }
  const w = big ? window.innerWidth : 320;
  const h = big ? window.innerHeight : 240;
  if (panel.width !== w || panel.height !== h) {
    panel.width = w;
    panel.height = h;
  }
  const g = panel.getContext("2d")!;
  const pose = vision.latest;
  const fw = vision.video.videoWidth || pose?.width || 640;
  const fh = vision.video.videoHeight || pose?.height || 480;
  // NOTE: The part of the camera picture to show: while pointing, the reach of the hand, through which the cursor
  // moves, so that the hand is right under it; else all of it (cut to the shape of the screen when it covers it).
  let view: Reach = { x0: 0, y0: 0, w: fw, h: fh };
  if (dialog && pointer.reach !== null) {
    view = pointer.reach;
  } else if (big) {
    const aspect = w / h;
    view = fw / fh > aspect ? { x0: (fw - fh * aspect) / 2, y0: 0, w: fh * aspect, h: fh } : { x0: 0, y0: (fh - fw / aspect) / 2, w: fw, h: fw / aspect };
  }
  const pixel = view.w / w;
  g.save();
  g.clearRect(0, 0, w, h);
  // NOTE: Mirrored, so that the player sees themselves as in a mirror.
  g.translate(w, 0);
  g.scale(-1, 1);
  g.scale(w / view.w, h / view.h);
  g.translate(-view.x0, -view.y0);
  if (vision.video.readyState >= 2) {
    g.globalAlpha = big ? 1 : 0.75;
    g.drawImage(vision.video, 0, 0, fw, fh);
    g.globalAlpha = 1;
  }
  // NOTE: The skeleton of each player, in their color while two play.
  for (let player = 0; player < vision.players; player++) {
    const k = vision.poseOf(player, 0.5);
    if (k === null || pose === null) {
      continue;
    }
    const sx = fw / pose.width;
    const sy = fh / pose.height;
    const two = vision.players > 1;
    g.lineWidth = 3 * pixel;
    g.strokeStyle = two ? PLAYER_COLORS[player] : "#7df9ff";
    g.shadowColor = two ? PLAYER_COLORS[player] : "#00e5ff";
    g.shadowBlur = 8;
    for (const [a, b] of BONES) {
      if (k[a * 3 + 2] < 0.3 || k[b * 3 + 2] < 0.3) continue;
      g.beginPath();
      g.moveTo(k[a * 3] * sx, k[a * 3 + 1] * sy);
      g.lineTo(k[b * 3] * sx, k[b * 3 + 1] * sy);
      g.stroke();
    }
    g.fillStyle = two ? "#ffffff" : "#ff3355";
    for (const i of [9, 10]) {
      if (k[i * 3 + 2] < 0.3) continue;
      g.beginPath();
      g.arc(k[i * 3] * sx, k[i * 3 + 1] * sy, 9 * pixel, 0, Math.PI * 2);
      g.fill();
    }
    g.shadowBlur = 0;
  }
  if (pose?.heads && pose.hands && now() - pose.timestamp < 0.5) {
    // NOTE: While pointing: the head and the hands which YOLOX sees.
    const sx = fw / pose.width;
    const sy = fh / pose.height;
    const draw = (flat: number[], color: string) => {
      g.strokeStyle = color;
      g.lineWidth = 3 * pixel;
      for (let i = 0; i + 4 < flat.length; i += 5) {
        g.strokeRect(flat[i] * sx, flat[i + 1] * sy, (flat[i + 2] - flat[i]) * sx, (flat[i + 3] - flat[i + 1]) * sy);
      }
    };
    draw(pose.heads, "#7df9ff");
    draw(pose.hands, "#ffd23f");
  }
  g.restore();

  const size = big ? Math.round(h * 0.045) : 28;
  g.textAlign = "center";
  /** Write a label at the bottom, around x, shrunk to fit `room` across. */
  const write = (text: string, color: string, x: number, room = w * 0.94) => {
    g.font = `900 ${size}px 'Arial Black', Impact, sans-serif`;
    const fitted = Math.max(8, Math.floor(size * Math.min(1, room / Math.max(1, g.measureText(text).width))));
    g.font = `900 ${fitted}px 'Arial Black', Impact, sans-serif`;
    g.lineWidth = fitted / 4.5;
    g.strokeStyle = "rgba(0,0,0,0.8)";
    g.strokeText(text, x, h - size * 0.6);
    g.fillStyle = color;
    g.fillText(text, x, h - size * 0.6);
  };
  if (vision.players > 1 && !vision.pointing && vision.state === "running") {
    // NOTE: Two players: a line down the middle, and the state of each under their own half (the first on the left).
    g.strokeStyle = "rgba(255,255,255,0.7)";
    g.lineWidth = Math.max(2, w / 160);
    g.setLineDash([w / 40, w / 60]);
    g.beginPath();
    g.moveTo(w / 2, 0);
    g.lineTo(w / 2, h);
    g.stroke();
    g.setLineDash([]);
    for (let player = 0; player < 2; player++) {
      const [label, color] = panelLabel(player);
      write(`${player + 1} · ${label}`, color === "#ffffff" ? PLAYER_COLORS[player] : color, ((player * 2 + 1) * w) / 4, w * 0.46);
    }
    return;
  }
  const [label, color] = panelLabel(0);
  write(label, color, w / 2);
}

/** The colors of the two players: the left one red, the right one blue (also in style.css). */
const PLAYER_COLORS = ["#ff4d6a", "#4d8dff"];

/** What the camera panel says about a player, and in which color. */
function panelLabel(player: number): [string, string] {
  if (vision.state !== "running") {
    return [vision.state === "failed" ? t("camera.label.no_camera") : t("camera.label.loading"), "#ffb74d"];
  }
  if (vision.players > 1 && !vision.pointing ? vision.poseOf(player) === null : !vision.seesPlayer) {
    return [t("camera.label.step_in"), "#ffb74d"];
  }
  const last = lastMoves[player];
  if (last && now() - last.at < 0.9) {
    const name = last.move.name;
    return [(PUNCHES as readonly string[]).includes(name) ? punchLabel(name as Punch) : name.replace("_", " ").toUpperCase(), "#ffd23f"];
  }
  const f = framings[player].framing;
  if (!vision.pointing && f !== "ok" && f !== "none") {
    return [t(`framing.label.${f}`), "#ffb74d"];
  }
  if (vision.pointing) {
    return [point !== null ? t("camera.label.pointing") : t("camera.label.raise_hand"), "#ffffff"];
  }
  return [t("camera.label.ready"), "#ffffff"];
}

// ---------------------------------------------------------------- pointing with a hand

// NOTE: In the dialogues the player points with a raised hand (YOLOX finds the
// hands); in the fight they box (the pose). The cursor sticks to the nearest
// button, and holding it there clicks.
const pointer = new HandPointer();
const sticky = new StickyTargets<HTMLElement>((el) => el.getBoundingClientRect());
// NOTE: The cursor is a boxing glove, with a ring around it which fills up as the click comes.
const cursor = document.createElement("div");
cursor.className = "hand-cursor";
cursor.innerHTML = `
  <div class="ring"></div>
  <svg class="glove" viewBox="0 0 100 100" aria-hidden="true">
    <defs>
      <radialGradient id="glove-shine" cx="0.38" cy="0.3" r="0.75">
        <stop offset="0" stop-color="#ff9aab" />
        <stop offset="0.45" stop-color="#e5173f" />
        <stop offset="1" stop-color="#6e0016" />
      </radialGradient>
    </defs>
    <rect x="31" y="66" width="38" height="26" rx="6" fill="#f4f4f4" stroke="#9a9a9a" stroke-width="2" />
    <path d="M38 72 L62 86 M62 72 L38 86" stroke="#b0b0b0" stroke-width="2.5" />
    <path d="M29 70 C13 60 12 30 28 17 C41 6 67 6 78 19 C89 32 87 57 73 70 Z" fill="url(#glove-shine)" stroke="#4a000e" stroke-width="2.5" />
    <path d="M30 62 C16 58 14 42 22 36 C29 31 37 36 37 44 C37 50 34 56 30 62 Z" fill="url(#glove-shine)" stroke="#4a000e" stroke-width="2.5" />
    <ellipse cx="46" cy="24" rx="13" ry="6" fill="#fff" opacity="0.55" transform="rotate(-18 46 24)" />
  </svg>`;
document.body.appendChild(cursor);
let pointedMessage: unknown = null;
let point: Point | null = null;
let hovered: HTMLElement | null = null;

function clickTargets(): HTMLElement[] {
  return [...document.querySelectorAll<HTMLElement>("#screen.visible button:not(:disabled), #hud .pause.visible button")].filter(
    (el) => el.offsetWidth > 0 && el.offsetHeight > 0,
  );
}

function updatePointing(dt: number): void {
  pointer.aspect = window.innerWidth / Math.max(1, window.innerHeight);
  // NOTE: Where the players step back before a fight, the camera follows their poses, to see whether they stand well; a
  // hand still raised presses nothing there.
  const dialog = fight === null ? screen.classList.contains("visible") && screen.querySelector(".stand-screen") === null : fight.paused;
  vision.setPointing(vision.state !== "off" && dialog);
  const message = vision.latest;
  if (!vision.pointing) {
    point = null;
    pointer.reset();
  } else if (message !== null && message !== pointedMessage && message.heads !== null && message.hands !== null) {
    pointedMessage = message;
    point = pointer.update(message.timestamp, message.heads, message.hands);
  } else if (message === null || now() - message.timestamp > 0.5) {
    point = null;
  }
  const x = point === null ? null : point.x * window.innerWidth;
  const y = point === null ? null : point.y * window.innerHeight;
  const clicked = sticky.update(dt, x, y, clickTargets());
  const stuck = sticky.stuck;
  if (hovered !== stuck) {
    hovered?.classList.remove("hand-hover");
    stuck?.classList.add("hand-hover");
    // NOTE: A long list scrolls the button under the hand into view.
    stuck?.scrollIntoView({ block: "nearest", behavior: "smooth" });
    hovered = stuck;
  }
  stuck?.style.setProperty("--dwell", String(sticky.progress));
  cursor.classList.toggle("visible", x !== null);
  cursor.classList.toggle("stuck", stuck !== null);
  if (x !== null && y !== null) {
    // NOTE: Stuck, the cursor sits on the button: it is clear what holding still will click.
    const r = stuck?.getBoundingClientRect();
    const at = r === undefined ? { x, y } : { x: (r.left + r.right) / 2, y: (r.top + r.bottom) / 2 };
    cursor.style.transform = `translate(${at.x}px, ${at.y}px)`;
    cursor.style.setProperty("--dwell", String(sticky.progress));
  }
  if (clicked !== null) {
    clicked.classList.remove("hand-hover");
    hovered = null;
    sound.unlock();
    clicked.click();
  }
}

// ---------------------------------------------------------------- the loop

let previous = performance.now();
let statusTimer = 0;
function frame(time: number): void {
  const dt = Math.min(0.05, (time - previous) / 1000);
  previous = time;
  if (!(window as any).freeze && !editor.isOpen) {
    fight?.update();
    arena.update(dt);
  }
  updatePointing(dt);
  updateFraming();
  drawPanel();
  statusTimer += dt;
  if (statusTimer > 0.5) {
    statusTimer = 0;
    vision.onStatus(vision.state, vision.statusText());
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

window.addEventListener("keydown", (e) => {
  if (e.code === "Escape" && editor.isOpen) {
    // NOTE: Nothing of the editor has the focus (else the editor handles the key itself).
    editor.close();
    titleScreen();
    return;
  }
  if (e.code !== "Escape" || fight !== null || !screen.classList.contains("visible")) {
    return;
  }
  const back = screen.querySelector<HTMLButtonElement>(".back, .levels-button");
  back?.click();
});

if (import.meta.env.DEV) {
  (window as any).vision = vision;
}

async function boot(): Promise<void> {
  // NOTE: The rigged figures of the boxers; until they are loaded (or if they fail), the boxers are drawn of plain parts.
  try {
    await loadBoxerModels(`${import.meta.env.BASE_URL}models/boxers/`);
    arena.rebuildBoxers();
  } catch (error) {
    console.warn("Could not load the figures of the boxers.", error);
  }
  figuresDone = true;
  // NOTE: On the first start (and when the library grows), the decks of the library come in by themselves.
  try {
    await installMissing(storage);
  } catch (error) {
    console.warn("Could not load the library.", error);
  }
  if (screen.querySelector(".decks-screen") !== null) {
    playMode === "single" ? decksScreen() : duelDecksScreen();
  }
  // NOTE: For the screenshots of the development: ?demo=fight starts a fight at once (&deck=<index>&level=<index>);
  // ?demo=flashcards the flashcards (&deck=<index>).
  const params = new URLSearchParams(location.search);
  const demo = params.get("demo");
  if (demo === "pose") {
    // NOTE: Step the boxers by hand from the console: lb.arena.player.play("hook_left"); lb.step(0.05).
    hide();
    arena.setCamera("fight");
    (window as any).lb = { arena, step: (dt: number) => arena.update(dt) };
  } else if (demo === "fight" && storage.decks.length > 0) {
    (window as any).lb = { arena, get fight() { return fight; } };
    const s = storage.lastSession() ?? storage.createSession("Demo");
    s.input = "keys";
    session = s;
    startFight(shown(storage.decks[Number(params.get("deck") ?? 0)] ?? storage.decks[0]), Number(params.get("level") ?? 0));
  } else if (demo === "flashcards" && storage.decks.length > 0) {
    (window as any).lb = { arena, get fight() { return fight; } };
    const s = storage.lastSession() ?? storage.createSession("Demo");
    s.input = "keys";
    session = s;
    startFlashcards(shown(storage.decks[Number(params.get("deck") ?? 0)] ?? storage.decks[0]));
  } else if (demo === "coach" && storage.decks.length > 0) {
    (window as any).lb = { arena, get fight() { return fight; } };
    const s = storage.lastSession() ?? storage.createSession("Demo");
    s.input = params.get("input") === "camera" ? "camera" : "keys";
    session = s;
    const deck = shown(storage.decks[0]);
    startCoach(() => levelsScreen(deck), () => levelsScreen(deck));
  } else if (demo === "deck" && storage.decks.length > 0) {
    // NOTE: ?demo=deck the choice of the levels or the flashcards (&deck=<index>); &screen=levels or &screen=flashcards opens one.
    const s = storage.lastSession() ?? storage.createSession("Demo");
    s.input = "keys";
    session = s;
    const deck = shown(storage.decks[Number(params.get("deck") ?? 0)] ?? storage.decks[0]);
    const next = params.get("screen");
    (next === "levels" ? levelsScreen : next === "flashcards" ? flashcardsScreen : modeScreen)(deck);
  } else if (demo === "editor") {
    openEditor();
  }
}

titleScreen();
void boot();
