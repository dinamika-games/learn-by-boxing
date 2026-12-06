// Learn by Boxing: the screens (the sessions, the decks, the levels, the fight
// and its result, the data), the camera panel, and the loop which drives the
// arena. The editor of the decks is in editor/editor.ts.

import "./style.css";
import { poolCards, type Deck } from "./content/model";
import { escapeHtml, plainText } from "./content/sanitize";
import { contactLink } from "./contact";
import { Editor } from "./editor/editor";
import { download, pickBytes, pickFile } from "./editor/files";
import { AnkiRefused, loadSql, readAnkiPackage, type AnkiImport } from "./content/anki";
import { installMissing, loadLibrary, type LibraryEntry } from "./library";
import { PUNCHES, PUNCH_LABELS, keyHelp, punchesOf, type Punch } from "./quiz/punches";
import { Arena } from "./game/arena";
import { Sound } from "./game/audio";
import { OPPONENTS, PLAYER_LOOKS, opponentOf } from "./game/characters";
import { Fight, type FightResult } from "./game/fight";
import { Flashcards } from "./game/flashcards";
import { reviewCards, reviewCounts } from "./quiz/review";
import { Storage, progressOf, recordWin, type DeckProgress, type Session } from "./storage";
import { VisionClient, now, type Move } from "./vision/client";
import { HandPointer, StickyTargets, type Point, type Reach } from "./vision/pointer";

const storage = new Storage();
const sound = new Sound();
const vision = new VisionClient();
const arena = new Arena(document.getElementById("stage")!, PLAYER_LOOKS, OPPONENTS[0].looks);
const screen = document.getElementById("screen")!;
const panel = document.getElementById("camera-panel") as HTMLCanvasElement;
const editor = new Editor(document.getElementById("editor")!, storage, () => titleScreen());

storage.onSaveError = (message) => alert(message);

let session: Session | null = null;
/** What is played: a fight (multiple choice) or the flashcards. */
let fight: Fight | Flashcards | null = null;
let lastMove: { move: Move; at: number } | null = null;

vision.onMove = (move) => {
  lastMove = { move, at: now() };
  fight?.move(move);
};
vision.onStatus = () => {
  document.querySelectorAll<HTMLElement>(".vision-status").forEach((el) => (el.textContent = visionText()));
};

function visionText(): string {
  if (vision.state === "running") {
    const on = vision.backend === "webgpu" ? "GPU" : "CPU";
    return vision.seesPlayer ? `Camera: I see you · ${vision.rate.toFixed(0)} poses/s on the ${on}` : "Camera: step in front, the whole body in the picture";
  }
  return vision.status || "Camera off";
}

window.addEventListener("pointerdown", () => sound.unlock());
window.addEventListener("keydown", () => sound.unlock());

/** The countdown to the next level on the result screen, if any. */
let autoNext = 0;
const AUTO_NEXT_SECONDS = 15;

/**
 * Show a screen; with backdrop, over the picture of the arena instead of the 3D one.
 * NOTE: Only our own markup goes in here: every name and title in it is escaped, and the content of the cards is never
 * part of it (the fight renders the cards as sanitized nodes).
 */
function show(html: string, backdrop = false): void {
  clearInterval(autoNext);
  editor.close();
  screen.innerHTML = html;
  screen.classList.add("visible");
  document.body.classList.toggle("backdrop", backdrop);
}

function hide(): void {
  clearInterval(autoNext);
  document.body.classList.remove("backdrop");
  screen.classList.remove("visible");
  screen.replaceChildren();
}

function on(selector: string, event: string, handler: (el: HTMLElement, e: Event) => void): void {
  screen.querySelectorAll<HTMLElement>(selector).forEach((el) => el.addEventListener(event, (e) => handler(el, e)));
}

const stars = (n: number) => "★".repeat(n) + "☆".repeat(3 - n);

// ---------------------------------------------------------------- the title

function titleScreen(): void {
  vision.stop();
  arena.setCamera("menu");
  const last = storage.lastSession();
  show(`
    <div class="title-screen">
      <h1>LEARN BY BOXING</h1>
      <p class="tagline">Punch the right answer.</p>
      <div class="menu">
        ${last ? `<button class="primary continue">Continue as ${escapeHtml(last.name)}</button>` : ""}
        <button class="${last ? "" : "primary"} sessions">${last ? "Sessions" : "Start"}</button>
        <button class="edit">Edit the decks</button>
        <button class="data">Back up &amp; restore</button>
      </div>
      <p class="small">Works offline. The camera picture stays on this computer; everything is saved in this browser.</p>
      <p class="small host">To host Learn by Boxing for your school, write to <span class="contact-slot"></span>.</p>
    </div>`);
  screen.querySelector(".contact-slot")?.replaceWith(contactLink());
  on(".continue", "click", () => openSession(last!));
  on(".sessions", "click", () => sessionsScreen());
  on(".edit", "click", () => openEditor());
  on(".data", "click", () => dataScreen());
}

function openEditor(): void {
  vision.stop();
  hide();
  editor.open();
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
          <span>${played} deck${played === 1 ? "" : "s"} · ${s.totals.wins} wins</span>
          <small>${new Date(s.updated).toLocaleString()}</small>
        </button>
        <button class="delete" title="Delete">🗑</button>
      </div>`;
    })
    .join("");
  show(`
    <div class="panel-screen">
      <h2>Sessions</h2>
      <p class="small">Every player has their own session, with their own progress.</p>
      <form class="new-session">
        <input name="name" maxlength="24" placeholder="Your boxer name" autocomplete="off" />
        <button class="primary" type="submit">New session</button>
      </form>
      <div class="session-list">${rows || '<p class="small">No sessions yet: name your boxer above.</p>'}</div>
      <button class="back">Back</button>
    </div>`);
  screen.querySelector<HTMLInputElement>("input")!.focus();
  on(".new-session", "submit", (form, e) => {
    e.preventDefault();
    const name = (form.querySelector("input") as HTMLInputElement).value;
    openSession(storage.createSession(name || "Boxer"));
  });
  on(".session-row .open", "click", (el) => openSession(storage.session(el.parentElement!.dataset.id!)!));
  on(".session-row .delete", "click", (el) => {
    const s = storage.session(el.parentElement!.dataset.id!)!;
    if (confirm(`Delete the session of ${s.name}, with all its progress?`)) {
      storage.deleteSession(s.id);
      sessionsScreen();
    }
  });
  on(".back", "click", () => titleScreen());
}

function openSession(s: Session): void {
  session = s;
  storage.touch(s);
  const deck = storage.deck(s.deckId);
  if (deck !== null) {
    levelsScreen(deck);
  } else {
    decksScreen();
  }
}

// ---------------------------------------------------------------- the decks

function decksScreen(): void {
  const s = session!;
  vision.stop();
  arena.setCamera("menu");
  const cards = storage.decks
    .map((deck) => {
      const progress = s.progress[deck.id];
      const won = progress === undefined ? 0 : deck.levels.filter((l) => (progress.stars[l.id] ?? 0) > 0).length;
      return `
      <button class="deck" data-id="${escapeHtml(deck.id)}">
        <b>${escapeHtml(deck.title)}</b>
        <span>${deck.levels.length} level${deck.levels.length === 1 ? "" : "s"} · ${won} won</span>
        <small>${escapeHtml(deck.description.slice(0, 140))}</small>
      </button>`;
    })
    .join("");
  show(`
    <div class="panel-screen wide decks-screen">
      <h2>${escapeHtml(s.name)}: pick a deck</h2>
      <div class="decks">${cards || '<p class="small">No decks yet: load some from the library, or make your own in the editor.</p>'}</div>
      <div class="menu row">
        <button class="library">Load decks from the library</button>
        <button class="anki">Import from Anki</button>
        <button class="edit">Edit the decks</button>
        <button class="back">Sessions</button>
      </div>
    </div>`, true);
  on(".deck", "click", (el) => {
    const deck = storage.deck(el.dataset.id!)!;
    s.deckId = deck.id;
    storage.touch(s);
    levelsScreen(deck);
  });
  on(".library", "click", () => libraryScreen(() => decksScreen()));
  on(".anki", "click", () => void ankiScreen());
  on(".edit", "click", () => openEditor());
  on(".back", "click", () => sessionsScreen());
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
  show(`<div class="panel-screen"><h2>Import from Anki</h2><p>Reading ${escapeHtml(file.name)}…</p></div>`);
  let imported: AnkiImport;
  try {
    imported = await readAnkiPackage(file.bytes, await loadSql());
  } catch (error) {
    const refused = error instanceof AnkiRefused;
    show(`
      <div class="panel-screen anki-screen">
        <h2>Not imported</h2>
        ${
          refused
            ? `<p>${escapeHtml(file.name)} uses features of Anki which Learn by Boxing does not have. So that nothing is lost on the way, it is not imported at all:</p>
               <ul class="problems">${(error as AnkiRefused).problems.map((p) => `<li>${escapeHtml(p)}</li>`).join("")}</ul>`
            : `<p>${escapeHtml(error instanceof Error ? error.message : String(error))}</p>`
        }
        <p class="small">Covered: notes whose cards show a field on the front and a field on the back (Basic, Basic and reversed), with text and pictures, and the progress of Anki's default scheduler (SM-2).</p>
        <button class="back">Back</button>
      </div>`);
    on(".back", "click", back);
    return;
  }
  const there = imported.decks.filter((d) => storage.deck(d.id) !== undefined);
  if (there.length > 0 && !confirm(`Import ${there.map((d) => `"${d.title}"`).join(", ")} again? Its cards, and the progress of their flashcards, are replaced by those from Anki.`)) {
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
      <h2>Imported from Anki</h2>
      <p>${imported.decks.map((d) => `<b>${escapeHtml(d.title)}</b>`).join(", ")}: ${imported.fresh + imported.started} cards, ${imported.started} of them with their progress, ${imported.fresh} new.</p>
      ${saved ? "" : `<p class="unlocked">The storage of the browser is full: the decks may be lost when the page closes. Delete some decks, or export a backup.</p>`}
      <p class="small">Learn them in the flashcards of each deck, or box them in its levels.</p>
      <button class="primary back">Decks</button>
    </div>`);
  on(".back", "click", back);
}

async function libraryScreen(back: () => void): Promise<void> {
  show(`<div class="panel-screen"><h2>Library</h2><p>Loading…</p></div>`);
  let entries: LibraryEntry[];
  try {
    entries = await loadLibrary();
  } catch (error) {
    show(`<div class="panel-screen"><h2>Library</h2><p>Could not load the library: ${escapeHtml(String(error))}</p><button class="back">Back</button></div>`);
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
          <small>${storage.decks.some((d) => d.id === e.id) ? "Loaded · load again to reset it" : "Not loaded yet"}</small>
        </button>
      </div>`,
    )
    .join("");
  show(`
    <div class="panel-screen">
      <h2>Library</h2>
      <p class="small">Load a deck to play it and to change it in the editor.</p>
      <div class="session-list">${rows}</div>
      <button class="back">Back</button>
    </div>`);
  on(".open", "click", async (el) => {
    const entry = entries[Number(el.dataset.index)];
    if (storage.decks.some((d) => d.id === entry.id) && !confirm(`Load "${entry.title}" again? Your changes to it are lost (the progress stays).`)) {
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
      alert(`Could not load the deck: ${String(error)}`);
    }
  });
  on(".back", "click", back);
}

// ---------------------------------------------------------------- the levels

function levelsScreen(deck: Deck): void {
  const s = session!;
  arena.setCamera("menu");
  const progress = progressOf(s, deck.id);
  progress.opened = Math.min(Math.max(1, progress.opened), Math.max(1, deck.levels.length));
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
        <span class="vs">vs ${escapeHtml(opponent.looks.name)} · ${level.choices} choices</span>
        <span class="stars">${!playable ? "No cards yet" : open ? stars(won) : "Win level " + i + " to open"}</span>
      </button>`;
    })
    .join("");
  const counts = [...new Set(deck.levels.map((l) => l.choices))];
  const keys =
    counts.length === 1
      ? keyHelp(counts[0])
      : "Q, E = the left and the right hook; A, D = the uppercuts (in a level of 6 answers: A, D = the jabs; Z, C = the uppercuts)";
  show(`
    <div class="panel-screen wide levels-screen">
      <div class="levels-head">
        <h2>${escapeHtml(s.name)} · ${escapeHtml(deck.title)}</h2>
        <div class="tabs input">
          <button class="tab ${s.input === "camera" ? "active" : ""}" data-input="camera">📷 Box with the camera</button>
          <button class="tab ${s.input === "keys" ? "active" : ""}" data-input="keys">⌨ Keys / touch</button>
        </div>
      </div>
      <p class="how">${
        s.input === "camera"
          ? `Stand 2.5–3 m from the camera, whole body in the picture. Throw a <b>hook</b>, an <b>uppercut</b> or a <b>jab</b> with your <b>left</b> or <b>right</b> hand: each punch picks one answer. <span class="vision-status">${escapeHtml(visionText())}</span>`
          : `${escapeHtml(keys)} (or 1–6, or tap the answer).`
      } Time to answer now: <b>${progress.timing[s.input].limit.toFixed(1)} s</b> (it adapts to you).</p>
      ${flashcardsButton(deck, progress)}
      <div class="levels">${cards}</div>
      <div class="menu row">
        <button class="back">Decks</button>
      </div>
    </div>`, true);
  on(".tab[data-input]", "click", (el) => {
    s.input = el.dataset.input as Session["input"];
    storage.touch(s);
    if (s.input === "keys") {
      vision.stop();
    }
    levelsScreen(deck);
  });
  on(".level.open", "click", (el) => startFight(deck, Number(el.dataset.index)));
  on(".flashcards-bar", "click", () => startFlashcards(deck));
  on(".back", "click", () => decksScreen());
}

// ---------------------------------------------------------------- the flashcards

function flashcardsButton(deck: Deck, progress: DeckProgress): string {
  const cards = reviewCards(deck);
  const c = reviewCounts(cards, progress.review, progress.reviewDay, Date.now());
  // NOTE: Beside the fights (multiple choice), the same cards as flashcards: no answers to choose from, the player grades themselves.
  return `
      <button class="flashcards-bar ${c.fresh + c.learning + c.review > 0 ? "due" : ""}" ${cards.length > 0 ? "" : "disabled"}>
        <span class="icon">🃏</span>
        <span class="what"><span><b>Flashcards</b> · all ${cards.length} cards of the deck, as in Anki</span><small>Recall the answer, then: <b>uppercut</b> = Good · <b>hook</b> = Hard · <b>jab</b> = Again, show me</small></span>
        <span class="counts">${cards.length === 0 ? "No cards yet" : `<span class="fresh">${c.fresh} new</span><span class="due">${c.learning} learning</span><span class="later">${c.review} to review</span>`}</span>
      </button>`;
}

function startFlashcards(deck: Deck): void {
  const s = session!;
  hide();
  arena.setOpponent(opponentOf(0, deck.levels.length).looks);
  // NOTE: All the punches count: the uppercuts, the hooks and the jabs grade the cards.
  vision.setMoves(PUNCHES);
  vision.reset();
  fight = new Flashcards(arena, sound, s, progressOf(s, deck.id), deck, () => storage.touch(s), () => {
    fight?.dispose();
    fight = null;
    storage.touch(s);
    arena.player.resetPose();
    arena.opponent.resetPose();
    levelsScreen(deck);
  });
  fight.start();
}

// ---------------------------------------------------------------- the fight

function startFight(deck: Deck, index: number): void {
  const s = session!;
  const opponent = opponentOf(index, deck.levels.length);
  if (poolCards(deck, index).length === 0) {
    levelsScreen(deck);
    return;
  }
  hide();
  arena.setOpponent(opponent.looks);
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
  levelsScreen(deck);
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
      <h2>${result.won ? "YOU WIN!" : "YOU LOSE"}</h2>
      ${result.won ? `<div class="big-stars">${stars(result.stars)}</div>` : ""}
      <p>${result.hits} hits · ${result.misses} misses · best combo ${result.bestCombo}</p>
      ${opened ? `<p class="unlocked">Level ${index + 2} is open: ${escapeHtml(levels[index + 1].title)}</p>` : ""}
      ${!result.won ? "<p>What you missed comes back more often. Get up and go again!</p>" : ""}
      <div class="menu">
        ${hasNext ? `<button class="primary next">Next level <span class="countdown">(${AUTO_NEXT_SECONDS})</span></button>` : ""}
        <button class="${hasNext ? "" : "primary"} again">${result.won ? "Fight again" : "Rematch"}</button>
        <button class="levels-button">Levels</button>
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
    levelsScreen(deck);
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
      <h2>Back up &amp; restore</h2>
      <p>Everything (${decks} deck${decks === 1 ? "" : "s"} and ${sessions} session${sessions === 1 ? "" : "s"}, ${(size / 1024).toFixed(0)} kB) is saved in this browser only.
      Save it to a file to keep it safe, or to take it to another computer.</p>
      <div class="menu">
        <button class="primary export">Save everything to a file</button>
        <button class="import-merge">Load a file: add to what is here</button>
        <button class="import-replace">Load a file: replace everything</button>
        <button class="back">Back</button>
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
      if (mode === "replace" && !confirm("Replace all the decks and sessions here with those of the file?")) {
        return;
      }
      storage.importAll(data, mode);
      session = null;
      alert("Loaded.");
      dataScreen();
    } catch (error) {
      alert(`Could not load ${file.name}: ${error instanceof Error ? error.message : String(error)}`);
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

function drawPanel(): void {
  const active = vision.state !== "off";
  const dialog = fight === null || fight.paused;
  panel.classList.toggle("visible", active && (fight !== null || screen.classList.contains("visible")));
  // NOTE: In the dialogues the camera covers the whole screen, see-through, behind them: the player points at what they see.
  panel.classList.toggle("full", dialog);
  document.body.classList.toggle("camera-behind", active && dialog && panel.classList.contains("visible"));
  if (!active) {
    return;
  }
  const w = dialog ? window.innerWidth : 320;
  const h = dialog ? window.innerHeight : 240;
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
  } else if (dialog) {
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
    g.globalAlpha = dialog ? 1 : 0.75;
    g.drawImage(vision.video, 0, 0, fw, fh);
    g.globalAlpha = 1;
  }
  if (pose?.keypoints && now() - pose.timestamp < 0.5) {
    const sx = fw / pose.width;
    const sy = fh / pose.height;
    const k = pose.keypoints;
    g.lineWidth = 3 * pixel;
    g.strokeStyle = "#7df9ff";
    g.shadowColor = "#00e5ff";
    g.shadowBlur = 8;
    for (const [a, b] of BONES) {
      if (k[a * 3 + 2] < 0.3 || k[b * 3 + 2] < 0.3) continue;
      g.beginPath();
      g.moveTo(k[a * 3] * sx, k[a * 3 + 1] * sy);
      g.lineTo(k[b * 3] * sx, k[b * 3 + 1] * sy);
      g.stroke();
    }
    for (const [i, color] of [
      [9, "#ff3355"],
      [10, "#ff3355"],
    ] as const) {
      if (k[i * 3 + 2] < 0.3) continue;
      g.fillStyle = color;
      g.beginPath();
      g.arc(k[i * 3] * sx, k[i * 3 + 1] * sy, 9 * pixel, 0, Math.PI * 2);
      g.fill();
    }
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

  let label = vision.pointing ? (point !== null ? "POINTING" : "RAISE A HAND") : "READY";
  let color = "#ffffff";
  if (vision.state !== "running") {
    label = vision.state === "failed" ? "NO CAMERA" : "LOADING…";
    color = "#ffb74d";
  } else if (!vision.seesPlayer) {
    label = "STEP IN FRONT";
    color = "#ffb74d";
  } else if (lastMove && now() - lastMove.at < 0.9) {
    label = PUNCH_LABELS[lastMove.move.name as Punch] ?? lastMove.move.name.replace("_", " ").toUpperCase();
    color = "#ffd23f";
  }
  const size = dialog ? Math.round(h * 0.045) : 28;
  g.font = `900 ${size}px 'Arial Black', Impact, sans-serif`;
  g.textAlign = "center";
  g.lineWidth = size / 4.5;
  g.strokeStyle = "rgba(0,0,0,0.8)";
  g.strokeText(label, w / 2, h - size * 0.6);
  g.fillStyle = color;
  g.fillText(label, w / 2, h - size * 0.6);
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
  const dialog = fight === null ? screen.classList.contains("visible") : fight.paused;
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
  drawPanel();
  statusTimer += dt;
  if (statusTimer > 0.5) {
    statusTimer = 0;
    vision.onStatus(vision.state, vision.status);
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
  // NOTE: On the first start (and when the library grows), the decks of the library come in by themselves.
  try {
    await installMissing(storage);
  } catch (error) {
    console.warn("Could not load the library.", error);
  }
  if (screen.querySelector(".decks-screen") !== null) {
    decksScreen();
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
    startFight(storage.decks[Number(params.get("deck") ?? 0)] ?? storage.decks[0], Number(params.get("level") ?? 0));
  } else if (demo === "flashcards" && storage.decks.length > 0) {
    (window as any).lb = { arena, get fight() { return fight; } };
    const s = storage.lastSession() ?? storage.createSession("Demo");
    s.input = "keys";
    session = s;
    startFlashcards(storage.decks[Number(params.get("deck") ?? 0)] ?? storage.decks[0]);
  } else if (demo === "editor") {
    openEditor();
  }
}

titleScreen();
void boot();
