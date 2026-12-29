# Learn by Boxing

![A fight in the hiragana deck: a kana shows up in the middle with four readings, one on each punch; the player throws the punch of the right one in front of the webcam, the boxer throws it too, lands a critical hit and a combo, and wins two levels, while the camera in the top left shows the player with the face blurred](docs/gameplay.gif)

> **▶ Play: <https://dinamika-games.github.io/learn-by-boxing/>**
>
> Open it in a browser with a webcam (a laptop, or an iPad) and allow the camera. Nothing to install. No webcam? Play with the keys or by touch.

Learn anything by boxing: a question shows up with its answers, each on a punch; throw the right punch in front of the webcam.

A card shows up — a word, a letter, a sum, a picture — with 2, 4 or 6 answers, one on each punch:

| Answers | Punches |
|---|---|
| 2 | left hook, right hook |
| 4 | the hooks, and the left and right uppercut |
| 6 | the hooks, the uppercuts, and the left and right jab |

Throw the right punch in time, and your boxer lands it on the opponent; pick wrong or too late, and you take one on the chin, and see the right answer.
Beat the opponent to win the level and open the next one. A deck with a single level, such as the quizzes for the school, starts its fight as soon as you pick it. Before a fight, the two touch gloves in greeting; at the end of a fight, the referee steps between the two and raises the hand of the winner.

* **How to box:** before the first fight with the camera, the game teaches the punches: where to stand, then each of the six punches in turn (your boxer shows it, you throw it until the camera has recognized it twice; a wrong punch says what it was and how to tell the two apart), then all six mixed.
  It opens by itself once for every player, and again with "How to box" on the screens of the decks and of the levels; every step can be skipped (Enter, the button, or the pause with Escape), and after 30 s without a recognized punch it moves on by itself.
* **Motion controls:** stand 2.5–3 m in front of the webcam, with your whole body in the picture, and really throw the punches.
  The camera tells you to **step closer**, **step back** or **move to the middle** (`src/vision/framing.ts`): the classifier measures everything in units of the torso, which was 0.25–0.6 of the height of the picture in the recordings it was trained on, with the head and the hips in the picture.
  In a fight, the picture of the camera stays in sight as a miniature, to see whether you stand right: as big as the screen has room for, and never over the question or its answers; it covers a part of the boxers only where there is no other room (`src/inset.ts`).
  RTMO finds you, RTMPose-t follows you on every frame, and a trained move classifier (XGBoost) recognizes the hooks, the uppercuts and the jabs.
  The networks run on the graphics card where the browser offers WebGPU, else on the CPU.
  WebGPU is off by default in Chrome on Linux: enable `chrome://flags/#enable-unsafe-webgpu` and `chrome://flags/#enable-vulkan`.
* In the menus, you point with a raised hand instead: the glove cursor sticks to the nearest button; hold it there for a second to press it.
  Without a camera, use the keys (Q/E for the hooks, A/D for the uppercuts, and in a level of 6 answers A/D for the jabs and Z/C for the uppercuts; or 1–6), or tap the answers.
* **On a phone**, the screens have a layout of their own, upright or sideways: the menus fill the screen, the levels are a list, and in a fight the card is at the top and the answers are at the bottom, where your thumbs are. Without a keyboard, the ❚❚ button in the corner pauses.
* **A deck with a single level** has no level to choose: picking the deck starts its fight, for one player and for two, and the fight ends back at the decks.
  With the camera, the game first waits until everyone has stepped back to where they box (`StandingBy` in `src/vision/framing.ts`): it starts by itself once all stand well for a moment, or after 10 s in the picture, or with "Start".
  What the screens of the levels offer is on the screen of the decks: the camera or the keys (the session remembers the choice) and "How to box" on top, and the opponent, the best stars and the flashcards on the deck itself.
  A deck without cards, or with too few different answers, says so instead of starting.
* **The time to answer adapts to you**, per deck: it shrinks as you answer quickly and grows when the clock beats you.
  A deck with long questions can give extra seconds to read, always on top of that time (the quizzes for the school give 6).
* **The cards you miss come back more often**, and a level can mix in the cards of the levels before it.
* **Two players** box each other, or together against the computer, side by side in front of the camera: player 1 on the left, player 2 on the right.
  The camera picture is split down the middle, and each player boxes in their own half (`playerRegion` in `src/vision/pose.ts`): the vision finds and follows one player in each half, each with a move classifier of their own, and loses a player who strays far into the half of the other.
  An opened session asks how to play it:
  * **one player**, against the opponents of the levels (as above);
  * **two players: sparring**: boxer 1 against boxer 2. Both answer every card; once both did (or the time is up), every right answer lands a punch on the other, the quicker first. Which answer a player picked shows only then, so that the other can not copy it;
  * **two players: together**: the two share one boxer, boxer 1 of the session, against the opponents of the levels. The first of the two who punches decides the answer for both: right, and their boxer lands it on the opponent; wrong (or too late), and the opponent lands one on their boxer. The game shows who decided, and at the end how many each got right and wrong.

  The two play the levels the session opened; the levels open only in the fights of one player.
  Every player keeps their own stats of the cards and timing; the time to answer is the longer of the two, and the cards either has trouble with come more often.
  Without a camera, player 1 uses Q/E and A/D (and Z/C), player 2 U/O and J/L (and M/.) or the number pad.
* **Sessions:** every session has its own name and its own progress, so a class can share one computer.
  A session has two boxers, each with their own name, the male or the female figure, and the colors of the hair, the shorts, the gloves and the shoes: a new session picks the first; before two players spar, both are picked side by side, each turning in their panel (drag to turn by hand; 🎨 by a boxer changes one later); before they play together, just the boxer they share, with the names of both players.
  Boxer 1 boxes alone and opens the levels; then the two can spar or play together in them.
  A fight starts only once the figures of the boxers are loaded and, with the camera, the pose models run ("Loading…" until then).

## Languages

The menus, the fights, the flashcards, "How to box" and the editor are in English, العربية (Arabic, right to left), Bosanski / Hrvatski / Srpski, Deutsch, Español, Français, हिन्दी (Hindi), Italiano, 日本語, 한국어, Português, Русский (Russian), Shqip, Türkçe and 中文 (simplified).
The game starts in the language of the browser (else English); 🌐 on the title screen changes it.
A deck is in the language its author wrote it in, and may carry translations into other languages (see the editor below): the game shows it in its own language if the deck has it, else in English, else as written.
The progress is the same in every language of a deck.

The texts are in `i18n/<code>.json`, English (`en.json`) first: a key and its text, with `{placeholders}`; a text which depends on a number has a form per plural category of its language (`.one`, `.few`, `.other`, …, as `Intl.PluralRules` picks), and only the keys ending in `_html` may hold `<b>`, `<i>`, `<code>` and `<br>`.
`i18n/notes/notes.json` explains some texts to the translators.
All the languages but English are drafts made with Claude and checked by Claude; they still need a review by native speakers (`"status"` in each file).
`test/i18n.test.ts` checks that every language has every text, with the same placeholders, the plural forms it needs, and no other markup.
To add a text: put it in `en.json`, use it with `t()`, `th()` (in markup) or `tn()` (with a count) from `src/i18n.ts`, and add it to every language.

## Decks, levels and cards

The content is organized in **decks** (a subject, e.g. "Capitals of Europe"), each of **levels** (the sub-decks, played one after another), each of **cards**.
A card has a **prompt**, its right **answer**, and optionally **wrong answers** of its own (the look-alikes and the typical mistakes); the game shows those first and fills the other punches with the answers of the other cards of the level.

The library comes with a few decks: hiragana and katakana (row by row, then the dakuten, the combinations and whole words), the times tables (2, then 4, then 6 answers), the capitals of Europe, and the flags of the world (the flag is shown, the country is the answer; the flags are small SVG pictures inside the deck, drawn for it, so it works offline).
And quizzes of "Mensch und Umwelt" (NMG, Lehrplan 21) for the primary school in the canton of Zurich, three of 60 questions per grade, in English, German, French, Bosnian/Croatian/Serbian, Albanian, Turkish, Italian, Spanish and Russian (the languages besides English and German are drafts made with Claude): each is one level, open from the start, made for sparring; the questions are in `scripts/mu-source/` (no famous people as answers).
They are loaded on the first start; load them again from the library to reset them.

### Flashcards

Beside the fights (multiple choice), every deck has **flashcards**, as in Anki: the prompt shows and you recall the answer; any punch shows it, and then you grade how well you knew it with a punch: an **uppercut** is *Good*, a **hook** *Hard*, a **jab** *Again* (you did not know it).
The wrong answers of the cards play no part.
The cards are scheduled as Anki's default scheduler (SM-2) with its default options: the learning steps of 1 and 10 minutes, a day to graduate, the ease of 250% (Hard: 120% and −15% of the ease; Again: −20% and relearning for 10 minutes), the fuzz of the intervals, 20 new cards and 200 reviews a day, a day starting at 4 am, and its order (the learning cards due, then the reviews with the new cards among them, then learning ahead by 20 minutes).
The progress is kept per player and deck (`src/quiz/review.ts`).

### Import from Anki

"Import from Anki" (on the screen of the decks) reads a package of Anki (`.apkg`, as shared on AnkiWeb or exported from Anki or AnkiDroid, or a whole collection, `.colpkg`), in the old and in the new format: each deck with cards becomes a deck (in levels of 20 cards), and the progress of its cards becomes the progress of its flashcards.
Only the basic features are covered, and a package which uses any other is **refused as a whole**, with the list of what it uses, so that nothing is lost on the way:

* covered: the note types whose cards show a field on the front and the front and a field on the back ("Basic", "Basic (and reversed card)"), text and pictures (kept in the deck, at most 250 KB each and 3 MB in all), and the new, learning, review, relearning and buried cards of the default scheduler;
* refused: cloze deletions, type-in answers, conditional or styled templates, fields which no card shows, sounds and videos, LaTeX and MathJax, pictures from the web, suspended cards, filtered decks, and the memory states of FSRS.

`test/data/anki/` holds packages made with Anki's own library (`make.py`) for the tests: one of each refused feature, in both formats.

**The editor** (mouse and keyboard; "Edit the decks" on the title screen) makes and changes the decks:

* the decks, their levels (2, 4 or 6 answers; whether they mix in the levels before them) and their cards, each with a live preview;
* the extra time to answer of a deck, in seconds, for cards which take longer to read: always on top of the time which adapts to the player;
* the prompts and the answers are HTML: plain text, formatting (`<b>`, `<sub>`, `<ruby>`, …), tables, and images by URL, as an inline data URL (`data:image/svg+xml;base64,…` keeps a drawing tiny), or from a file (shrunk and kept in the deck);
* "Add many cards…" takes lines of `prompt; answer; wrong; wrong…`, or rows pasted from a spreadsheet;
* **translations**: "Texts in" above the form picks the deck as written or one of its translations (or adds one, by its language code, e.g. `de`); then the fields hold the texts of the translation and show those as written as their placeholders, and what a translation leaves empty shows as written in the game. The language of the deck ("Language of the prompts") must be set first;
* every deck **exports and imports as JSON or as HTML**: the HTML is a page of its own with a table per level (one card a row: the prompt, the answer, then the wrong answers), which opens in any browser, prints, and imports back; a page with tables written in any other editor imports too (`<h1>` for the title, `<h2>` before each table for the level, `data-choices="6"` on a table for 6 answers).
  The extra seconds to read a card are `extraSeconds` in the JSON and `data-extra-seconds` on the `<article data-learn-by-boxing="deck">` in the HTML (0 to 60).
  The translations follow the deck on the page, each an `<article data-learn-by-boxing="translation" lang="de">` with the same tables, row for row.

### Safety of the content

Decks come from anyone, so their HTML is never trusted.
It is sanitized with an allowlist (`src/content/sanitize.ts`) when it is imported, typed, loaded from the storage, and again whenever it is shown:
it is parsed in an inert document, and a new tree is built of the allowed elements and attributes only — no `<script>`, no event handlers, no links, frames, forms, SVG or MathML, no `javascript:` or other URLs but `http(s)` and inline images (raster, or SVG: an SVG only as the source of an `<img>`, where the browser runs none of its scripts and loads nothing it links), and only harmless CSS properties (no positioning, no `url()`).
The screen gets the built nodes themselves, never a string to parse again (no mutation XSS).
Behind it, the built page has a Content Security Policy which runs only its own scripts, and every card is clipped to its own box.

Images by URL load from their site while you play (without a referrer); images from a file work offline.

## Storage

Everything — the decks and the sessions — is kept in the browser (localStorage), on this computer only.
"Back up & restore" saves all of it to one file, and loads such a file on another computer (adding to what is there, or replacing it).
The storage of a browser holds about 5 MB: link large images by URL rather than embedding them.

**No other network access.**
The models, ONNX Runtime and the sounds are served with the game, and the webcam images are processed in memory and never leave your computer.

## Hosting

To host Learn by Boxing for your school, contact marko at ristin dot ch.

It is a static site: serve `dist/` from any web server.
Send the headers `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` for the vision to run on several threads (without them it runs on one, slower).
The webcam needs `localhost` or HTTPS.

## Running

```
npm install
npm run dev        # http://localhost:5173
```

`npm run build` puts the game in `dist/`; `npm run preview` serves it.

## Development

* `npm test` runs the tests: the sanitizer against the known XSS tricks, the import and export, the storage, the questions, and the parity tests of the vision.
* `npm run typecheck` checks the types.
* `npm run decks` makes the decks of the library (`public/decks/`) anew, from `scripts/make-decks.ts` (the kana come from `scripts/kana-source/`, the quizzes of "Mensch und Umwelt" from `scripts/mu-source/`).
* Pushing a tag `v*` tests and builds the game, attaches it as a zip to the GitHub Release and deploys it to GitHub Pages.
* `dev/moves/`: the tools to record the punches and to train the move classifier, in Python (see [dev/moves/README.md](dev/moves/README.md)).
* `dev/recording/`: to record yourself playing on GNOME (Wayland), e.g., for the GIF of the README, with the browser maximized (not in full screen): `python3 dev/recording/record_screen.py ~/Videos/learn-by-boxing.mkv 240` (Mutter's ScreenCast API and GStreamer: `apt install python3-gi gstreamer1.0-pipewire gstreamer1.0-plugins-ugly`; Ctrl+C stops earlier), then `dev/recording/make_gif.sh` cuts the GIF out of it, the face blurred (see the script for the bits of `docs/gameplay.gif`).
* `?demo=fight&deck=0&level=0` starts a fight at once; `?demo=flashcards&deck=0` the flashcards; `?demo=deck&deck=0` the choice of the levels or the flashcards of a deck (`&screen=levels` or `&screen=flashcards` opens one); `?demo=editor` opens the editor; `?demo=pose` lets you step the boxers from the console (`lb.arena.player.play("straight_left"); lb.step(0.05)`).

The code:

* `src/content/`: the decks (`model.ts`), the sanitizer, the import and export (`interchange.ts`), and the import from Anki (`anki.ts`; SQLite by [sql.js](https://github.com/sql-js/sql.js), zstd by [fzstd](https://github.com/101arrowz/fzstd), zip by [fflate](https://github.com/101arrowz/fflate), loaded only to import).
* `src/quiz/`: the punches of the answers, the questions, the adaptive timing, and the scheduling of the flashcards (`review.ts`).
* `src/editor/`: the editor.
* `src/game/`: the arena, the boxers (faceted polygons, posed by inverse kinematics), the sounds, the fight, the duel of two players (`duel.ts`) and the flashcards.
* `src/vision/`: the pose estimation and the move classifier; they run in a web worker.
* `src/storage.ts`: the decks and the sessions in the browser; `src/library.ts`: the decks which come with the game.
* `public/models/`: the models, with their licenses (RTMO, RTMPose and YOLOX: Apache-2.0).
* `public/models/boxers/`: the figures of the boxers, Quaternius' "Universal Base Characters" ([quaternius.itch.io](https://quaternius.itch.io/universal-base-characters), CC0), rigged and posed by the game; `dev/models/prepare.py` makes them from the pack: simplified to a tenth of their triangles (meshoptimizer, through gltf-transform) and with coarse textures, for a low-poly, pixelated look.
* `public/sounds/punches/`: the hits, made by `dev/sounds/make_punches.py` of the CC0 packs "Punch" by qubodup ([opengameart.org](https://opengameart.org/content/punch)) and "37 hits/punches" by Independent.nu ([opengameart.org](https://opengameart.org/content/37-hitspunches)): a blow plays one of five, at random and pitched a little each time, a heavier one (a crack over a thump) for a critical one. The bell, the crowd and the rest are synthesized.
