// @vitest-environment jsdom
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { deckFromFile, deckFromHtml, deckFromJson, deckToHtml, deckToJson, readDeck, readSession } from "../src/content/interchange";
import { deckLanguages, hasOneLevel, levelProblems, localized, newCard, newDeck, newLevel, poolCards, shownLanguage, wellFilled, withFreshIds, type Deck } from "../src/content/model";
import { plainText } from "../src/content/sanitize";
import { keyMap, punchesOf, rowsOf } from "../src/quiz/punches";
import { Quiz, makeQuestion, recordAnswer } from "../src/quiz/quiz";
import { QUIZ_EXTRA_SECONDS, adaptTiming, initialTiming } from "../src/quiz/timing";
import { STORAGE_KEY, Storage, newProgress, openedLevels, progressOf, recordWin, type KeyValue } from "../src/storage";

function memory(): KeyValue & { data: Map<string, string> } {
  const data = new Map<string, string>();
  return { data, getItem: (k) => data.get(k) ?? null, setItem: (k, v) => void data.set(k, v) };
}

function sampleDeck(): Deck {
  const deck = newDeck("Capitals");
  deck.levels[0].choices = 4;
  deck.levels[0].cards = [
    { id: "ch", prompt: "Switzerland", answer: "Bern", wrong: ["Zürich", "Geneva"] },
    { id: "de", prompt: "Germany", answer: "Berlin", wrong: ["Munich"] },
    { id: "fr", prompt: "France", answer: "Paris", wrong: [] },
    { id: "it", prompt: "<b>Italy</b>", answer: '<img src="https://example.org/rome.png" alt="Rome">', wrong: [] },
  ];
  return deck;
}

/** The sample deck, written in English, translated into German (the second card left out) and French (only its title). */
function translatedDeck(): Deck {
  const deck = sampleDeck();
  deck.lang = "en";
  const level = deck.levels[0];
  deck.translations = {
    de: {
      title: "Hauptstädte",
      description: "Welche Stadt?",
      levels: { [level.id]: "Stufe eins" },
      cards: {
        ch: { prompt: "Schweiz", answer: "Bern", wrong: ["Zürich", "Genf"] },
        fr: { prompt: "Frankreich", answer: "", wrong: [] },
      },
    },
    fr: { title: "Capitales", description: "", levels: {}, cards: {} },
  };
  return deck;
}

const LIBRARY = join(__dirname, "..", "public", "decks");

describe("punches", () => {
  it("maps 2, 4 and 6 choices onto the hooks, the uppercuts and the jabs", () => {
    expect(punchesOf(2)).toEqual(["hook_left", "hook_right"]);
    expect(punchesOf(4)).toEqual(["hook_left", "hook_right", "uppercut_left", "uppercut_right"]);
    expect(punchesOf(6)).toEqual(["hook_left", "hook_right", "uppercut_left", "uppercut_right", "straight_left", "straight_right"]);
    // NOTE: The jabs sit between the hooks and the uppercuts.
    expect(rowsOf(6)).toEqual([[0, 1], [4, 5], [2, 3]]);
  });

  it("puts the keys where the answers are", () => {
    expect(keyMap(4)).toMatchObject({ KeyQ: 0, KeyE: 1, KeyA: 2, KeyD: 3, Digit4: 3 });
    expect(keyMap(4).KeyZ).toBeUndefined();
    expect(keyMap(6)).toMatchObject({ KeyQ: 0, KeyE: 1, KeyA: 4, KeyD: 5, KeyZ: 2, KeyC: 3, Digit6: 5 });
    expect(keyMap(2)).toEqual({ KeyQ: 0, KeyE: 1, Numpad7: 0, Numpad9: 1, Digit1: 0, Digit2: 1 });
  });
});

describe("quiz", () => {
  it("asks the right answer, the card's own wrong answers first, then those of the other cards", () => {
    const deck = sampleDeck();
    const others = deck.levels[0].cards.map((c) => c.answer);
    for (let i = 0; i < 50; i++) {
      const q = makeQuestion(deck.levels[0].cards[0], others, 4);
      expect(q.options).toHaveLength(4);
      expect(q.options[q.answer]).toBe("Bern");
      expect(new Set(q.options).size).toBe(4);
      expect(q.options).toEqual(expect.arrayContaining(["Zürich", "Geneva"]));
    }
    for (let i = 0; i < 20; i++) {
      const q = makeQuestion(deck.levels[0].cards[0], others, 2);
      expect(q.options).toHaveLength(2);
      expect(["Zürich", "Geneva"]).toContain(q.options[1 - q.answer]);
    }
  });

  it("leaves slots empty when there are too few answers", () => {
    const deck = sampleDeck();
    const q = makeQuestion(deck.levels[0].cards[2], ["Paris", "Bern", "Paris "], 6);
    expect(q.options).toHaveLength(6);
    expect(q.options.filter((o) => o === null)).toHaveLength(4);
    expect(q.options[q.answer]).toBe("Paris");
  });

  it("asks the troublesome cards more often", () => {
    const deck = sampleDeck();
    // NOTE: Enough cards, since the last three asked are not asked again at once.
    for (let i = 0; i < 8; i++) deck.levels[0].cards.push({ id: `n${i}`, prompt: `Country ${i}`, answer: `City ${i}`, wrong: [] });
    const stats = {};
    for (let i = 0; i < 3; i++) recordAnswer(stats, "fr", false);
    const quiz = new Quiz(poolCards(deck, 0), stats, 4);
    const counts: Record<string, number> = {};
    for (let i = 0; i < 2000; i++) {
      const id = quiz.next().card.id;
      counts[id] = (counts[id] ?? 0) + 1;
    }
    expect(counts.fr).toBeGreaterThan(counts.de);
  });

  it("reviews the levels before, when the level says so", () => {
    const deck = sampleDeck();
    deck.levels.push({ id: "l2", title: "More", choices: 2, review: false, cards: [{ id: "es", prompt: "Spain", answer: "Madrid", wrong: ["Barcelona"] }] });
    expect(poolCards(deck, 1).map((p) => p.card.id)).toEqual(["es"]);
    deck.levels[1].review = true;
    expect(poolCards(deck, 1).map((p) => [p.card.id, p.own])).toEqual([["es", true], ["ch", false], ["de", false], ["fr", false], ["it", false]]);
  });

  it("tells the author what is missing", () => {
    const deck = sampleDeck();
    expect(levelProblems(deck, 0, plainText)).toEqual([]);
    deck.levels[0].choices = 6;
    expect(levelProblems(deck, 0, plainText)[0]).toMatch(/Too few different answers for 6 choices/);
    deck.levels[0].cards.push({ ...newCard(), prompt: "Spain" });
    expect(levelProblems(deck, 0, plainText)[0]).toMatch(/1 card\(s\) lack/);
  });
});

describe("a deck with a single level", () => {
  const card = (prompt: string, answer: string, wrong: string[] = []) => ({ ...newCard(), prompt, answer, wrong });
  const filled = () => {
    const deck = newDeck("Quiz");
    deck.levels[0].choices = 2;
    deck.levels[0].cards = [card("1 + 1", "2"), card("1 + 2", "3")];
    return deck;
  };

  it("is one with exactly one level", () => {
    const deck = filled();
    expect(hasOneLevel(deck)).toBe(true);
    deck.levels.push(newLevel());
    expect(hasOneLevel(deck)).toBe(false);
    expect(hasOneLevel({ ...deck, levels: [] })).toBe(false);
  });

  it("starts by itself only with enough cards and answers", () => {
    const deck = filled();
    expect(wellFilled(deck, 0)).toBe(true);
    // NOTE: A card half written is left out of the fight, and does not stop it.
    deck.levels[0].cards.push(card("1 + 3", ""));
    expect(wellFilled(deck, 0)).toBe(true);
    deck.levels[0].choices = 4;
    expect(wellFilled(deck, 0)).toBe(false);
    deck.levels[0].cards = [];
    expect(wellFilled(deck, 0)).toBe(false);
  });

  it("opens its second level if it was won before it got one, and closes none it still has", () => {
    const deck = filled();
    const progress = newProgress();
    expect(openedLevels(progress, deck)).toBe(1);
    expect(recordWin(progress, 0, deck.levels[0].id, 2, 1)).toBe(false);
    expect(openedLevels(progress, deck)).toBe(1);
    deck.levels.push(newLevel(), newLevel());
    expect(openedLevels(progress, deck)).toBe(2);
    expect(openedLevels({ ...progress, opened: 3 }, deck)).toBe(3);
    deck.levels.length = 1;
    expect(openedLevels({ ...progress, opened: 3 }, deck)).toBe(1);
  });
});

describe("timing", () => {
  it("shrinks for a quick player and grows on timeouts, within bounds", () => {
    let t = initialTiming("keys");
    for (let i = 0; i < 50; i++) t = adaptTiming(t, "keys", true, 0.5);
    expect(t.limit).toBeLessThan(2);
    expect(t.limit).toBeGreaterThanOrEqual(1.2);
    const before = t.limit;
    t = adaptTiming(t, "keys", false, null);
    expect(t.limit).toBeGreaterThan(before);
  });
});

describe("translations", () => {
  it("shows a deck in the language of the game if it has it, else in English, else as written", () => {
    const deck = translatedDeck();
    expect(deckLanguages(deck)).toEqual(["en", "de", "fr"]);
    expect(shownLanguage(deck, "de")).toBe("de");
    expect(shownLanguage(deck, "de-CH")).toBe("de");
    expect(shownLanguage(deck, "ja")).toBe("en");
    const japanese = { ...translatedDeck(), lang: "ja", translations: { de: translatedDeck().translations.de } };
    expect(shownLanguage(japanese, "it")).toBe("ja");
    expect(localized(deck, "ja")).toBe(deck);
  });

  it("takes the texts of the translation, and those as written where it leaves one out", () => {
    const deck = translatedDeck();
    const de = localized(deck, "de");
    expect(de.lang).toBe("de");
    expect([de.title, de.description, de.levels[0].title]).toEqual(["Hauptstädte", "Welche Stadt?", "Stufe eins"]);
    expect(de.levels[0].cards.map((c) => [c.id, c.prompt, c.answer, c.wrong])).toEqual([
      ["ch", "Schweiz", "Bern", ["Zürich", "Genf"]],
      ["de", "Germany", "Berlin", ["Munich"]],
      ["fr", "Frankreich", "Paris", []],
      ["it", "<b>Italy</b>", '<img src="https://example.org/rome.png" alt="Rome">', []],
    ]);
    const fr = localized(deck, "fr");
    expect([fr.title, fr.description, fr.levels[0].title]).toEqual(["Capitales", deck.description, deck.levels[0].title]);
    // NOTE: What is shown is a copy: the deck stays as it was.
    expect(deck.title).toBe("Capitals");
    expect(deck.levels[0].cards[0].prompt).toBe("Switzerland");
  });

  it("round-trips the translations through JSON and HTML", () => {
    const deck = translatedDeck();
    expect(deckFromJson(deckToJson(deck)).translations).toEqual(deck.translations);
    const back = deckFromHtml(deckToHtml(deck));
    expect(back.lang).toBe("en");
    expect(back.levels.flatMap((l) => l.cards)).toEqual(deck.levels.flatMap((l) => l.cards));
    expect(back.title).toBe("Capitals");
    expect(back.translations.de).toEqual(deck.translations.de);
    expect(back.translations.fr).toEqual({ ...deck.translations.fr, levels: { [deck.levels[0].id]: "" } });
  });

  it("reads the translations of a page written by hand, row by row", () => {
    const deck = deckFromHtml(`
      <html lang="en"><body>
      <h1>Animals</h1><h2>Pets</h2>
      <table><tr><td>dog</td><td>a pet</td></tr><tr><td>cat</td><td>a pet too</td></tr></table>
      <article data-learn-by-boxing="translation" lang="de">
        <h1>Tiere</h1><h2>Haustiere</h2>
        <table><tr><td>Hund</td><td>ein Haustier</td></tr><tr><td>Katze</td><td>auch ein Haustier</td></tr></table>
      </article>
      </body></html>`);
    expect(deck.levels).toHaveLength(1);
    expect(deck.levels[0].cards.map((c) => c.prompt)).toEqual(["dog", "cat"]);
    const de = localized(deck, "de");
    expect([de.title, de.levels[0].title]).toEqual(["Tiere", "Haustiere"]);
    expect(de.levels[0].cards.map((c) => [c.prompt, c.answer])).toEqual([["Hund", "ein Haustier"], ["Katze", "auch ein Haustier"]]);
  });

  it("keeps only translations into other languages, of the levels and the cards the deck has, sanitized", () => {
    const deck = readDeck({
      lang: "en",
      levels: [{ id: "l1", cards: [{ id: "c1", prompt: "a", answer: "b" }] }],
      translations: {
        de: { title: "T", levels: { l1: "Eins", gone: "x" }, cards: { c1: { prompt: "<script>x</script>A", answer: "B", wrong: "no" }, gone: { prompt: "x" } } },
        en: { title: "Its own language" },
        "../x": { title: "Not a language" },
      },
    });
    expect(Object.keys(deck.translations)).toEqual(["de"]);
    expect(deck.translations.de).toEqual({ title: "T", description: "", levels: { l1: "Eins" }, cards: { c1: { prompt: "A", answer: "B", wrong: [] } } });
    expect(readDeck({ levels: [] }).translations).toEqual({});
  });

  it("gives the translations of a copy the fresh ids", () => {
    const deck = translatedDeck();
    const copy = withFreshIds(deck);
    const [ch] = copy.levels[0].cards;
    expect(copy.translations.de.cards[ch.id]?.prompt).toBe("Schweiz");
    expect(copy.translations.de.levels[copy.levels[0].id]).toBe("Stufe eins");
    expect(copy.translations.de.cards.ch).toBeUndefined();
    expect(localized(copy, "de").levels[0].cards[0].prompt).toBe("Schweiz");
  });
});

describe("interchange", () => {
  it("round-trips a deck through JSON", () => {
    const deck = sampleDeck();
    const back = deckFromJson(deckToJson(deck));
    expect(back).toEqual({ ...deck, levels: deck.levels.map((l) => ({ ...l })) });
  });

  it("round-trips a deck through HTML", () => {
    const deck = sampleDeck();
    deck.levels.push({ id: "l2", title: "Two & <more>", choices: 6, review: true, cards: [{ id: "es", prompt: "Spain", answer: "Madrid", wrong: ["Barcelona", "H<sub>2</sub>O"] }] });
    deck.description = 'The "capitals" <of> Europe';
    const html = deckToHtml(deck);
    expect(html).not.toMatch(/<script/i);
    expect(html).toContain("Content-Security-Policy");
    const back = deckFromHtml(html);
    expect(back.title).toBe(deck.title);
    expect(back.id).toBe(deck.id);
    expect(back.description).toBe(deck.description);
    expect(back.levels.map((l) => [l.id, l.title, l.choices, l.review])).toEqual(deck.levels.map((l) => [l.id, l.title, l.choices, l.review]));
    expect(back.levels.flatMap((l) => l.cards)).toEqual(deck.levels.flatMap((l) => l.cards));
  });

  it("reads a table written by hand, and sanitizes it", () => {
    const deck = deckFromFile(`
      <html><head><title>Hand made</title><script>alert(1)</script></head><body>
      <h1>Animals <img src=x onerror=alert(1)></h1>
      <p>Say it in German.</p>
      <h2>Pets</h2>
      <table data-choices="2">
        <tr><th>English</th><th>German</th></tr>
        <tr><td>dog</td><td>der Hund</td><td>die Katze</td></tr>
        <tr><td onclick="alert(1)">cat</td><td>die Katze<script>alert(2)</script></td></tr>
        <tr><td>bird <table><tr><td>nested</td></tr></table></td><td>der Vogel</td></tr>
      </table>
      </body></html>`);
    expect(deck.title).toBe("Animals");
    expect(deck.description).toBe("Say it in German.");
    expect(deck.levels).toHaveLength(1);
    expect(deck.levels[0].title).toBe("Pets");
    expect(deck.levels[0].choices).toBe(2);
    expect(deck.levels[0].cards.map((c) => [c.prompt, c.answer, c.wrong])).toEqual([
      ["dog", "der Hund", ["die Katze"]],
      ["cat", "die Katze", []],
      ["bird <table><tbody><tr><td>nested</td></tr></tbody></table>", "der Vogel", []],
    ]);
  });

  it("keeps the extra seconds of a deck through JSON, HTML, a copy and another language", () => {
    for (const extraSeconds of [0, 2.5, 6]) {
      // NOTE: Also of a quiz for the school: 0 as written is no missing field.
      for (const id of ["capitals", "mu-grade-4-1"]) {
        const deck = { ...translatedDeck(), id, extraSeconds };
        expect(deckFromJson(deckToJson(deck)).extraSeconds).toBe(extraSeconds);
        expect(deckFromHtml(deckToHtml(deck)).extraSeconds).toBe(extraSeconds);
        expect(withFreshIds(deck).extraSeconds).toBe(extraSeconds);
        expect(localized(deck, "de").extraSeconds).toBe(extraSeconds);
      }
    }
  });

  it("bounds the extra seconds, and gives them to the quizzes from before them", () => {
    const read = (id: string, extraSeconds?: unknown) => readDeck({ id, title: "T", levels: [], extraSeconds }).extraSeconds;
    expect(read("d")).toBe(0);
    expect(read("d", "6")).toBe(0);
    expect(read("d", -3)).toBe(0);
    expect(read("d", 1e9)).toBe(60);
    expect(read("mu-grade-4-1")).toBe(QUIZ_EXTRA_SECONDS);
    expect(read("mu-grade-4-1", NaN)).toBe(QUIZ_EXTRA_SECONDS);
    const page = (id: string) => deckToHtml({ ...sampleDeck(), id }).replace(/ data-extra-seconds="[^"]*"/, "");
    expect(deckFromHtml(page("mu-grade-4-1")).extraSeconds).toBe(QUIZ_EXTRA_SECONDS);
    expect(deckFromHtml(page("capitals")).extraSeconds).toBe(0);
  });

  it("rejects what is no deck, and repairs what is damaged", () => {
    expect(() => deckFromFile("hello")).toThrow();
    expect(() => deckFromJson('{"title": "x"}')).toThrow(/no levels/);
    const deck = readDeck({
      id: "../../etc",
      title: 42,
      levels: [{ choices: 5, cards: [{ prompt: "<script>x</script>?", answer: ["no"], wrong: "no" }, null] }],
      created: "yesterday",
    });
    expect(deck.id).toMatch(/^[\w-]+$/);
    expect(deck.id).not.toBe("../../etc");
    expect(deck.title).toBe("Untitled deck");
    expect(deck.levels[0].choices).toBe(4);
    expect(deck.levels[0].title).toBe("Level 1");
    expect(deck.levels[0].cards[0]).toMatchObject({ prompt: "?", answer: "", wrong: [] });
    expect(deck.levels[0].cards[1]).toMatchObject({ prompt: "", answer: "", wrong: [] });
    expect(typeof deck.created).toBe("number");
  });

  it("makes fresh ids for a copy", () => {
    const deck = sampleDeck();
    const copy = withFreshIds(deck);
    expect(copy.id).not.toBe(deck.id);
    expect(copy.levels[0].cards[0].id).not.toBe("ch");
    expect(copy.levels[0].cards[0].wrong).not.toBe(deck.levels[0].cards[0].wrong);
  });

  const index = JSON.parse(readFileSync(join(LIBRARY, "index.json"), "utf8")) as { file: string; id: string }[];

  it("has the decks of the library", () => {
    expect(index.length).toBeGreaterThanOrEqual(4);
  });

  // NOTE: A test per deck, so that the decks can be tested in parallel (with -t).
  it.each(index)("reads the deck $id of the library, and every level can be played", (entry) => {
    const written = deckFromFile(readFileSync(join(LIBRARY, entry.file), "utf8"));
    expect(written.id).toBe(entry.id);
    expect(written.extraSeconds).toBe(entry.id.startsWith("mu-grade-") ? QUIZ_EXTRA_SECONDS : 0);
    // NOTE: Every language of a deck is played in full: a translation leaves no card out.
    for (const code of deckLanguages(written).length > 0 ? deckLanguages(written) : [""]) {
      const deck = localized(written, code);
      for (const texts of Object.values(written.translations)) {
        expect(Object.keys(texts.cards).sort()).toEqual(written.levels.flatMap((l) => l.cards.map((c) => c.id)).sort());
      }
      deck.levels.forEach((level, i) => {
        expect(levelProblems(deck, i, plainText), `${deck.title}: ${level.title}`).toEqual([]);
        const quiz = new Quiz(poolCards(deck, i), {}, level.choices);
        for (let n = 0; n < 30; n++) {
          const q = quiz.next();
          expect(q.options.every((o) => o !== null), `${deck.title}: ${level.title}`).toBe(true);
          expect(new Set(q.options).size).toBe(level.choices);
        }
      });
    }
  });
});

describe("storage", () => {
  it("names a session apart from its two boxers, and keeps their names, figures and colors", () => {
    const backend = memory();
    const storage = new Storage(backend);
    const s = storage.createSession("Saturday");
    expect(s.name).toBe("Saturday");
    expect(s.boxers.map((b) => b.name)).toEqual(["Boxer 1", "Boxer 2"]);
    expect(s.paired).toBe(false);
    expect(s.mode).toBe("single");
    // NOTE: The two tell apart by default.
    expect(s.boxers[0].colors).not.toEqual(s.boxers[1].colors);

    const colors = { hair: 0xe6c068, trunks: 0x1f4fd1, gloves: 0x111111, boots: 0xffd23f };
    s.boxers[0] = { name: "Ana", body: "female", colors, wins: 2 };
    s.boxers[1].name = "Ben";
    s.paired = true;
    s.mode = "sparring";
    progressOf(s, "deck", 1).stats.card = { seen: 3, correct: 1, trouble: 2 };
    storage.touch(s);

    const again = new Storage(backend).session(s.id)!;
    expect(again.name).toBe("Saturday");
    expect(again.boxers).toEqual([{ name: "Ana", body: "female", colors, wins: 2 }, { ...s.boxers[1] }]);
    expect(again.paired).toBe(true);
    expect(again.mode).toBe("sparring");
    expect(again.progress2.deck.stats.card).toEqual({ seen: 3, correct: 1, trouble: 2 });
    expect(again.progress.deck).toBeUndefined();
  });

  it("takes over a session from before the two boxers as the first boxer, named like the session", () => {
    const colors = { hair: 0xe6c068, trunks: 0x1f4fd1, gloves: 0x111111, boots: 0xffd23f };
    const old = readSession({ name: "Ana", body: "female", colors });
    expect(old.name).toBe("Ana");
    expect(old.boxers[0]).toEqual({ name: "Ana", body: "female", colors, wins: 0 });
    expect(old.boxers[1].name).toBe("Boxer 2");
    expect(old.paired).toBe(false);
    // NOTE: From before the choice of the figure: the male one, as they boxed.
    expect(readSession({ name: "Old" }).boxers[0].body).toBe("male");
    // NOTE: A color which is not one (from a backup made by hand, say) is the default, as are those of old sessions.
    const defaults = readSession({ name: "Old" }).boxers[0].colors;
    expect(readSession({ name: "Odd", colors: { hair: "red", trunks: -1, gloves: 0x1000000, boots: 1.5 } }).boxers[0].colors).toEqual(defaults);
    expect(readSession({ name: "Odd", boxers: [{ name: "X", body: "robot" }, "nonsense"] }).boxers.map((b) => [b.name, b.body])).toEqual([["X", "male"], ["Boxer 2", "male"]]);
    expect(readSession({ name: "Odd", mode: "war" }).mode).toBe("single");
  });

  it("keeps the decks and the sessions, and the progress per deck", () => {
    const backend = memory();
    const storage = new Storage(backend);
    const deck = sampleDeck();
    storage.putDeck(deck);
    const session = storage.createSession("  Ana  ");
    expect(session.name).toBe("Ana");
    const progress = progressOf(session, deck.id);
    expect(recordWin(progress, 0, deck.levels[0].id, 2, 3)).toBe(true);
    expect(recordWin(progress, 0, deck.levels[0].id, 1, 3)).toBe(false);
    storage.touch(session);

    const again = new Storage(backend);
    expect(again.decks).toHaveLength(1);
    expect(again.deck(deck.id)?.levels[0].cards[3].answer).toBe(deck.levels[0].cards[3].answer);
    expect(again.lastSession()?.name).toBe("Ana");
    expect(again.lastSession()?.progress[deck.id].stars[deck.levels[0].id]).toBe(2);
    expect(again.lastSession()?.progress[deck.id].opened).toBe(2);

    again.deleteDeck(deck.id);
    expect(again.lastSession()?.progress[deck.id]).toBeUndefined();
  });

  it("gives a quiz stored before the extra seconds its time, and keeps the progress", () => {
    const backend = memory();
    const timing = { camera: { reaction: 1, limit: 2.2 }, keys: { reaction: 0.5, limit: 1.2 } };
    const { extraSeconds: _, ...old } = { ...sampleDeck(), id: "mu-grade-4-1" };
    const session = { id: "s", name: "Ana", progress: { [old.id]: { opened: 1, stars: { quiz: 2 }, timing } } };
    backend.setItem(STORAGE_KEY, JSON.stringify({ app: "learn-by-boxing", decks: [old, { ...old, id: "other" }], sessions: [session] }));
    const storage = new Storage(backend);
    expect(storage.deck(old.id)!.extraSeconds).toBe(QUIZ_EXTRA_SECONDS);
    expect(storage.deck("other")!.extraSeconds).toBe(0);
    expect(storage.session("s")!.progress[old.id]).toMatchObject({ stars: { quiz: 2 }, timing });
    // NOTE: As the editor does after a change.
    storage.putDeck(storage.deck(old.id)!);
    expect(new Storage(backend).deck(old.id)!.extraSeconds).toBe(QUIZ_EXTRA_SECONDS);
  });

  it("sanitizes what it loads, as anything could have written to the storage", () => {
    const backend = memory();
    backend.setItem(
      STORAGE_KEY,
      JSON.stringify({
        app: "learn-by-boxing",
        decks: [{ id: "d", title: "T", levels: [{ cards: [{ prompt: '<img src=x onerror="alert(1)">x', answer: "<svg onload=alert(1)>" }] }] }],
        sessions: [{ id: "s", name: "<b>Bo</b>", input: "evil", progress: { d: { opened: 1e9, stats: { c: { seen: "x" } } } } }],
      }),
    );
    const storage = new Storage(backend);
    expect(storage.decks[0].levels[0].cards[0]).toMatchObject({ prompt: "x", answer: "" });
    const s = storage.session("s")!;
    expect(s.name).toBe("<b>Bo</b>");
    expect(s.input).toBe("camera");
    expect(s.progress.d.opened).toBe(500);
    expect(s.progress.d.stats.c.seen).toBe(0);
  });

  it("starts afresh on broken data, but keeps a copy of it", () => {
    const backend = memory();
    backend.setItem(STORAGE_KEY, "{broken");
    const storage = new Storage(backend);
    expect(storage.decks).toEqual([]);
    expect([...backend.data.keys()].some((k) => k.startsWith(`${STORAGE_KEY}-unreadable-`))).toBe(true);
  });

  it("exports everything and imports it, replacing or merging", () => {
    const a = new Storage(memory());
    a.putDeck(sampleDeck());
    a.createSession("Ana");
    const exported = JSON.parse(a.exportAll());

    const b = new Storage(memory());
    const own = newDeck("Mine");
    b.putDeck(own);
    b.importAll(exported, "merge");
    expect(b.decks.map((d) => d.title).sort()).toEqual(["Capitals", "Mine"]);
    expect(b.sessions().map((s) => s.name)).toEqual(["Ana"]);

    b.importAll(exported, "replace");
    expect(b.decks.map((d) => d.title)).toEqual(["Capitals"]);
    expect(() => b.importAll({ hello: 1 }, "replace")).toThrow(/no Learn by Boxing data/);
  });

  it("says when the storage is full", () => {
    const backend = memory();
    const storage = new Storage(backend);
    let message = "";
    storage.onSaveError = (m) => (message = m);
    backend.setItem = () => {
      throw new DOMException("full", "QuotaExceededError");
    };
    expect(storage.putDeck(sampleDeck())).toBe(false);
    expect(message).toMatch(/full/);
  });
});

describe("contact", () => {
  it("puts the address together only at run time", async () => {
    const { contactAddress } = await import("../src/contact");
    const address = contactAddress();
    expect(address).toMatch(/^[a-z]+@[a-z]+\.ch$/);
    expect(readFileSync(join(__dirname, "..", "src", "contact.ts"), "utf8")).not.toContain(address);
  });
});
