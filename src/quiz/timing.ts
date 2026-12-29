// The time to answer adapts to the player: it follows how fast they answer
// right, with room to spare, shrinks as they get quicker and grows when the
// clock beats them. The camera needs more time than the keys: the classifier
// sees a punch only once it is thrown, a few tenths of a second late. Every
// deck keeps its own timing, since a deck of single letters is read faster
// than one of sentences.
//
// A deck may give extra seconds to read its cards (`extraSeconds`), always on
// top of the time which adapts. They are no part of the timing, so that the
// limits below, the saved timings and the quick (critical) punches stay as
// they are without them.

export type InputMode = "camera" | "keys";

export interface Timing {
  /** The smoothed time of the right answers, in seconds. */
  reaction: number;
  /** The time to answer now, in seconds, without the extra seconds of the deck. */
  limit: number;
}

/** The extra seconds of the quizzes for the school ("Mensch und Umwelt"), whose questions are long to read. */
export const QUIZ_EXTRA_SECONDS = 6;

/** The most extra seconds of a deck. */
export const MAX_EXTRA_SECONDS = 60;

/** The extra seconds typed into a field, within the bounds; none for an empty or a broken one. */
export function typedExtraSeconds(typed: string): number {
  const seconds = Number(typed);
  return Number.isFinite(seconds) ? Math.min(MAX_EXTRA_SECONDS, Math.max(0, seconds)) : 0;
}

const BOUNDS: Record<InputMode, { min: number; max: number; start: number; slack: number }> = {
  camera: { min: 2.2, max: 20, start: 8, slack: 0.8 },
  keys: { min: 1.2, max: 18, start: 7, slack: 0.4 },
};

export function initialTiming(mode: InputMode): Timing {
  const b = BOUNDS[mode];
  return { reaction: b.start / 1.6, limit: b.start };
}

/** Adapt the timing after an answer (`seconds` is how long it took; null on a timeout). */
export function adaptTiming(timing: Timing, mode: InputMode, right: boolean, seconds: number | null): Timing {
  const b = BOUNDS[mode];
  let { reaction, limit } = timing;
  if (seconds === null) {
    // NOTE: Too slow: give clearly more time, at once.
    reaction = Math.max(reaction, limit / 1.6);
    limit = limit * 1.2;
  } else if (right) {
    reaction = reaction * 0.75 + seconds * 0.25;
    const target = reaction * 1.5 + b.slack;
    // NOTE: Shrink gently, but grow at once when the right answers came late.
    limit = target < limit ? limit * 0.85 + target * 0.15 : target;
  } else {
    // NOTE: A wrong answer under pressure: ease off a little.
    limit = limit * 1.05;
  }
  return { reaction, limit: Math.min(b.max, Math.max(b.min, limit)) };
}
