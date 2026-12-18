// The messages between the game and the vision worker.

export type ToWorker =
  | { type: "init"; base: string; origin: number }
  /** The camera itself, frame by frame, where the browser can hand it to a worker. */
  | { type: "stream"; frames: ReadableStream<VideoFrame> }
  | { type: "frame"; image: VideoFrame | ImageBitmap; timestamp: number }
  | { type: "reset" }
  /** Whether the player points at the buttons (the menus): then YOLOX finds the head and the hands instead of the pose. */
  | { type: "pointing"; on: boolean }
  /** The moves which may fire (the punches of the level), or null for all. */
  | { type: "moves"; names: string[] | null }
  /** How many box: one in the whole picture, or two, each in a half of it (see playerRegion in pose.ts). */
  | { type: "players"; count: 1 | 2 };

export interface PoseMessage {
  type: "pose";
  timestamp: number;
  width: number;
  height: number;
  /**
   * The pose of each player (one or two): 17 key points as x, y, score in pixels of the frame (not mirrored), or null
   * if the player is not seen; all null while pointing.
   */
  poses: (number[] | null)[];
  /** The moves, each of a player (the index into poses). */
  moves: { time: number; name: string; probability: number; player: number }[];
  /** While pointing: the heads and the hands of YOLOX, each as x0, y0, x1, y1, score in pixels of the frame; else null. */
  heads: number[] | null;
  hands: number[] | null;
  milliseconds: number;
  /** Whether each player is followed from frame to frame. */
  tracking: boolean[];
}

/** The parameters of a text of the catalog (see i18n.ts). */
export type TextParams = Record<string, string | number>;

// NOTE: The worker does not know the language of the page: it sends the keys of the texts of the catalog (i18n/), and
// the page translates them with t(key, params).
export type FromWorker =
  | { type: "status"; key: string }
  | { type: "ready"; threads: number; backend: "webgpu" | "wasm" }
  | { type: "want" }
  | PoseMessage
  | { type: "error"; key: string; params: TextParams };
