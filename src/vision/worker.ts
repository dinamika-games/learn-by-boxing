/// <reference lib="webworker" />
// The vision, off the main thread: RTMPose-t
// follows the player on every frame in the box of their last pose; RTMO finds
// the player at the start and whenever they were lost. Each pose goes to the
// move classifier, whose moves go back to the game.
//
// Two players each have a half of the picture, a tracker and a classifier of
// their own: RTMO finds each in their half, and a player who strays far into
// the half of the other is lost and found again.
//
// In the menus, the player points at the buttons: then YOLOX finds the head
// and the hands instead, on every frame, and the pose does not run.

// NOTE: The WebGPU build: it runs the networks on the graphics card where the browser offers WebGPU, else on the CPU (WebAssembly).
import * as ort from "onnxruntime-web/webgpu";
import { MoveClassifier, type MoveDescription } from "./moveClassifier";
import { inRegion, pickPlayer, playerRegion, poseNumbers, type Frame, type Pose } from "./pose";
import { RTMO_INPUT_SIZE, rtmoDecode, rtmoPreprocess } from "./rtmo";
import { RTMPOSE_HEIGHT, RTMPOSE_WIDTH, RtmPoseTracker } from "./rtmpose";
import { YOLOX_HEIGHT, YOLOX_WIDTH, YoloxClass, yoloxDecode, yoloxPreprocess } from "./yolox";
import type { FromWorker, TextParams, ToWorker } from "./protocol";

declare const self: DedicatedWorkerGlobalScope;

let rtmo: ort.InferenceSession | null = null;
/** A tracker and a classifier for each player (the second only once two play). */
const trackers: RtmPoseTracker[] = [];
const classifiers: MoveClassifier[] = [];
let players: 1 | 2 = 1;
let canvas: OffscreenCanvas | null = null;
let context: OffscreenCanvasRenderingContext2D | null = null;
let yolox: ort.InferenceSession | null = null;
const rtmoInput = new Float32Array(3 * RTMO_INPUT_SIZE * RTMO_INPUT_SIZE);
const yoloxInput = new Float32Array(3 * YOLOX_WIDTH * YOLOX_HEIGHT);
let pointing = false;
/** The moves which may fire (see MoveClassifier.setAllowed). */
let allowed: string[] | null = null;
const numbers = new Float32Array(51);

function post(message: FromWorker): void {
  self.postMessage(message);
}

/** An error the page shows, as a key of the catalog and its params (the page translates it). */
class TextError extends Error {
  constructor(
    readonly key: string,
    readonly params: TextParams = {},
  ) {
    super(key);
  }
}

function postError(error: unknown): void {
  if (error instanceof TextError) {
    post({ type: "error", key: error.key, params: error.params });
  } else {
    post({ type: "error", key: "vision.error", params: { message: error instanceof Error ? error.message : String(error) } });
  }
}

async function fetchBytes(url: string): Promise<Uint8Array> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new TextError("vision.could_not_load", { url, status: response.status });
  }
  return new Uint8Array(await response.arrayBuffer());
}

let backend: "webgpu" | "wasm" = "wasm";

/** Whether the browser gives us a real graphics card through WebGPU (not its software fallback). */
async function hasWebGpu(): Promise<boolean> {
  try {
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<{ info?: { isFallbackAdapter?: boolean } } | null> } }).gpu;
    const adapter = await gpu?.requestAdapter();
    return adapter != null && adapter.info?.isFallbackAdapter !== true;
  } catch {
    return false;
  }
}

/** A session on the graphics card if we can, else on the CPU. */
async function createSession(bytes: Uint8Array): Promise<ort.InferenceSession> {
  if (backend === "webgpu") {
    try {
      return await ort.InferenceSession.create(bytes, { executionProviders: ["webgpu"], graphOptimizationLevel: "all" });
    } catch (error) {
      console.warn("Could not run the model with WebGPU; falling back to the CPU.", error);
      backend = "wasm";
    }
  }
  return ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
    // NOTE: Idle threads sleep instead of spinning, so that they do not steal the CPU from the game.
    extra: { session: { intra_op: { allow_spinning: "0" } } },
  });
}

async function init(base: string): Promise<void> {
  // NOTE: From this site, not from a CDN, so that the game works offline (see scripts/copy-ort.mjs).
  ort.env.wasm.wasmPaths = new URL("ort/", base).href;
  // NOTE: Leave half the cores to the game, which draws the arena meanwhile.
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, Math.floor((navigator.hardwareConcurrency || 2) / 2))) : 1;
  ort.env.logLevel = "error";
  backend = (await hasWebGpu()) ? "webgpu" : "wasm";
  const model = (name: string) => new URL(`models/${name}`, base).href;

  post({ type: "status", key: "vision.loading.classifier" });
  const description = (await (await fetch(model("moves/moves.json"))).json()) as MoveDescription;
  const trees = await (await fetch(model(`moves/${description.model}`))).text();
  const classifier = MoveClassifier.fromDescription(description, trees);
  classifiers.push(classifier, classifier.twin());
  classifiers.forEach((c) => c.setAllowed(allowed));

  post({ type: "status", key: "vision.loading.pose" });
  const rtmpose = await createSession(await fetchBytes(model("rtmpose/rtmpose_t_body7_256x192.onnx")));
  const runPose = async (input: Float32Array) => {
    const out = await rtmpose.run({
      [rtmpose.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, RTMPOSE_HEIGHT, RTMPOSE_WIDTH]),
    });
    return { simccX: out.simcc_x.data as Float32Array, simccY: out.simcc_y.data as Float32Array };
  };
  trackers.push(new RtmPoseTracker(runPose), new RtmPoseTracker(runPose));

  post({ type: "status", key: "vision.loading.person" });
  rtmo = await createSession(await fetchBytes(model("rtmo/rtmo_t_body7_416x416.onnx")));

  post({ type: "status", key: "vision.loading.hands" });
  yolox = await createSession(await fetchBytes(model("yolox/yolox_n_body_head_hand_Nx3xHxW.onnx")));
  post({ type: "ready", threads: ort.env.wasm.numThreads ?? 1, backend });
}

/** All the persons RTMO sees in the frame. */
async function findPersons(frame: Frame): Promise<Pose[]> {
  const box = rtmoPreprocess(frame, RTMO_INPUT_SIZE, rtmoInput);
  const out = await rtmo!.run({
    [rtmo!.inputNames[0]]: new ort.Tensor("float32", rtmoInput, [1, 3, RTMO_INPUT_SIZE, RTMO_INPUT_SIZE]),
  });
  return rtmoDecode(out.dets.data as Float32Array, out.keypoints.data as Float32Array, box);
}

/** The heads and the hands in the frame, each as x0, y0, x1, y1, score. */
async function findHeadsAndHands(frame: Frame): Promise<{ heads: number[]; hands: number[] }> {
  const scale = yoloxPreprocess(frame, yoloxInput);
  const out = await yolox!.run({
    [yolox!.inputNames[0]]: new ort.Tensor("float32", yoloxInput, [1, 3, YOLOX_HEIGHT, YOLOX_WIDTH]),
  });
  const data = out[yolox!.outputNames[0]].data as Float32Array;
  const flat = (found: ReturnType<typeof yoloxDecode>) => found.flatMap((d) => [d.box.x0, d.box.y0, d.box.x1, d.box.y1, d.score]);
  return {
    heads: flat(yoloxDecode(data, scale, frame.width, frame.height, YoloxClass.Head, 0.5, 4)),
    hands: flat(yoloxDecode(data, scale, frame.width, frame.height, YoloxClass.Hand, 0.35, 6)),
  };
}

let pixels = new Uint8ClampedArray(0);

/** The pixels of the camera frame as RGBA: from a VideoFrame straight out of its memory, else through a canvas. */
async function readFrame(image: VideoFrame | ImageBitmap, timestamp: number): Promise<Frame> {
  if (typeof VideoFrame !== "undefined" && image instanceof VideoFrame) {
    const width = image.displayWidth;
    const height = image.displayHeight;
    if (pixels.length !== width * height * 4) {
      pixels = new Uint8ClampedArray(width * height * 4);
    }
    await image.copyTo(pixels, { format: "RGBA", colorSpace: "srgb" });
    return { rgba: pixels, width, height, timestamp };
  }
  const bitmap = image as ImageBitmap;
  if (canvas === null || canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
    canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    context = canvas.getContext("2d", { willReadFrequently: true });
  }
  context!.drawImage(bitmap, 0, 0);
  const data = context!.getImageData(0, 0, canvas.width, canvas.height);
  return { rgba: data.data, width: data.width, height: data.height, timestamp };
}

/** How often (ms) to look for a player not followed, while another is followed; and when it was done last. */
const SEARCH_EVERY = 1000;
let lastSearch = 0;

async function processFrame(image: VideoFrame | ImageBitmap, timestamp: number): Promise<void> {
  const started = performance.now();
  let frame: Frame;
  try {
    frame = await readFrame(image, timestamp);
  } finally {
    image.close();
  }

  if (pointing) {
    const { heads, hands } = await findHeadsAndHands(frame);
    post({
      type: "pose",
      timestamp,
      width: frame.width,
      height: frame.height,
      poses: Array.from({ length: players }, () => null),
      moves: [],
      heads,
      hands,
      milliseconds: performance.now() - started,
      tracking: Array.from({ length: players }, () => false),
    });
    return;
  }

  // NOTE: Follow each player in the box of their last pose; RTMO runs (once for both) only while one is not followed.
  const poses: (Pose | null)[] = [];
  const found: boolean[] = [];
  let persons: Pose[] | null = null;
  for (let i = 0; i < players; i++) {
    const tracker = trackers[i];
    const region = playerRegion(i, players, frame.width);
    let pose: Pose | null;
    if (tracker.tracking) {
      pose = await tracker.track(frame);
      if (pose !== null && players > 1 && !inRegion(pose, region, 0.3)) {
        tracker.lose();
        pose = null;
      }
      found.push(pose !== null);
    } else if (persons === null && trackers.slice(0, players).some((t) => t.tracking) && started - lastSearch < SEARCH_EVERY) {
      // NOTE: RTMO takes several times as long as following a player: while one is followed, look for the other
      // only now and then, else the one followed is seen a few times a second only (and their skeleton flickers).
      pose = null;
      found.push(false);
    } else {
      if (persons === null) {
        persons = await findPersons(frame);
        // NOTE: From its end: on a slow computer, the search alone may take longer than the wait.
        lastSearch = performance.now();
      }
      pose = players > 1 ? pickPlayer(persons, 0.5, frame.width, region) : pickPlayer(persons, 0.5, frame.width);
      found.push(true);
      if (pose !== null) {
        tracker.seed(pose);
      }
    }
    poses.push(pose);
  }

  const moves: { time: number; name: string; probability: number; player: number }[] = [];
  for (let i = 0; i < players; i++) {
    if (!found[i]) {
      continue;
    }
    const pose = poses[i];
    if (pose === null) {
      classifiers[i].reset();
    } else {
      for (const move of classifiers[i].observe(timestamp, poseNumbers(pose, numbers))) {
        moves.push({ ...move, player: i });
      }
    }
  }

  post({
    type: "pose",
    timestamp,
    width: frame.width,
    height: frame.height,
    poses: poses.map((pose) => (pose === null ? null : pose.keypoints.flatMap((k) => [k.x, k.y, k.score]))),
    moves,
    heads: null,
    hands: null,
    milliseconds: performance.now() - started,
    tracking: trackers.slice(0, players).map((tracker) => tracker.tracking),
  });
}

/** The clock of the game (seconds since its page started), from the worker. */
let origin = 0;
const clock = (): number => (performance.timeOrigin + performance.now() - origin) / 1000;

/**
 * Read the camera straight from its stream: always take the newest frame and
 * drop the ones which came while the networks were busy, so that the poses
 * never lag and the game loop never holds them up.
 */
async function pump(frames: ReadableStream<VideoFrame>, ready: Promise<void>): Promise<void> {
  await ready;
  const reader = frames.getReader();
  let waiting: { frame: VideoFrame; timestamp: number } | null = null;
  let busy = false;
  const work = async () => {
    busy = true;
    while (waiting !== null) {
      const { frame, timestamp } = waiting;
      waiting = null;
      try {
        await processFrame(frame, timestamp);
      } catch (error) {
        postError(error);
        return;
      }
    }
    busy = false;
  };
  for (;;) {
    const { value, done } = await reader.read();
    if (done) {
      break;
    }
    waiting?.frame.close();
    waiting = { frame: value, timestamp: clock() };
    if (!busy) {
      void work();
    }
  }
}

let ready: Promise<void> = Promise.resolve();

self.onmessage = async (event: MessageEvent<ToWorker>) => {
  const message = event.data;
  try {
    if (message.type === "init") {
      origin = message.origin;
      ready = init(message.base);
      await ready;
      post({ type: "want" });
    } else if (message.type === "stream") {
      await pump(message.frames, ready);
    } else if (message.type === "frame") {
      await processFrame(message.image, message.timestamp);
      post({ type: "want" });
    } else if (message.type === "reset") {
      classifiers.forEach((c) => c.reset());
    } else if (message.type === "moves") {
      allowed = message.names;
      classifiers.forEach((c) => {
        c.setAllowed(allowed);
        c.reset();
      });
    } else if (message.type === "pointing") {
      pointing = message.on;
      // NOTE: The player moved meanwhile: find them afresh when the fight starts.
      trackers.forEach((t) => t.lose());
      classifiers.forEach((c) => c.reset());
    } else if (message.type === "players") {
      players = message.count;
      trackers.forEach((t) => t.lose());
      classifiers.forEach((c) => c.reset());
    }
  } catch (error) {
    postError(error);
  }
};
