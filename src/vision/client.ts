// The camera and the vision worker, seen from the game: it starts the webcam,
// feeds the worker a frame whenever it asks for one, and hands the moves and
// the poses to the game. Everything stays on this computer: the frames go
// only to the worker, in memory.

import { t, tn } from "../i18n";
import type { FromWorker, PoseMessage, ToWorker } from "./protocol";

export type VisionState = "off" | "starting" | "running" | "failed";

export interface Move {
  /** The time the classifier saw it, on the clock of `now()` (seconds). */
  time: number;
  name: string;
  probability: number;
  /** Who threw it: 0, or 1 for the second of two players (see setPlayers). */
  player: number;
}

/** The clock of the vision and the game, in seconds. */
export const now = (): number => performance.now() / 1000;

export class VisionClient {
  state: VisionState = "off";
  /** The status as a key of the texts and its params, made into text in the language of the moment (statusText). */
  private status: { key: string; params: Record<string, string | number> } | null = null;
  latest: PoseMessage | null = null;
  /** The frames per second the vision manages, smoothed. */
  rate = 0;
  /** Where the networks run: on the graphics card (WebGPU) or on the CPU. */
  backend: "webgpu" | "wasm" | null = null;
  readonly video: HTMLVideoElement;
  onMove: (move: Move) => void = () => {};
  onStatus: (state: VisionState, text: string) => void = () => {};

  private worker: Worker | null = null;
  private stream: MediaStream | null = null;
  /** The copy of the camera track which the worker reads. */
  private streamed: MediaStreamTrack | null = null;
  private wanted = false;
  /** Counts the starts and the stops, so that a start notices that it was stopped while the browser asked for the camera. */
  private attempt = 0;
  private pointingOn = false;
  private allowed: string[] | null = null;
  private playerCount: 1 | 2 = 1;
  private lastPoseAt = 0;
  private pump = 0;

  constructor() {
    this.video = document.createElement("video");
    this.video.muted = true;
    this.video.playsInline = true;
  }

  async start(): Promise<void> {
    if (this.state === "starting" || this.state === "running") {
      return;
    }
    this.setState("starting", "camera.asking");
    const attempt = ++this.attempt;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user", frameRate: { ideal: 30 } },
        audio: false,
      });
      if (attempt !== this.attempt) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      this.stream = stream;
      this.video.srcObject = stream;
      await this.video.play();
      if (attempt !== this.attempt) {
        return;
      }
      this.worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
      this.worker.onmessage = (event: MessageEvent<FromWorker>) => this.receive(event.data);
      this.worker.onerror = (event) => this.setState("failed", "camera.vision_failed", { error: event.message });
      this.send({ type: "init", base: new URL(".", document.baseURI).href, origin: performance.timeOrigin });
      if (this.pointingOn) {
        this.send({ type: "pointing", on: true });
      }
      this.send({ type: "moves", names: this.allowed });
      this.send({ type: "players", count: this.playerCount });
      // NOTE: Hand the camera itself to the worker where we can: it then takes the frames as they come, not when the game loop gets round to it.
      const Processor = (window as unknown as { MediaStreamTrackProcessor?: new (init: { track: MediaStreamTrack }) => { readable: ReadableStream<VideoFrame> } })
        .MediaStreamTrackProcessor;
      if (Processor !== undefined) {
        this.streamed = this.stream.getVideoTracks()[0].clone();
        const frames = new Processor({ track: this.streamed }).readable;
        this.send({ type: "stream", frames }, [frames as unknown as Transferable]);
      } else {
        this.loop();
      }
    } catch (error) {
      if (attempt !== this.attempt) {
        return;
      }
      this.stop();
      this.setState("failed", error instanceof Error ? "camera.none_error" : "camera.none", error instanceof Error ? { error: error.message } : {});
    }
  }

  stop(): void {
    this.attempt++;
    cancelAnimationFrame(this.pump);
    this.worker?.terminate();
    this.worker = null;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.streamed?.stop();
    this.streamed = null;
    this.latest = null;
    if (this.state !== "failed") {
      this.setState("off", null);
    }
  }

  /** Forget the movement so far, e.g., when a new question shows. */
  reset(): void {
    this.send({ type: "reset" });
  }

  /** Whether the camera saw the player within the last second (the pose of any player, or a head while pointing). */
  get seesPlayer(): boolean {
    const seen = this.latest?.poses.some((pose) => pose !== null) || (this.latest?.heads?.length ?? 0) > 0;
    return seen === true && now() - this.latest!.timestamp < 1;
  }

  /** The pose of a player (17 key points as x, y, score), if the camera saw them within the last `seconds`. */
  poseOf(player: number, seconds = 1): number[] | null {
    const latest = this.latest;
    if (latest === null || now() - latest.timestamp >= seconds) {
      return null;
    }
    return latest.poses[player] ?? null;
  }

  /** How many box: one in the whole picture, or two, each in a half of it. */
  get players(): 1 | 2 {
    return this.playerCount;
  }

  setPlayers(count: 1 | 2): void {
    if (count !== this.playerCount) {
      this.playerCount = count;
      this.latest = null;
      this.send({ type: "players", count });
    }
  }

  /** Whether the player points at the buttons (the hands) or boxes (the pose). */
  get pointing(): boolean {
    return this.pointingOn;
  }

  /** Let only these moves fire (the punches of the level), or all with null. */
  setMoves(names: readonly string[] | null): void {
    this.allowed = names === null ? null : [...names];
    this.send({ type: "moves", names: this.allowed });
  }

  setPointing(on: boolean): void {
    if (on !== this.pointingOn) {
      this.pointingOn = on;
      this.send({ type: "pointing", on });
    }
  }

  /** The status, in the language of the game ("" when there is none). */
  statusText(): string {
    if (this.status === null) {
      return "";
    }
    const { key, params } = this.status;
    return typeof params.count === "number" ? tn(key, params.count, params) : t(key, params);
  }

  private setState(state: VisionState, key: string | null, params: Record<string, string | number> = {}): void {
    this.state = state;
    this.status = key === null ? null : { key, params };
    this.onStatus(state, this.statusText());
  }

  private send(message: ToWorker, transfer: Transferable[] = []): void {
    this.worker?.postMessage(message, transfer);
  }

  private receive(message: FromWorker): void {
    switch (message.type) {
      case "status":
        this.setState("starting", message.key);
        break;
      case "ready":
        this.backend = message.backend;
        this.setState("running", message.backend === "webgpu" ? "camera.running_gpu" : "camera.running_cpu", message.backend === "webgpu" ? {} : { count: message.threads });
        break;
      case "want":
        this.wanted = true;
        break;
      case "pose": {
        const t = now();
        if (this.lastPoseAt > 0) {
          const fps = 1 / Math.max(1e-3, t - this.lastPoseAt);
          this.rate = this.rate === 0 ? fps : this.rate * 0.9 + fps * 0.1;
        }
        this.lastPoseAt = t;
        this.latest = message;
        for (const move of message.moves) {
          this.onMove(move);
        }
        break;
      }
      case "error":
        this.setState("failed", message.key, message.params);
        break;
    }
  }

  private loop = (): void => {
    this.pump = requestAnimationFrame(this.loop);
    if (!this.wanted || this.worker === null || this.video.readyState < 2 || this.video.videoWidth === 0) {
      return;
    }
    this.wanted = false;
    const timestamp = now();
    // NOTE: A VideoFrame keeps the pixels of the camera where they are, so that the worker reads them cheaply.
    if (typeof VideoFrame !== "undefined") {
      try {
        const image = new VideoFrame(this.video, { timestamp: Math.round(timestamp * 1e6) });
        this.send({ type: "frame", image, timestamp }, [image]);
        return;
      } catch {
        // NOTE: Not every browser makes a VideoFrame of a video element: fall back to a bitmap.
      }
    }
    createImageBitmap(this.video)
      .then((image) => this.send({ type: "frame", image, timestamp }, [image]))
      .catch(() => {
        this.wanted = true;
      });
  };
}
