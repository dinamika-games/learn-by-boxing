import { describe, expect, it } from "vitest";
import * as ort from "onnxruntime-web";
import { headOf, inRegion, pickPlayer, playerRegion, unitOf, BodyPart, type Frame, type Pose } from "../src/vision/pose";
import { Letterbox, RTMO_INPUT_SIZE, rtmoDecode, rtmoPreprocess } from "../src/vision/rtmo";
import { RTMPOSE_HEIGHT, RTMPOSE_WIDTH, RtmPoseTracker } from "../src/vision/rtmpose";
import { loadFrame, session } from "./helpers";

async function persons(frame: Frame): Promise<Pose[]> {
  const s = await session("rtmo/rtmo_t_body7_416x416.onnx");
  const input = new Float32Array(3 * RTMO_INPUT_SIZE * RTMO_INPUT_SIZE);
  const box = rtmoPreprocess(frame, RTMO_INPUT_SIZE, input);
  const out = await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, RTMO_INPUT_SIZE, RTMO_INPUT_SIZE]) });
  return rtmoDecode(out.dets.data as Float32Array, out.keypoints.data as Float32Array, box);
}

async function rtmo(frameName: string): Promise<Pose | null> {
  const frame = loadFrame(frameName);
  return pickPlayer(await persons(frame), 0.5, frame.width);
}

/** Two players side by side: the frame shrunk to half its width (every other column), twice. */
function sideBySide(frame: Frame): Frame {
  const { width, height } = frame;
  const rgba = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const from = (y * width + ((2 * x) % width)) * 4;
      rgba.set(frame.rgba.subarray(from, from + 4), (y * width + x) * 4);
    }
  }
  return { rgba, width, height, timestamp: frame.timestamp };
}

describe("pose", () => {
  it("letterboxes the frame", () => {
    const box = new Letterbox(640, 480, 416);
    expect(box.scale).toBeCloseTo(0.65, 3);
    expect(box.padX).toBeCloseTo(0, 3);
    expect(box.padY).toBeCloseTo(52, 3);
    expect(box.toFrameX(208)).toBeCloseTo(320, 2);
  });

  it("finds the astronaut with RTMO and follows her with RTMPose", async () => {
    const found = await rtmo("astronaut_640x480.png");
    expect(found).not.toBeNull();
    const head = headOf(found!, 0.5)!;
    expect(head.x).toBeGreaterThan(150);
    expect(head.x).toBeLessThan(400);
    expect(head.y).toBeGreaterThan(50);
    expect(head.y).toBeLessThan(260);
    expect(found!.keypoints[BodyPart.RightEye].x).toBeLessThan(found!.keypoints[BodyPart.LeftEye].x);
    expect(unitOf(found!, 0.5)).not.toBeNull();

    const s = await session("rtmpose/rtmpose_t_body7_256x192.onnx");
    const tracker = new RtmPoseTracker(async (input) => {
      const out = await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, RTMPOSE_HEIGHT, RTMPOSE_WIDTH]) });
      return { simccX: out.simcc_x.data as Float32Array, simccY: out.simcc_y.data as Float32Array };
    });
    expect(tracker.seed(found!)).toBe(true);
    const followed = await tracker.track(loadFrame("astronaut_640x480.png", 0.1));
    expect(followed).not.toBeNull();
    let compared = 0;
    for (let k = 0; k < 17; k++) {
      const a = found!.keypoints[k];
      const b = followed!.keypoints[k];
      if (a.score < 0.5 || b.score < 0.5) continue;
      compared++;
      expect(Math.hypot(a.x - b.x, a.y - b.y)).toBeLessThan(25);
    }
    expect(compared).toBeGreaterThanOrEqual(5);

    const empty = { rgba: new Uint8Array(640 * 480 * 4), width: 640, height: 480, timestamp: 0.2 };
    for (let i = 0; i < 3 && tracker.tracking; i++) await tracker.track(empty);
    expect(tracker.tracking).toBe(false);
  });

  it("finds two players, each in their own half of the picture", async () => {
    const frame = sideBySide(loadFrame("astronaut_640x480.png"));
    const found = await persons(frame);
    const players = [0, 1].map((i) => pickPlayer(found, 0.5, frame.width, playerRegion(i, 2, frame.width)));
    expect(players[0]).not.toBeNull();
    expect(players[1]).not.toBeNull();
    expect(players[0]).not.toBe(players[1]);
    expect(headOf(players[0]!, 0.5)!.x).toBeGreaterThan(320);
    expect(headOf(players[1]!, 0.5)!.x).toBeLessThan(320);
    expect(inRegion(players[0]!, playerRegion(0, 2, frame.width), 0.3)).toBe(true);
    expect(inRegion(players[0]!, playerRegion(1, 2, frame.width), 0.3)).toBe(false);
  });
});
