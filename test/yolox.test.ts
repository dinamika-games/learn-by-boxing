import { describe, expect, it } from "vitest";
import * as ort from "onnxruntime-web";
import { anchorCount, iou, nms, YOLOX_HEIGHT, YOLOX_WIDTH, YoloxClass, yoloxDecode, yoloxPreprocess } from "../src/vision/yolox";
import { loadFrame, session } from "./helpers";

describe("yolox", () => {
  it("counts the anchors of the strides 8, 16 and 32", () => {
    expect(anchorCount(320, 256)).toBe(40 * 32 + 20 * 16 + 10 * 8);
  });

  it("suppresses the overlapping boxes", () => {
    const a = { box: { x0: 0, y0: 0, x1: 10, y1: 10 }, score: 0.9 };
    const b = { box: { x0: 1, y0: 1, x1: 11, y1: 11 }, score: 0.8 };
    const c = { box: { x0: 50, y0: 50, x1: 60, y1: 60 }, score: 0.7 };
    expect(iou(a.box, b.box)).toBeGreaterThan(0.6);
    expect(nms([c, b, a], 0.45, 6)).toEqual([a, c]);
  });

  it("finds the head and the hands of the astronaut", async () => {
    const s = await session("yolox/yolox_n_body_head_hand_Nx3xHxW.onnx");
    const frame = loadFrame("astronaut_640x480.png");
    const input = new Float32Array(3 * YOLOX_WIDTH * YOLOX_HEIGHT);
    const scale = yoloxPreprocess(frame, input);
    expect(scale).toBeCloseTo(0.5, 5);
    const out = await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, YOLOX_HEIGHT, YOLOX_WIDTH]) });
    const data = out[s.outputNames[0]].data as Float32Array;
    const heads = yoloxDecode(data, scale, frame.width, frame.height, YoloxClass.Head, 0.5);
    const hands = yoloxDecode(data, scale, frame.width, frame.height, YoloxClass.Hand, 0.35);
    // NOTE: RTMO puts her nose at about (368, 118) and a wrist at about (228, 430).
    expect(heads.length).toBe(1);
    expect(heads[0].score).toBeGreaterThan(0.85);
    expect(heads[0].box.x0).toBeLessThan(368);
    expect(heads[0].box.x1).toBeGreaterThan(368);
    expect(heads[0].box.y1).toBeGreaterThan(118);
    expect(hands.length).toBeGreaterThanOrEqual(1);
    const hand = hands[0].box;
    expect(hand.x0).toBeLessThan(228);
    expect(hand.x1).toBeGreaterThan(228);
    expect(hand.y0).toBeLessThan(430);
  });
});
