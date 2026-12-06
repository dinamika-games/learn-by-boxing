"""Watch a recording: its pictures (if it was made with --frames; else a dark background) at
their real speed, with the poses, the calls, and the label which the training gives every frame (label_frames in moves_ml.py), so
that you see whether the moves were followed and labelled right, and at what times to leave
something out (<recording>.skip.csv, see moves_ml.load_skips).

    venv-ml/bin/python dev/moves/ml/viewer.py <recording.jsonl> [<poses.jsonl>]

Space pauses; while paused, the left and right arrows (or a and d) step a frame; q or Escape
quits. The time shown is the time of the recording, as the .skip.csv wants it.
"""

import json
import pathlib
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import moves_ml as M  # noqa: E402
import vision  # noqa: E402

GOLD = (78, 193, 242)
WHITE = (234, 240, 241)
GREY = (150, 150, 150)
SKIPPED = (60, 60, 200)


def text(image, s, org, scale=0.7, color=WHITE, thickness=2):
    cv2.putText(image, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(image, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def main():
    recording = pathlib.Path(sys.argv[1])
    poses_path = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else recording.with_suffix(".poses.jsonl")
    frames_dir = recording.with_suffix(".frames")
    rows = [json.loads(line) for line in recording.open()]
    frames = [r for r in rows if r["kind"] == "frame"]
    calls = [(r["t"], r["name"][5:]) for r in rows if r["kind"] == "mark"]
    info = next((r for r in rows if r["kind"] == "info"), {})
    width, height = info.get("width", 640), info.get("height", 480)

    t, k, marks, steps = M.load(recording, poses_path)
    skips = M.load_skips(recording)
    y, _, _, _ = M.label_frames(t, k, marks, steps, skips)
    by_index = {p["index"]: i for i, p in enumerate(map(json.loads, poses_path.open()))}

    cv2.namedWindow("Recording", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Recording", 1280, 960)
    i, paused = 0, False
    start_wall, start_t = time.perf_counter(), frames[0]["t"]
    while 0 <= i < len(frames):
        row = frames[i]
        image = cv2.imread(str(frames_dir / f"{row['index']:05d}.jpg")) if frames_dir.exists() else None
        if image is None:
            # NOTE: Recorded without the pictures: the skeleton alone, as the camera saw it (not mirrored).
            image = np.full((height, width, 3), 40, np.uint8)
        image = cv2.resize(image, (image.shape[1] * 2, image.shape[0] * 2))
        p = by_index.get(row["index"])
        label = "unseen"
        if p is not None:
            pose = k[p]
            for a, b in vision.BONES:
                if pose[a, 2] >= 0.3 and pose[b, 2] >= 0.3:
                    cv2.line(image, tuple(int(v) for v in pose[a, :2] * 2), tuple(int(v) for v in pose[b, :2] * 2), GOLD, 3, cv2.LINE_AA)
            label = M.CLASSES[y[p]] if y[p] >= 0 else "-"
        skipped = any(a <= row["t"] <= b for a, b in skips)
        text(image, f"t {row['t']:.2f} s   {row['label'] or '-'}", (20, 40), 1.0)
        text(image, f"label: {label}", (20, 85), 1.2, SKIPPED if skipped else (GREY if label in ("-", "none", "unseen") else GOLD), 3)
        recent = [n for tc, n in calls if 0 <= row["t"] - tc < 0.9]
        if recent:
            text(image, f"call: {recent[-1]}", (20, 135), 1.2, WHITE, 3)
        if paused:
            text(image, "paused (arrows step)", (20, image.shape[0] - 30), 0.9)
        cv2.imshow("Recording", image)

        if paused:
            key = cv2.waitKeyEx(0)
        else:
            due = start_wall + (row["t"] - start_t)
            key = cv2.waitKeyEx(max(1, int((due - time.perf_counter()) * 1000)))
        if key in (27, ord("q")):
            break
        if key == ord(" "):
            paused = not paused
            start_wall, start_t = time.perf_counter(), row["t"]
            continue
        if paused:
            if key in (ord("a"), 65361, 2424832):
                i = max(0, i - 1)
            elif key in (ord("d"), 65363, 2555904):
                i += 1
            continue
        i += 1
        # NOTE: Keep the real speed: skip the frames which are already late.
        while i < len(frames) - 1 and start_wall + (frames[i]["t"] - start_t) < time.perf_counter() - 0.05:
            i += 1
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
