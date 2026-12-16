"""Record the moves of a player who follows a plan of calls, to train the move classifier.

    venv-ml/bin/python dev/moves/record.py [--plan dev/moves/plans/punches.csv] [--player NAME]
        [--camera 0] [--frames] [--quick] [--out DIR]

The plan is a CSV file with a header and one step per row: the label of the step (e.g., "hook
left"), how long it lasts in seconds, its title, what the player should do, and optionally the
calls: "<seconds>:<name>" separated by spaces, e.g., "1.5:hook_left 3:hook_left". At each call
the window shows the name big (and the terminal beeps), and the recording marks it, so that the
training knows when each move was asked for (see label_frames in ml/moves_ml.py). Keep the names
of the calls (straight_left, hook_right, uppercut_left, ...): the training reads them.

It waits until the camera sees the player, counts down, and walks them through the plan. Escape
or q stops early; what was recorded so far is kept. --quick keeps only two calls of every step
(at the same pace) and shortens the rests, to try the tool in about a minute. --rounds 2 goes
through the plan twice (about 6 minutes), --rounds 3 three times, and so on. --camera takes the number of a camera or a video file (to try the tool, too).

It runs the pose of the game (vision.py: RTMO, then RTMPose-t following the player, the same as
src/vision/) on every frame, live, and writes into DIR (by default
~/learn-by-boxing-recordings/<plan>-<player>-<time>/):

* <name>.jsonl: the recording: an "info" row, then a "frame" row for every camera frame (its
  time "t" in seconds, its "index" and the "label" of the step) and a "mark" row for every call;
* <name>.poses.jsonl: the pose of every frame on which the player was seen ("t", "index",
  "pose": x, y, score of the 17 key points in pixels of the frame, not mirrored);
* with --frames, <name>.frames/00001.jpg, ...: every camera picture, to watch the recording
  (ml/viewer.py), to find other people in it (ml/people.py), or to compute the poses anew
  (poses.py). Only with the consent of the player (for a child, of the parents), and never to
  commit nor to upload.

While it records, the window shows what the current model (public/models/moves/) makes of the
moves, so you see at once what it misses.
"""

import argparse
import csv
import datetime
import json
import os
import pathlib
import sys
import textwrap
import time

import cv2
import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402  # NOTE: The window of OpenCV (Qt) takes 100+ ms a frame under Wayland; pygame 15-25 ms.

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent / "ml"))

import vision  # noqa: E402
from camera import open_camera  # noqa: E402
from live import LiveClassifier  # noqa: E402

WINDOW = "Recording the moves"
CALL_SHOWN = 0.9  # seconds the call stays big on the screen
GOLD = (78, 193, 242)
WHITE = (234, 240, 241)
RED = (90, 60, 230)


def read_plan(path, quick):
    """The steps of the plan; quick, only the first two calls of each step, at their own pace, and short rests."""
    steps = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            seconds = float(row["seconds"])
            calls = []
            for call in (row.get("calls") or "").split():
                at, name = call.split(":", 1)
                calls.append((float(at), name))
            if quick:
                calls = calls[:2]
                seconds = calls[-1][0] + 1.5 if calls else min(seconds, 3.0)
            steps.append({"label": row["label"], "seconds": seconds, "title": row["title"], "instruction": row["instruction"], "calls": calls})
    return steps


def text(image, s, org, scale=0.7, color=WHITE, thickness=2):
    cv2.putText(image, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(image, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def centred(image, s, y, scale, color=WHITE, thickness=3):
    (w, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    text(image, s, ((image.shape[1] - w) // 2, y), scale, color, thickness)


def draw_pose(image, pose, width):
    """The skeleton over the mirrored picture."""

    def at(i):
        return int(width - pose[i, 0]), int(pose[i, 1])

    for a, b in vision.BONES:
        if pose[a, 2] >= 0.3 and pose[b, 2] >= 0.3:
            cv2.line(image, at(a), at(b), GOLD, 3, cv2.LINE_AA)
    for i in range(vision.KEYPOINT_COUNT):
        if pose[i, 2] >= 0.3:
            cv2.circle(image, at(i), 4, WHITE, -1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plan", default=str(pathlib.Path(__file__).parent / "plans/punches.csv"))
    parser.add_argument("--player", default="player", help="a name for the files (no real names needed)")
    parser.add_argument("--camera", default="0", help="the number of the camera, or a video file")
    parser.add_argument("--frames", action="store_true", help="also save every camera picture")
    parser.add_argument("--quick", action="store_true", help="two calls a step and short rests, to try the tool")
    parser.add_argument("--rounds", type=int, default=1, help="go through the plan this many times (2: twice as long)")
    parser.add_argument("--out", help="the folder of the recording")
    args = parser.parse_args()

    plan = read_plan(args.plan, args.quick)
    # NOTE: The steps of the later rounds get labels of their own ("hook left #2"): the training finds a step by its label.
    plan = [{**step, "label": step["label"] + (f" #{r}" if r > 1 else "")} for r in range(1, args.rounds + 1) for step in plan]
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{pathlib.Path(args.plan).stem}-{args.player}-{stamp}"
    out = pathlib.Path(args.out) if args.out else pathlib.Path.home() / "learn-by-boxing-recordings" / name
    out.mkdir(parents=True, exist_ok=True)
    frames_dir = out / f"{name}.frames"
    if args.frames:
        frames_dir.mkdir(exist_ok=True)

    camera = open_camera(args.camera)
    if not camera.isOpened():
        sys.exit(f"Could not open the camera {args.camera}.")

    follower = vision.Follower()
    live = LiveClassifier()
    pygame.display.init()
    window = pygame.display.set_mode((1280, 960))
    pygame.display.set_caption(WINDOW)

    recording = open(out / f"{name}.jsonl", "w")
    poses = open(out / f"{name}.poses.jsonl", "w")
    origin = time.monotonic()
    phase = "waiting"
    seen_since = None
    started = None  # the time the plan started
    step_index = -1
    step_start = 0.0
    next_call = 0
    last_call = (None, -1e9)
    index = 0
    shown_move = (None, -1e9)
    stopped = False

    def write(row):
        recording.write(json.dumps(row) + "\n")

    try:
        while True:
            ok, bgr = camera.read()
            if not ok:
                print("The camera gave no picture.", file=sys.stderr)
                break
            t = time.monotonic() - origin
            if index == 0:
                write({"kind": "info", "t": t, "plan": pathlib.Path(args.plan).name, "width": bgr.shape[1], "height": bgr.shape[0], "quick": args.quick})
            index += 1
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pose = follower.observe(rgb)

            # the plan
            label = ""
            if phase == "waiting":
                seen_since = (seen_since or t) if pose is not None else None
                if seen_since is not None and t - seen_since > 1.0:
                    phase, started = "countdown", t + 3.0
            elif phase == "countdown" and t >= started:
                phase, step_index, step_start, next_call = "plan", 0, started, 0
            if phase == "plan":
                while step_index < len(plan) and t - step_start >= plan[step_index]["seconds"]:
                    step_start += plan[step_index]["seconds"]
                    step_index, next_call = step_index + 1, 0
                if step_index >= len(plan):
                    break
                step = plan[step_index]
                label = step["label"]
                while next_call < len(step["calls"]) and t - step_start >= step["calls"][next_call][0]:
                    call = step["calls"][next_call][1]
                    write({"kind": "mark", "t": t, "name": f"mark:{call}", "label": label})
                    last_call = (call, t)
                    next_call += 1
                    sys.stdout.write("\a")
                    sys.stdout.flush()

            write({"kind": "frame", "t": t, "index": index, "label": label})
            if args.frames:
                cv2.imwrite(str(frames_dir / f"{index:05d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if pose is not None:
                poses.write(json.dumps({"t": t, "index": index, "pose": [round(float(v), 3) for v in pose.ravel()]}) + "\n")
                move = live.observe(t, pose)
                if move is not None:
                    shown_move = (move, t)
            else:
                live.reset()

            # the screen: the mirrored picture with the skeleton, the step, the call, what the model saw
            screen = cv2.flip(bgr, 1)
            if pose is not None:
                draw_pose(screen, pose, bgr.shape[1])
            h, w = screen.shape[:2]
            screen = cv2.resize(screen, (w * 2, h * 2))
            if phase == "waiting":
                centred(screen, "Step in front of the camera,", 120, 1.3)
                centred(screen, "the whole body in the picture", 180, 1.3)
            elif phase == "countdown":
                centred(screen, f"{int(np.ceil(started - t))}", 520, 6, GOLD, 12)
            else:
                step = plan[step_index]
                text(screen, f"{step_index + 1}/{len(plan)}  {step['title']}", (24, 50), 1.1, GOLD, 3)
                for i, line in enumerate(textwrap.wrap(step["instruction"], 70)):
                    text(screen, line, (24, 95 + 36 * i), 0.85)
                progress = (t - step_start) / step["seconds"]
                cv2.rectangle(screen, (0, screen.shape[0] - 14), (int(screen.shape[1] * progress), screen.shape[0]), GOLD, -1)
                call, at = last_call
                if call is not None and t - at < CALL_SHOWN:
                    centred(screen, call.replace("_", " ").upper(), 560, 3.2, GOLD, 8)
            move, at = shown_move
            if move is not None and t - at < 1.2:
                text(screen, f"model: {move}", (24, screen.shape[0] - 40), 1.2, RED, 3)
            text(screen, "Esc: stop", (screen.shape[1] - 170, screen.shape[0] - 40), 0.8)
            window.blit(pygame.image.frombuffer(screen.tobytes(), (screen.shape[1], screen.shape[0]), "BGR"), (0, 0))
            pygame.display.flip()
            if any(event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q)) for event in pygame.event.get()):
                stopped = True
                break
    finally:
        recording.close()
        poses.close()
        camera.release()
        pygame.display.quit()
    print(("Stopped early; kept" if stopped else "Recorded") + f" {index} frames into {out}/")
    print(f"  {name}.jsonl and {name}.poses.jsonl" + (f", and the pictures in {name}.frames/" if args.frames else ""))


if __name__ == "__main__":
    main()
