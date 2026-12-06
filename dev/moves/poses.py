"""Compute the poses of a recording made with --frames anew, from its pictures, with the pose of
the game (vision.py), e.g., after the pose pipeline changed.

    venv-ml/bin/python dev/moves/poses.py <recording.jsonl> [<out.poses.jsonl>]

The pictures are expected in <recording>.frames/; the poses go by default to
<recording>.poses.jsonl (the format of record.py).
"""

import json
import pathlib
import sys

import cv2

sys.path.insert(0, str(pathlib.Path(__file__).parent))

import vision  # noqa: E402


def main():
    recording = pathlib.Path(sys.argv[1])
    out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else recording.with_suffix(".poses.jsonl")
    frames_dir = recording.with_suffix(".frames")
    frames = [r for r in map(json.loads, recording.open()) if r["kind"] == "frame"]
    follower = vision.Follower()
    found = 0
    with out.open("w") as writer:
        for i, row in enumerate(frames):
            bgr = cv2.imread(str(frames_dir / f"{row['index']:05d}.jpg"))
            if bgr is None:
                sys.exit(f"Missing the picture {row['index']:05d}.jpg in {frames_dir}")
            pose = follower.observe(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if pose is not None:
                found += 1
                writer.write(json.dumps({"t": row["t"], "index": row["index"], "pose": [round(float(v), 3) for v in pose.ravel()]}) + "\n")
            if i % 300 == 0:
                print(f"{i}/{len(frames)}", end="\r", flush=True)
    print(f"The player is in {found} of {len(frames)} frames; wrote {out}")


if __name__ == "__main__":
    main()
