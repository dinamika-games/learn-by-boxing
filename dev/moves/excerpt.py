"""Cut the relevant steps out of a recording into a zip, e.g., for test_data/.

    venv-ml/bin/python dev/moves/excerpt.py <recording.jsonl> <out.zip> [--steps "bounce,hook left,..."]

By default, it keeps the steps of the punches of plans/punches.csv (the jabs, the hooks, the
uppercuts and the mixed step) and one step without them (bouncing in the guard), and leaves out
standing, looking around, the repeated uppercuts and the free punching. Only the poses go into
the zip (<name>.jsonl and <name>.poses.jsonl, and <name>.skip.csv if the recording has one),
never the pictures. The tools of ml/ read the zip as it is.
"""

import argparse
import collections
import json
import pathlib
import zipfile

STEPS = "bounce,straight left,straight right,hook left,hook right,uppercut left,uppercut right,hooks and uppercuts"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("recording", help="the <name>.jsonl of the recording; its poses are <name>.poses.jsonl")
    parser.add_argument("out", help="the zip to write, e.g., test_data/<name>-excerpt.zip")
    parser.add_argument("--steps", default=STEPS, help="the labels of the steps to keep, separated by commas; 'all' for every step")
    args = parser.parse_args()

    recording = pathlib.Path(args.recording)
    keep = {s.strip() for s in args.steps.split(",")}
    rows = [json.loads(line) for line in recording.open()]
    # NOTE: The steps of every round ("hook left #2" is "hook left").
    kept = [r for r in rows if r["kind"] == "info" or (r.get("label") and ("all" in keep or r["label"].split(" #")[0] in keep))]
    indices = {r["index"] for r in kept if r["kind"] == "frame"}
    poses = [line for line in recording.with_suffix(".poses.jsonl").open() if json.loads(line)["index"] in indices]
    out = pathlib.Path(args.out)
    name = out.stem
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr(f"{name}.jsonl", "".join(json.dumps(r) + "\n" for r in kept))
        z.writestr(f"{name}.poses.jsonl", "".join(poses))
        skip = recording.with_suffix(".skip.csv")
        if skip.exists():
            z.writestr(f"{name}.skip.csv", skip.read_text())
    calls = collections.Counter(r["name"][5:] for r in kept if r["kind"] == "mark")
    frames = sum(r["kind"] == "frame" for r in kept)
    print(f"Wrote {out} ({out.stat().st_size / 1024:.0f} KB): {frames} frames, {len(poses)} poses, {sum(calls.values())} calls: {dict(calls)}")


if __name__ == "__main__":
    main()
