"""Measure move models on labelled recordings, punch by punch: e.g., the model of the game and a
new one (export.py), on a recording which neither was trained on.

    venv-ml/bin/python dev/moves/ml/evaluate.py --model public/models/moves [--model <dir> ...] \
        <recording> [<recording> ...]

Each recording a .zip (e.g., test_data/punches-p1-20261206-excerpt.zip), or a pair of
<recording.jsonl> <poses.jsonl>.

For every called move, over 0.2 s before to 0.3 s after its peak:

* detected: the probability of its class reached 0.5;
* any class: the class of the most mean probability (but "none") is the right one;
* punches: the same, but among the 6 punches only (a model which knows other moves, too);
* 4 answers: among the hooks and the uppercuts only, as in a level of 4 answers.

And the false moves a minute: the times the most probable class turns from "none" to a move
where no move was called. A model which was trained on a recording does well on it, of course:
measure on recordings it did not see.
"""

import argparse
import json
import pathlib

import numpy as np
import xgboost as xgb

import moves_ml as M

PUNCHES = ["straight_left", "straight_right", "hook_left", "hook_right", "uppercut_left", "uppercut_right"]
FOUR = ["hook_left", "hook_right", "uppercut_left", "uppercut_right"]


def load_model(directory):
    directory = pathlib.Path(directory)
    description = json.loads((directory / "moves.json").read_text())
    booster = xgb.Booster()
    booster.load_model(str(directory / description["model"]))
    return description, booster


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True, help="a folder with moves.json and its model")
    parser.add_argument("files", nargs="+", help="the recordings: each a .zip, or a pair <recording.jsonl> <poses.jsonl>")
    args = parser.parse_args()
    pairs = M.sources(args.files)
    sessions = []
    for recording, poses in pairs:
        t, k, marks, steps = M.load(recording, poses)
        y, _, _, events = M.label_frames(t, k, marks, steps, M.load_skips(recording))
        sessions.append((pathlib.Path(recording).stem, t, k, y, events))

    for directory in args.model:
        description, booster = load_model(directory)
        classes = description["classes"]
        index = {c: i for i, c in enumerate(classes)}
        offsets = np.array(description["offsets"])
        print(f"\n{directory} ({booster.num_boosted_rounds()} rounds)")
        print(f"  {'move':16s} {'called':>6s} {'detected':>9s} {'any class':>10s} {'punches':>8s} {'4 answers':>10s}")
        rows = {}
        false_moves, minutes = 0, 0.0
        confusions = {}
        for name, t, k, y, events in sessions:
            seq, score = M.sequences(t, k, offsets)
            probs = booster.predict(xgb.DMatrix(np.hstack([seq.reshape(len(seq), -1), score])))
            for e in events:
                c = e["class"]
                if c not in index:
                    continue
                near = (t >= e["t"] - 0.2) & (t <= e["t"] + 0.3)
                mean = probs[near].mean(0)
                r = rows.setdefault(c, np.zeros(5))
                r[0] += 1
                r[1] += probs[near, index[c]].max() >= 0.5
                rest = mean.copy()
                rest[index["none"]] = 0
                got = classes[int(rest.argmax())]
                r[2] += got == c
                if got != c:
                    confusions[f"{c} -> {got}"] = confusions.get(f"{c} -> {got}", 0) + 1
                among = [p for p in PUNCHES if p in index]
                r[3] += among[int(np.argmax([mean[index[p]] for p in among]))] == c
                if c in FOUR:
                    four = [p for p in FOUR if p in index]
                    r[4] += four[int(np.argmax([mean[index[p]] for p in four]))] == c
            pred = probs.argmax(1)
            none = y == index["none"]
            flagged = (pred != index["none"]) & none
            false_moves += int(np.sum(flagged[1:] & ~flagged[:-1]))
            minutes += (t[none].size / max(len(t) / max(t[-1] - t[0], 1e-6), 1e-6)) / 60.0
        for c in [p for p in classes if p in rows]:
            r = rows[c]
            four = f"{r[4]:4.0f}/{r[0]:.0f}" if c in FOUR else ""
            print(f"  {c:16s} {r[0]:6.0f} {r[1]:5.0f}/{r[0]:<3.0f} {r[2]:6.0f}/{r[0]:<3.0f} {r[3]:4.0f}/{r[0]:<3.0f} {four:>10s}")
        total = sum(rows.values()) if rows else np.zeros(5)
        print(f"  {'all':16s} {total[0]:6.0f} {total[1]:5.0f}/{total[0]:<3.0f} {total[2]:6.0f}/{total[0]:<3.0f} {total[3]:4.0f}/{total[0]:<3.0f}")
        print(f"  false moves a minute: {false_moves / max(minutes, 1e-6):.1f}")
        if confusions:
            print("  mistakes: " + ", ".join(f"{k} ({v})" for k, v in sorted(confusions.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
