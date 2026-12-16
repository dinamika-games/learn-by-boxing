"""A quick learning curve: does the classifier still get better with more recordings? In a minute
or two, not the half hour of cross_session.py.

    venv-ml/bin/python dev/moves/ml/quick.py [--features current,arms,...] <recording> [<recording> ...]

Each recording a .zip, or a pair of <recording.jsonl> <poses.jsonl>. Every recording in turn is
the test; the model is trained on 1, 2, ... of the others (up to 4 random choices of them for
each number), and the scores are averaged per number of recordings trained on:

* classified: the called punches whose class got the most probability around their peak;
* uppercuts: the same, for the uppercuts only;
* false/min: the moves a minute where none was called.

If the scores still rise with the last recording added, more recordings will help.

It is quick because it is rough: no resized copies of the recordings (only the mirrored ones),
every second frame for the training, and a smaller model (60 rounds) than export.py. So its
scores are a little lower than those of the model of the game; compare them among themselves.

--new <recording> ... answers only "what do the new recordings bring?", in well under a minute:
every other recording in turn is the test, and the model is trained on the rest of them,
once without the new recordings and once with them.

--features compares other features than those of the game (the positions of the last 4 poses):
"arms" adds the speeds of the elbows and the wrists between the poses, "all" the speeds of all
the points, "arms+speed" also the upward speed of each wrist and its rise over the window (all
these on the positions of the first models, moves_ml.POSITIONS_SPEC). ml/features_lab.py compares
more.
"""

import argparse
import itertools
import time

import numpy as np

import moves_ml as M

OFFSETS = np.arange(4) * 0.1
ARMS = [M.POINTS.index(p) for p in (7, 8, 9, 10)]
WRISTS = [M.POINTS.index(9), M.POINTS.index(10)]
PARAMS = {
    "n_estimators": 60,
    "max_depth": 4,
    "learning_rate": 0.3,
    "subsample": 0.8,
    "colsample_bytree": 0.5,
    "tree_method": "hist",
    "max_bin": 64,
    "random_state": 1,
}


def features(t, k, kind):
    if kind == "current":
        return M.move_features(t, k, M.FEATURE_SPEC)
    seq, score = M.sequences(t, k, OFFSETS)
    parts = [seq.reshape(len(seq), -1), score]
    if kind not in ("positions",):
        pts = seq.reshape(len(seq), len(OFFSETS), len(M.POINTS), 2)
        v = np.diff(pts, axis=1)  # per 0.1 s, oldest first
        if kind in ("arms", "arms+speed"):
            parts.append(v[:, :, ARMS].reshape(len(seq), -1))
        elif kind == "all":
            parts.append(v.reshape(len(seq), -1))
        else:
            raise SystemExit(f"Unknown features: {kind}")
        if kind == "arms+speed":
            parts.append(-v[:, -1, WRISTS, 1])
            parts.append(-(pts[:, -1, WRISTS, 1] - pts[:, 0, WRISTS, 1]))
    return np.hstack(parts).astype(np.float32)


def mirror_labels(y):
    out = y.copy()
    for i, c in enumerate(y):
        if c > 0:
            out[i] = M.CLASSES.index(M.mirror_class(M.CLASSES[c]))
    return out


class Recording:
    def __init__(self, recording, poses, kind):
        self.name = M.pathlib.Path(recording).stem
        self.t, k, marks, steps = M.load(recording, poses)
        self.y, _, _, self.events = M.label_frames(self.t, k, marks, steps, M.load_skips(recording))
        self.X = features(self.t, k, kind)
        mirrored = features(self.t, M.mirror(k), kind)
        every = np.zeros(len(self.t), bool)
        every[::2] = True
        keep = (self.y >= 0) & every
        self.train_X = np.concatenate([self.X[keep], mirrored[keep]])
        self.train_y = np.concatenate([self.y[keep], mirror_labels(self.y)[keep]])
        self.fps = len(self.t) / max(self.t[-1] - self.t[0], 1e-6)


def fit(recordings):
    X = np.concatenate([r.train_X for r in recordings])
    y = np.concatenate([r.train_y for r in recordings])
    counts = np.bincount(y, minlength=len(M.CLASSES)).astype(float)
    w = 1.0 / np.maximum(counts, 1)
    w = np.minimum((w / w[y].mean())[y], 20.0)
    return M.classifier(**PARAMS).fit(X, y, sample_weight=w)


def score(test, probs):
    """classified, uppercuts classified, uppercuts, punches, false moves, minutes without moves."""
    classified = up_ok = ups = 0
    for e in test.events:
        c = M.CLASSES.index(e["class"])
        near = (test.t >= e["t"] - 0.2) & (test.t <= e["t"] + 0.3)
        mean = probs[near].mean(0)
        mean[0] = 0
        ok = mean.argmax() == c
        classified += ok
        if e["class"].startswith("uppercut"):
            ups += 1
            up_ok += ok
    none = test.y == 0
    flagged = (probs.argmax(1) != 0) & none
    false = np.sum(flagged[1:] & ~flagged[:-1])
    return np.array([classified, up_ok, ups, len(test.events), false, none.sum() / test.fps / 60.0])


def compare_new(pairs, new_pairs, kind):
    start = time.time()
    old = [Recording(r, p, kind) for r, p in pairs]
    new = [Recording(r, p, kind) for r, p in new_pairs]
    print(f"\n{kind}: {len(old)} recordings, without and with {len(new)} new ones")
    print(f"  {'test':<40s}  {'classified':>17s}  {'uppercuts':>17s}  {'false/min':>17s}")
    totals = np.zeros((2, 6))
    for test in old:
        others = [r for r in old if r is not test]
        rows = [score(test, fit(others).predict_proba(test.X)), score(test, fit(others + new).predict_proba(test.X))]
        totals += rows
        print(f"  {test.name:<40s}  " + "  ".join(_cells(rows)), flush=True)
    print(f"  {'all':<40s}  " + "  ".join(_cells(totals)))
    print(f"  ({time.time() - start:.0f} s)")


def _cells(rows):
    a, b = rows
    def pct(r, i, n):
        return f"{r[i] / r[n]:4.0%}" if r[n] else "   -"
    def rate(r):
        return f"{r[4] / max(r[5], 1e-6):5.1f}"
    return [
        f"{pct(a, 0, 3)} -> {pct(b, 0, 3)}".rjust(17),
        f"{pct(a, 1, 2)} -> {pct(b, 1, 2)}".rjust(17),
        f"{rate(a)} -> {rate(b)}".rjust(17),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="current", help="the features to compare, separated by commas")
    parser.add_argument("files", nargs="+", help="the recordings: each a .zip, or a pair <recording.jsonl> <poses.jsonl>")
    parser.add_argument("--new", nargs="+", default=[], help="the new recordings, to compare training without and with them")
    args = parser.parse_args()
    pairs = M.sources(args.files)
    if args.new:
        new = M.sources(args.new)
        pairs = [p for p in pairs if p not in new]
        for kind in args.features.split(","):
            compare_new(pairs, new, kind)
        return
    if len(pairs) < 2:
        raise SystemExit("Give at least two recordings.")
    rng = np.random.default_rng(1)
    for kind in args.features.split(","):
        start = time.time()
        recordings = [Recording(r, p, kind) for r, p in pairs]
        print(f"\n{kind} ({recordings[0].X.shape[1]} features)")
        print(f"  {'trained on':>10s}  {'classified':>10s}  {'uppercuts':>9s}  {'false/min':>9s}")
        for n in range(1, len(recordings)):
            total = np.zeros(6)
            for test in recordings:
                others = [r for r in recordings if r is not test]
                choices = list(itertools.combinations(range(len(others)), n))
                for pick in rng.permutation(len(choices))[:4]:
                    model = fit([others[i] for i in choices[pick]])
                    total += score(test, model.predict_proba(test.X))
            print(
                f"  {n:>2d} record.  {total[0] / total[3]:10.0%}  {total[1] / max(total[2], 1):9.0%}  "
                f"{total[4] / max(total[5], 1e-6):9.1f}",
                flush=True,
            )
        print(f"  ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
