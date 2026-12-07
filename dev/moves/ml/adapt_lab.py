"""Adapt the recordings of the adult to the kids: does the classifier then know the punches of the kids?

    venv-ml/bin/python dev/moves/ml/adapt_lab.py --train <recording> ... --test <recording> ... [--variants base,motion,kid]

Each recording a .zip, or a pair of <recording.jsonl> <poses.jsonl>. Trains a model per variant
on the --train recordings (as export.py, but with half its resized copies) and measures it on the
--test ones, as evaluate.py does. The variants differ only in the copies of the recordings:

* base: as export.py: resized copies, half of them with the proportions of a child as
  moves_ml.augment assumes (limbs 0.8-0.95, a head 1.1-1.3 times as big);
* motion: half of those copies also move as the kids do: the arms move less far from where they
  rest (0.65-1.1 of the way), and at another pace (0.8-1.25 as fast);
* kid: as motion, but with the proportions measured on the kids in the game of the balls (against
  the adult in the same game): the upper arm 0.87, the forearm 0.78, the shoulders 0.94 as long,
  in units of the torso, and the head as big.

Every variant has as many copies, so as many rows: they differ in what the copies are.

On the 12 recordings and the adult in the game of the balls, tested on the two kids in it (179
punches), none helped: base 120, motion 114, kid 119 classified. The
hooks and the jabs of the kids were known already; their uppercuts were not (the girl's 9-10 of
42, mostly taken for jabs): a kid reaching to a ball at the chin with the arm bent looks like a
jab in the picture, and no shrinking, slowing or reshaping of the adult's moves makes that. The
kids' own sessions of the game did (with two thirds of their balls trained on, 16 of the 22 other
uppercuts).
"""

import argparse
import pathlib
import time

import numpy as np
import scipy.ndimage

import moves_ml as M
import export as E

SCALES = [(0.35, 0.7), (1.3, 1.8), (0.8, 1.2), (0.35, 1.8)]
GAP = 0.3  # seconds: a longer gap between frames splits the recording into segments, warped each on its own
REST_WINDOW = 1.5  # seconds over which the rest of an arm is the median of its pose


def segments(t):
    cut = np.where(np.diff(t) > GAP)[0] + 1
    return np.split(np.arange(len(t)), cut)


def warp(t, k, y, rng, pace=(0.8, 1.25)):
    """The stream played at another pace, segment by segment, sampled as often as it was recorded;
    every new frame takes the label of the nearest old one."""
    ts, ks, ys = [], [], []
    end = None  # where the last warped segment ended, and the old one
    for seg in segments(t):
        if len(seg) < 3:
            continue
        tt, kk = t[seg], k[seg]
        f = rng.uniform(*pace)
        dt = np.median(np.diff(tt))
        n = int((tt[-1] - tt[0]) / f / dt) + 1
        # NOTE: Each segment starts as long after the last one as it did, so no feature looks across a gap.
        start = tt[0] if end is None else end[0] + (tt[0] - end[1])
        new = start + np.arange(n) * dt
        old = tt[0] + np.arange(n) * dt * f
        ts.append(new)
        ks.append(M.interpolate(tt, kk, old))
        nearest = np.clip(np.searchsorted(tt, old), 0, len(tt) - 1)
        ys.append(y[seg][nearest])
        end = (new[-1], tt[-1])
    return np.concatenate(ts), np.concatenate(ks), np.concatenate(ys)


def shrink_moves(t, k, rng, amplitude=(0.65, 1.1)):
    """The elbows and the wrists move only `a` of the way from where they rest (the median of their
    place relative to their shoulder over REST_WINDOW), per arm."""
    k = k.copy()
    dt = np.median(np.diff(t))
    size = max(3, int(REST_WINDOW / dt) | 1)
    for s, e, w in M.ARMS:
        a = rng.uniform(*amplitude)
        for p in (e, w):
            rel = k[:, p, :2] - k[:, s, :2]
            rest = scipy.ndimage.median_filter(rel, size=(size, 1), mode="nearest")
            k[:, p, :2] = k[:, s, :2] + rest + a * (rel - rest)
    return k


def kid_body(k, rng):
    """The proportions of the kids: each limb segment scaled and re-chained from its root."""
    k = k.copy()
    xy = k[..., :2]
    upper, fore, shoulders = rng.uniform(0.8, 0.95), rng.uniform(0.7, 0.88), rng.uniform(0.9, 1.0)
    sh = (xy[:, 5] + xy[:, 6]) / 2
    for p in (5, 6):
        xy[:, p] = sh + (xy[:, p] - sh) * shoulders
    for a, b, c in M.ARMS:
        u = k[:, b, :2] - k[:, a, :2]  # NOTE: From the poses before the shoulders moved.
        f = k[:, c, :2] - k[:, b, :2]
        xy[:, b] = xy[:, a] + u * upper
        xy[:, c] = xy[:, b] + f * fore
    return k


def streams(t, k, y, rng, variant):
    out = [(t, k, y)]
    for i, (lo, hi) in enumerate(SCALES):
        s = rng.uniform(lo, hi)
        tt, kk, yy = t, k, y
        moving = variant in ("motion", "kid") and i % 2 == 1
        if moving:
            kk = shrink_moves(tt, kk, rng)
            tt, kk, yy = warp(tt, kk, yy, rng)
        if variant == "kid" and moving:
            kk = M.augment(kid_body(kk, rng), rng, scale=s, child=False)
        else:
            kk = M.augment(kk, rng, scale=s)
        out.append((tt, kk, yy))
    out += [(tt, M.mirror(kk), E.mirror_labels(yy)) for tt, kk, yy in out]
    return out


def dataset(pairs, variant, seed=1):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for recording, poses in pairs:
        t, k, marks, steps = M.load(recording, poses)
        y, _, _, _ = M.label_frames(t, k, marks, steps, M.load_skips(recording))
        for tt, kk, yy in streams(t, k, y, rng, variant):
            X.append(M.move_features(tt, kk, M.FEATURE_SPEC)[yy >= 0])
            Y.append(yy[yy >= 0])
    return np.concatenate(X), np.concatenate(Y)


def train(X, Y):
    counts = np.bincount(Y, minlength=len(M.CLASSES)).astype(float)
    w = 1.0 / np.maximum(counts, 1)
    w = np.minimum((w / w[Y].mean())[Y], 20.0)
    return M.classifier(
        n_estimators=150, max_depth=4, learning_rate=0.15, subsample=0.8, colsample_bytree=0.5,
        tree_method="hist", n_jobs=-1, num_class=len(M.CLASSES), objective="multi:softprob", random_state=1,
    ).fit(X, Y, sample_weight=w)


def measure(model, tests):
    """Per test recording: (classified, punches), and in all, as evaluate.py ("any class")."""
    out = {}
    for name, t, k, events in tests:
        probs = model.predict_proba(M.move_features(t, k, M.FEATURE_SPEC))
        ok = 0
        per = {}
        for e in events:
            near = (t >= e["t"] - 0.2) & (t <= e["t"] + 0.3)
            mean = probs[near].mean(0)
            mean[0] = 0
            hit = M.CLASSES[int(mean.argmax())] == e["class"]
            ok += hit
            kind = e["class"].rsplit("_", 1)[0]
            a = per.setdefault(kind, [0, 0])
            a[0] += hit
            a[1] += 1
        out[name] = (ok, len(events), per)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--test", nargs="+", required=True)
    parser.add_argument("--variants", default="base,motion,kid")
    parser.add_argument("--save", help="a folder to save each model in (<folder>/<variant>/), as export.py does")
    args = parser.parse_args()
    tests = []
    for recording, poses in M.sources(args.test):
        t, k, marks, steps = M.load(recording, poses)
        _, _, _, events = M.label_frames(t, k, marks, steps, M.load_skips(recording))
        tests.append((pathlib.Path(recording).stem, t, k, events))
    for variant in args.variants.split(","):
        start = time.time()
        X, Y = dataset(M.sources(args.train), variant)
        model = train(X, Y)
        del X
        result = measure(model, tests)
        ok = sum(r[0] for r in result.values())
        n = sum(r[1] for r in result.values())
        print(f"\n{variant}: {ok}/{n} punches classified ({len(Y)} rows, {time.time() - start:.0f} s)", flush=True)
        for name, (o, c, per) in result.items():
            kinds = "  ".join(f"{kind} {a}/{b}" for kind, (a, b) in sorted(per.items()))
            print(f"  {name}: {o}/{c}   {kinds}", flush=True)
        if args.save:
            out = pathlib.Path(args.save) / variant
            out.mkdir(parents=True, exist_ok=True)
            model.get_booster().save_model(str(out / "moves_xgboost.json"))


if __name__ == "__main__":
    main()
