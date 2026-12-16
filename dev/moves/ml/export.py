"""Train the move classifier on whole recordings and export it for the game.

python export.py <out dir> <recording> [<recording> ...] [--label-shift 0.15] [--synthetic <zip> ... [--synthetic-weight 0.5]]

Each recording a .zip, or a pair of <recording.jsonl> <poses.jsonl>. The recordings after
--synthetic are made by synth_kids.py: they are only mirrored (their bodies, cameras and noise are
random already), and each of their samples weighs --synthetic-weight of a real one. --label-shift
labels the punches that much later than their peak (moves_ml.LABEL_SHIFT).

Writes <out dir>/moves.json (the description: classes, offsets, format, model)
and <out dir>/moves_xgboost.json (the XGBoost model), which the game loads
(src/vision/moveClassifier.ts); the game's are in public/models/moves/.
"""

import json
import pathlib
import sys

import numpy as np

import moves_ml as M

OFFSETS = np.arange(4) * 0.1
SCALES = [(0.35, 0.7)] * 3 + [(1.3, 1.8)] * 3 + [(0.8, 1.2)] * 2


def mirror_labels(y):
    out = y.copy()
    for i, c in enumerate(y):
        if c > 0:
            out[i] = M.CLASSES.index(M.mirror_class(M.CLASSES[c]))
    return out


def dataset(recording, poses, rng, synthetic=False):
    t, k, marks, steps = M.load(recording, poses)
    y, _, _, _ = M.label_frames(t, k, marks, steps, M.load_skips(recording))
    streams = [(k, y)]
    if not synthetic:
        streams += [(M.augment(k, rng, scale=rng.uniform(lo, hi)), y) for lo, hi in SCALES]
    streams += [(M.mirror(s), mirror_labels(l)) for s, l in streams]
    X, Y = [], []
    for s, l in streams:
        X.append(M.move_features(t, s, M.FEATURE_SPEC)[l >= 0])
        Y.append(l[l >= 0])
    return np.concatenate(X), np.concatenate(Y)


def main():
    out = pathlib.Path(sys.argv[1])
    args = sys.argv[2:]
    synthetic_weight = 0.5
    if "--label-shift" in args:
        i = args.index("--label-shift")
        M.LABEL_SHIFT = float(args[i + 1])
        del args[i : i + 2]
    if "--synthetic-weight" in args:
        i = args.index("--synthetic-weight")
        synthetic_weight = float(args[i + 1])
        del args[i : i + 2]
    synthetic = []
    if "--synthetic" in args:
        i = args.index("--synthetic")
        args, synthetic = args[:i], M.sources(args[i + 1 :])
    pairs = M.sources(args)
    rng = np.random.default_rng(1)
    parts = [dataset(r, p, rng) for r, p in pairs]
    real = sum(len(p[1]) for p in parts)
    parts += [dataset(r, p, rng, synthetic=True) for r, p in synthetic]
    X = np.concatenate([p[0] for p in parts])
    Y = np.concatenate([p[1] for p in parts])
    source = np.r_[np.ones(real), np.full(len(Y) - real, synthetic_weight)]
    # NOTE: The classes are balanced as in the real recordings, so that the synthetic ones do not shift the balance.
    counts = np.bincount(Y[:real], minlength=len(M.CLASSES)).astype(float)
    w = 1.0 / np.maximum(counts, 1)
    w = np.minimum((w / w[Y].mean())[Y], 20.0) * source
    model = M.classifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.15,
        subsample=0.8,
        colsample_bytree=0.5,
        tree_method="hist",
        n_jobs=-1,
        num_class=len(M.CLASSES),
        objective="multi:softprob",
        random_state=1,
    )
    model.fit(X, Y, sample_weight=w)
    out.mkdir(parents=True, exist_ok=True)
    model.get_booster().save_model(str(out / "moves_xgboost.json"))
    description = {
        "classes": M.CLASSES,
        "offsets": M.FEATURE_SPEC["positions"],
        "features": M.FEATURE_SPEC,
        "format": "xgboost",
        "model": "moves_xgboost.json",
        "trained_on": [pathlib.Path(r).name for r, _ in pairs],
        "label_shift": M.LABEL_SHIFT,
        **({"synthetic": {"recordings": len(synthetic), "weight": synthetic_weight, "made_by": "dev/moves/synth_kids.py"}} if synthetic else {}),
        "samples": int(len(Y)),
        "note": "Made with dev/moves/ml/export.py; see dev/moves/README.md.",
    }
    (out / "moves.json").write_text(json.dumps(description, indent=2) + "\n")
    print(f"Trained on {len(Y)} samples; wrote {out}/moves.json and moves_xgboost.json")


if __name__ == "__main__":
    main()
