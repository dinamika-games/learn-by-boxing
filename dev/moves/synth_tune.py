"""Tune the knobs of synth_kids.py against a discriminator of real vs synthetic (the cross-entropy method).

    venv-ml/bin/python dev/moves/synth_tune.py <knobs.json> <real recording> ... [--rounds 4] [--pool 40]

Each round draws a pool of knob settings from the current distribution, makes a short session of the
game of the signs with each (a kid, or with --adults, an adult as often), and trains a discriminator (XGBoost on
the features of the game) on the real recordings against half of the pool, to score the other half,
and the other way round. Each session's realism is the mean probability of "real" over its frames; the
most realistic quarter makes the distribution of the next round. Prints, per round, how well the
discriminator tells them apart (AUC on the sessions, real and synthetic, it did not see) and the knobs; writes the mean of
the last distribution into <knobs.json>, for synth_kids.py --knobs.
"""

import argparse
import json
import multiprocessing
import pathlib
import sys
import tempfile

import numpy as np
import xgboost as xgb

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent / "ml"))
import moves_ml as M  # noqa: E402
import synth_kids as S  # noqa: E402

# How each knob is drawn: scales log-normally around their mean, probabilities and shifts normally (clipped).
SCALES = ["jitter", "wander", "blur", "speed", "sway", "fidget", "framing"]
PROBS = ["busy", "hard", "bounce", "guard", "wild"]
SHIFTS = ["score"]
NAMES = SCALES + PROBS + SHIFTS
FRAMES = 1500  # at most, per session, for the discriminator


def draw(rng, mean, sd):
    k = {}
    for i, n in enumerate(NAMES):
        v = rng.normal(mean[i], sd[i])
        k[n] = float(np.exp(v)) if n in SCALES else float(np.clip(v, 0.0, 1.0)) if n in PROBS else float(v)
    return k


def encode(k):
    return np.array([np.log(k[n]) if n in SCALES else k[n] for n in NAMES])


def make(args):
    out, i, seed, knobs, adults = args
    S.KNOBS.update(knobs)
    rng = np.random.default_rng(seed)
    if rng.random() >= adults:
        person = S.Kid(rng, f"kid{i}", float(rng.uniform(1.12, 1.48)), guard=float(np.clip(knobs["guard"] + rng.uniform(-0.1, 0.1), 0, 1)), speed=float(rng.uniform(0.8, 1.3)))
    else:
        person = S.Kid(rng, f"adult{i}", float(rng.uniform(1.58, 1.92)), guard=float(rng.uniform(0.6, 0.95)), speed=float(rng.uniform(1.1, 1.5)), adult=True)
    name = f"tune-{i}"
    S.write(pathlib.Path(out), name, rng, person, 1.5, nopunch=rng.random() < 0.25)
    return i, frames(str(pathlib.Path(out) / f"{name}.zip"), rng)


def frames(path, rng):
    t, k, marks, steps = M.load(path)
    y, _, _, _ = M.label_frames(t, k, marks, steps, M.load_skips(path))
    i = np.where(y >= 0)[0]
    if len(i) > FRAMES:
        i = np.sort(rng.choice(i, FRAMES, replace=False))
    return M.move_features(t, k, M.FEATURE_SPEC, rows=i)


def discriminate(real, fake):
    X = np.concatenate([real, fake])
    y = np.r_[np.ones(len(real)), np.zeros(len(fake))]
    w = np.where(y == 1, 0.5 / len(real), 0.5 / len(fake)) * len(y)
    params = {"objective": "binary:logistic", "max_depth": 4, "eta": 0.3, "subsample": 0.8, "colsample_bytree": 0.5, "nthread": 4, "tree_method": "hist", "max_bin": 64}
    return xgb.train(params, xgb.DMatrix(X, label=y, weight=w), 60)


def auc(y, p):
    o = np.argsort(p)
    r = np.empty(len(p))
    r[o] = np.arange(1, len(p) + 1)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("real", nargs="+")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--pool", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--adults", type=float, default=0.0, help="the share of adults in the pool (tune the kids against the real kids)")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    real = [frames(p, rng) for p, _ in M.sources(args.real)]
    mean = encode(S.KNOBS)
    sd = np.array([0.4 if n in SCALES else 0.2 if n in PROBS else 0.1 for n in NAMES])
    with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(4) as pool:
        for r in range(args.rounds):
            knobs = [draw(rng, mean, sd) for _ in range(args.pool)]
            jobs = [(tmp, i, int(rng.integers(1 << 31)), k, args.adults) for i, k in enumerate(knobs)]
            fake = dict(pool.imap_unordered(make, jobs))
            realism = np.zeros(args.pool)
            ys, ps = [], []
            for fold in (0, 1):
                train = np.concatenate([fake[i] for i in range(args.pool) if i % 2 != fold])
                d = discriminate(np.concatenate([x for j, x in enumerate(real) if j % 2 != fold]), train)
                for i in range(args.pool):
                    if i % 2 == fold:
                        p = d.predict(xgb.DMatrix(fake[i]))
                        realism[i] = p.mean()
                        ps.append(p)
                        ys.append(np.zeros(len(p)))
                held = np.concatenate([x for j, x in enumerate(real) if j % 2 == fold])
                ps.append(d.predict(xgb.DMatrix(held)))
                ys.append(np.ones(len(held)))
            elite = np.argsort(-realism)[: max(args.pool // 4, 2)]
            codes = np.stack([encode(knobs[i]) for i in elite])
            mean = 0.3 * mean + 0.7 * codes.mean(axis=0)
            sd = np.maximum(0.3 * sd + 0.7 * codes.std(axis=0), [0.05 if n in SCALES else 0.03 if n in PROBS else 0.02 for n in NAMES])
            best = {n: round(float(np.exp(mean[i])) if n in SCALES else float(mean[i]), 3) for i, n in enumerate(NAMES)}
            print(f"round {r + 1}: realism of the pool {realism.mean():.3f} (best quarter {realism[elite].mean():.3f}), "
                  f"AUC {auc(np.concatenate(ys), np.concatenate(ps)):.3f}", flush=True)
            print("  " + ", ".join(f"{n} {v}" for n, v in best.items()), flush=True)
            args.out.write_text(json.dumps(best, indent=2) + "\n")


if __name__ == "__main__":
    main()
