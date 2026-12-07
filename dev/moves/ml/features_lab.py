"""Compare feature sets for the move classifier, in about a minute each.

    venv-ml/bin/python dev/moves/ml/features_lab.py [--sets current,kin,...] [--holdout <rec> ...] <recording> ...

Each recording in turn is the test, and the model (as quick.py: mirrored copies, every second frame,
60 rounds) is trained on all the others; with --holdout, those recordings are only tested, on a
model trained on all the others. Per set: the called punches classified, the uppercuts, the false
moves a minute (of the frames of none), over all the tests.

The sets (SETS): "current" is the game's (the last 4 poses, 0.1 s apart, relative to the shoulders,
in units of the torso); the others add to it or replace it, see the functions below.
"""

import argparse
import time

import numpy as np

import moves_ml as M
import quick

POINTS = M.POINTS
ARMS = {"left": (5, 7, 9), "right": (6, 8, 10)}  # shoulder, elbow, wrist


def window(t, k, offsets):
    """[N, T, 17, 3]: the poses at t - offsets, oldest first; the shoulder centre now; the scales."""
    offsets = np.sort(np.asarray(offsets))[::-1]
    w = M.interpolate(t, k, (t[:, None] - offsets[None, :]).ravel()).reshape(len(t), len(offsets), 17, 3)
    sh = (k[:, 5, :2] + k[:, 6, :2]) / 2
    return w, sh, M.body_scales(t, k), offsets


def positions(t, k, offsets):
    w, sh, scale, _ = window(t, k, offsets)
    rel = (w[:, :, POINTS, :2] - sh[:, None, None]) / scale[:, None, None, None]
    score = w[:, :, [9, 10], 2].min(axis=1)
    return [rel.reshape(len(t), -1), score]


def kinematics(t, k, offsets, stats_offsets=None):
    """Per arm, at each pose of the window: the wrist relative to its own shoulder, how far it
    reaches (the extension), the angle of the elbow, the directions of the forearm and of the upper
    arm (cos, sin); between the poses: the velocity of the wrist (relative to the shoulders) and its
    speed. Over the window: the peak speed and when it was, the net displacement of the wrist."""
    w, sh, scale, offs = window(t, k, offsets)
    dt = -np.diff(offs)  # > 0
    parts = []
    for s, e, wr in ARMS.values():
        S, E, W = w[:, :, s, :2], w[:, :, e, :2], w[:, :, wr, :2]
        rel = (W - S) / scale[:, None, None]
        ext = np.linalg.norm(rel, axis=-1)
        a, b = S - E, W - E
        cos_elbow = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-6)
        fore = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-6)
        upper = (E - S) / np.maximum(np.linalg.norm(E - S, axis=-1, keepdims=True), 1e-6)
        centre = (w[:, :, 5, :2] + w[:, :, 6, :2]) / 2
        wrist = (W - centre) / scale[:, None, None]
        v = np.diff(wrist, axis=1) / dt[None, :, None]
        speed = np.linalg.norm(v, axis=-1)
        parts += [rel.reshape(len(t), -1), ext, cos_elbow, fore.reshape(len(t), -1), upper.reshape(len(t), -1),
                  v.reshape(len(t), -1), speed, speed.max(1, keepdims=True), speed.argmax(1)[:, None].astype(float),
                  (wrist[:, -1] - wrist[:, 0]), ext.max(1, keepdims=True) - ext.min(1, keepdims=True)]
    if stats_offsets is not None:
        # a longer look back, only as statistics: how much each wrist moved, how high it was
        lw, lsh, lscale, loffs = window(t, k, stats_offsets)
        for _, _, wr in ARMS.values():
            centre = (lw[:, :, 5, :2] + lw[:, :, 6, :2]) / 2
            wrist = (lw[:, :, wr, :2] - centre) / lscale[:, None, None]
            v = np.linalg.norm(np.diff(wrist, axis=1), axis=-1) / (-np.diff(loffs))[None]
            parts += [v.mean(1, keepdims=True), v.max(1, keepdims=True), wrist.min(1), wrist.max(1), wrist.std(1)]
    return parts


def smooth(t, k, span=0.1):
    """The poses blurred over time, causally (the game has only the past): each the average of the
    poses of the last `span` seconds, weighted by a triangle (the newest the most) and by their scores."""
    out = np.empty_like(k)
    start = np.searchsorted(t, t - span, side="left")
    for i in range(len(t)):
        a = start[i]
        w = (1.0 - (t[i] - t[a : i + 1]) / (span + 1e-6))[:, None] * np.maximum(k[a : i + 1, :, 2], 1e-3)
        out[i, :, :2] = (k[a : i + 1, :, :2] * w[..., None]).sum(0) / w.sum(0)[:, None]
        out[i, :, 2] = k[i, :, 2]
    return out


def extras(t, k, offsets):
    """From the literature (see the report in the commit): the acceleration of the wrists, how far
    from the face, the other wrist and the other shoulder they are, the foreshortening of the arms
    (their length in the picture over the width of the shoulders: a jab towards the camera barely
    moves the wrist but shortens the arm), and the turn of the trunk (shoulders over hips)."""
    w, sh, scale, offs = window(t, k, offsets)
    dt = -np.diff(offs)
    width = np.maximum(np.linalg.norm(w[:, :, 5, :2] - w[:, :, 6, :2], axis=-1), 1e-6)
    hips = np.maximum(np.linalg.norm(w[:, :, 11, :2] - w[:, :, 12, :2], axis=-1), 1e-6)
    parts = [width / scale[:, None], width / hips]
    for (s, e, wr), (os_, _, owr) in zip(ARMS.values(), list(ARMS.values())[::-1]):
        W = w[:, :, wr, :2]
        centre = (w[:, :, 5, :2] + w[:, :, 6, :2]) / 2
        wrist = (W - centre) / scale[:, None, None]
        v = np.diff(wrist, axis=1) / dt[None, :, None]
        acc = np.diff(v, axis=1) / dt[None, 1:, None]
        arm = (np.linalg.norm(w[:, :, e, :2] - w[:, :, s, :2], axis=-1) + np.linalg.norm(W - w[:, :, e, :2], axis=-1)) / width
        parts += [acc.reshape(len(t), -1), np.linalg.norm(acc, axis=-1).max(1, keepdims=True), arm, np.diff(arm, axis=1),
                  np.linalg.norm(W - w[:, :, 0, :2], axis=-1) / scale[:, None],
                  np.linalg.norm(W - w[:, :, owr, :2], axis=-1) / scale[:, None],
                  np.linalg.norm(W - w[:, :, os_, :2], axis=-1) / scale[:, None]]
    return parts


def _game_window(t, k, offsets):
    w, _, scale, offs = window(t, k, offsets)
    return w, scale, offs


def path(t, k, offsets=np.arange(7) * 0.05):
    """The shape of the path of each wrist (relative to the shoulders): its length over the net
    displacement (a jab is straight, a hook an arc), the signed turn of the velocity summed over the
    window (the hooks turn one way, left and right mirrored), the direction of the velocity at the
    peak speed in the frame of the shoulders (cos, sin), and the same for the elbow."""
    w, scale, offs = _game_window(t, k, offsets)
    dt = -np.diff(offs)
    centre = (w[:, :, 5, :2] + w[:, :, 6, :2]) / 2
    axis = _unit(w[:, -1, 6, :2] - w[:, -1, 5, :2])  # left shoulder -> right shoulder, now
    ortho = np.stack([-axis[:, 1], axis[:, 0]], -1)
    parts = []
    for joint in (9, 10, 7, 8):
        p = (w[:, :, joint, :2] - centre) / scale[:, None, None]
        v = np.diff(p, axis=1) / dt[None, :, None]
        speed = np.linalg.norm(v, axis=-1)
        length = (speed * dt[None]).sum(1)
        net = np.linalg.norm(p[:, -1] - p[:, 0], axis=-1)
        cross = v[:, :-1, 0] * v[:, 1:, 1] - v[:, :-1, 1] * v[:, 1:, 0]
        turn = (cross / np.maximum(speed[:, :-1] * speed[:, 1:], 1e-6)).sum(1)
        peak = v[np.arange(len(v)), speed.argmax(1)]
        d = _unit(peak)
        parts += [(length / np.maximum(net, 1e-3))[:, None].clip(0, 20), turn[:, None],
                  (d * axis).sum(-1, keepdims=True), (d * ortho).sum(-1, keepdims=True)]
    return parts


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def frame(t, k, offsets=np.arange(7) * 0.05):
    """The arms in the frame of the body, against tilts of the camera: x along the shoulders in
    units of their width, y along the torso in units of its length (from the floor the torso looks
    longer and the shoulders narrower). Per arm: the elbow and the wrist relative to the shoulder;
    the elbow over the wrist (the forearm upright for an uppercut, flat for a hook)."""
    w, scale, offs = _game_window(t, k, offsets)
    L, R = w[:, :, 5, :2], w[:, :, 6, :2]
    hips = (w[:, :, 11, :2] + w[:, :, 12, :2]) / 2
    centre = (L + R) / 2
    xa = R - L
    width = np.maximum(np.linalg.norm(xa, axis=-1, keepdims=True), 1e-6)
    ya = hips - centre
    height = np.maximum(np.linalg.norm(ya, axis=-1, keepdims=True), 1e-6)
    xu, yu = xa / width, ya / height
    parts = []
    for s, e, wr in ARMS.values():
        for a, b in ((s, e), (s, wr), (e, wr)):
            d = w[:, :, b, :2] - w[:, :, a, :2]
            parts += [(d * xu).sum(-1) / width[..., 0], (d * yu).sum(-1) / height[..., 0]]
    return parts


def conf(t, k, offsets=np.arange(7) * 0.05):
    """The scores of the elbows and the wrists at each pose (a fist towards the camera hides)."""
    w, _, _ = _game_window(t, k, offsets)
    return [w[:, :, j, 2] for j in (7, 8, 9, 10)]


def multi(t, k):
    """The velocities of the elbows and the wrists over 0.1 s and 0.2 s, at 0, 0.1 and 0.2 s back."""
    w, scale, offs = _game_window(t, k, np.arange(5) * 0.1)
    centre = (w[:, :, 5, :2] + w[:, :, 6, :2]) / 2
    parts = []
    for joint in (7, 8, 9, 10):
        p = (w[:, :, joint, :2] - centre) / scale[:, None, None]
        parts += [(p[:, 2:] - p[:, 1:-1]).reshape(len(t), -1) / 0.1, (p[:, 2:] - p[:, :-2]).reshape(len(t), -1) / 0.2]
    return parts


def game(t, k):
    return [M.move_features(t, k)]


SETS = {
    "game": game,
    "game+path": lambda t, k: game(t, k) + path(t, k),
    "game+frame": lambda t, k: game(t, k) + frame(t, k),
    "game+conf": lambda t, k: game(t, k) + conf(t, k),
    "game+multi": lambda t, k: game(t, k) + multi(t, k),
    "game+new": lambda t, k: game(t, k) + path(t, k) + frame(t, k) + conf(t, k) + multi(t, k),
    "current": lambda t, k: positions(t, k, np.arange(4) * 0.1),
    "dense": lambda t, k: positions(t, k, np.arange(7) * 0.05),
    "long": lambda t, k: positions(t, k, np.arange(7) * 0.1),
    "kin": lambda t, k: positions(t, k, np.arange(4) * 0.1) + kinematics(t, k, np.arange(7) * 0.05),
    "kin+long": lambda t, k: positions(t, k, np.arange(4) * 0.1) + kinematics(t, k, np.arange(7) * 0.05, np.arange(11) * 0.1),
    "kin-only": lambda t, k: positions(t, k, [0.0])[1:] + kinematics(t, k, np.arange(7) * 0.05, np.arange(11) * 0.1),
    "kin+long+smooth": lambda t, k: (lambda ks: positions(t, ks, np.arange(4) * 0.1) + kinematics(t, ks, np.arange(7) * 0.05, np.arange(11) * 0.1))(smooth(t, k)),
    "kin+long+extras": lambda t, k: positions(t, k, np.arange(4) * 0.1) + kinematics(t, k, np.arange(7) * 0.05, np.arange(11) * 0.1) + extras(t, k, np.arange(7) * 0.05),
    "all+smooth": lambda t, k: (lambda ks: positions(t, ks, np.arange(4) * 0.1) + kinematics(t, ks, np.arange(7) * 0.05, np.arange(11) * 0.1) + extras(t, ks, np.arange(7) * 0.05))(smooth(t, k)),
    # NOTE: Looks 0.15 s into the future: the game would decide 0.15 s after the peak of the punch.
    "kin+long+ahead": lambda t, k: positions(t, k, np.arange(4) * 0.1) + kinematics(t, k, np.arange(-3, 7) * 0.05, np.arange(11) * 0.1),
}


class Rec:
    def __init__(self, recording, poses):
        self.name = M.pathlib.Path(recording).stem
        self.t, self.k, marks, steps = M.load(recording, poses)
        self.y, _, _, self.events = M.label_frames(self.t, self.k, marks, steps, M.load_skips(recording))
        self.fps = len(self.t) / max(self.t[-1] - self.t[0], 1e-6)

    def featurize(self, kind):
        f = lambda kk: np.hstack(SETS[kind](self.t, kk)).astype(np.float32)  # noqa: E731
        self.X = f(self.k)
        every = np.zeros(len(self.t), bool)
        every[::2] = True
        keep = (self.y >= 0) & every
        self.train_X = np.concatenate([self.X[keep], f(M.mirror(self.k))[keep]])
        self.train_y = np.concatenate([self.y[keep], quick.mirror_labels(self.y)[keep]])
        self.test = self  # quick.score reads t, y, events, fps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets", default=",".join(SETS))
    parser.add_argument("--holdout", nargs="+", default=[], help="recordings only to test on")
    parser.add_argument("--last", action="store_true", help="quick: train once on all but the last recording, test on the last (and the holdout)")
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    recs = [Rec(r, p) for r, p in M.sources(args.files)]
    held = [Rec(r, p) for r, p in M.sources(args.holdout)]
    print(f"{'set':<16s} {'features':>8s}  {'classified':>10s} {'uppercuts':>9s} {'false/min':>9s}" + ("   holdout: classified  false/min" if held else ""))
    for kind in args.sets.split(","):
        start = time.time()
        for r in recs + held:
            r.featurize(kind)
        total = np.zeros(6)
        for test in recs[-1:] if args.last else recs:
            model = quick.fit([r for r in recs if r is not test])
            total += quick.score(test, model.predict_proba(test.X))
        line = f"{kind:<16s} {recs[0].X.shape[1]:>8d}  {total[0] / total[3]:10.0%} {total[1] / max(total[2], 1):9.0%} {total[4] / max(total[5], 1e-6):9.1f}"
        if held:
            model = model if args.last else quick.fit(recs)
            h = sum(quick.score(r, model.predict_proba(r.X)) for r in held)
            line += f"   {h[0] / max(h[3], 1):19.0%} {h[4] / max(h[5], 1e-6):10.1f}"
        print(line + f"   ({time.time() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
