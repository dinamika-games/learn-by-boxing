"""Train and evaluate a move classifier on the top-down poses of a labelled recording.

Kept deliberately simple, so that the features are computed the same in the game
(src/vision/moveFeatures.ts):

* the pose stream is resampled at fixed time offsets (0, 0.05, ..., 0.4 s back),
  by linear interpolation, so the frame rate does not matter;
* every sample is expressed relative to the middle of the shoulders *now*, in
  units of the body scale: the median torso length (mid-shoulders to mid-hips)
  over the last 2 s; so the features are scale invariant.
"""

import json
import os
import pathlib
import sys
import zipfile

import numpy as np

# COCO: nose, shoulders, elbows, wrists, hips, knees. Not the ankles: whether the camera sees
# the feet depends on the player's height and the camera (it saw a child's, not an adult's), and
# with them the classifier made five times more false moves on the child. Keep in sync with
# POINTS in src/vision/moveFeatures.ts.
POINTS = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
# NOTE: swap left and right when mirroring
MIRROR = {
    0: 0,
    5: 6,
    6: 5,
    7: 8,
    8: 7,
    9: 10,
    10: 9,
    11: 12,
    12: 11,
    13: 14,
    14: 13,
    15: 16,
    16: 15,
}
OFFSETS = np.arange(0, 9) * 0.05  # seconds back
SCALE_HISTORY = 2.0

# NOTE: Only the punches of the game (the straights are the jabs), and "none" for everything
# else: no guard, no block, no kicks. Keep in sync with the calls of the plans (plans/*.csv).
CLASSES = [
    "none",
    "straight_left",
    "straight_right",
    "hook_left",
    "hook_right",
    "uppercut_left",
    "uppercut_right",
]


def mirror_class(name):
    if name.endswith("_left"):
        return name[:-5] + "_right"
    if name.endswith("_right"):
        return name[:-6] + "_left"
    return name


# ---------------------------------------------------------------- the recordings
#
# A recording is two files, <name>.jsonl and <name>.poses.jsonl (see dev/moves/record.py), and
# optionally <name>.skip.csv; or a zip of them (e.g., test_data/), read without unzipping it.


def sources(args):
    """The recordings of the command line, as (recording, poses): each a .zip, or a pair of
    <recording.jsonl> <poses.jsonl>. The poses of a zip are None (they are in it)."""
    out, i = [], 0
    while i < len(args):
        if args[i].endswith(".zip"):
            out.append((args[i], None))
            i += 1
        elif i + 1 < len(args) and not args[i + 1].endswith(".zip"):
            out.append((args[i], args[i + 1]))
            i += 2
        else:
            raise SystemExit(f"Give each recording as a .zip, or as a pair <recording.jsonl> <poses.jsonl>: {args[i]}")
    return out


def _member(names, kind):
    if kind == "poses":
        found = [n for n in names if n.endswith(".poses.jsonl")]
    elif kind == "skip":
        found = [n for n in names if n.endswith(".skip.csv")]
    else:
        found = [n for n in names if n.endswith(".jsonl") and not n.endswith(".poses.jsonl")]
    return found[0] if len(found) == 1 else None


def read_text(recording, kind, poses_path=None):
    """The text of the recording ("recording"), of its poses ("poses") or of its skips ("skip",
    None if there are none), from the files or from inside the zip."""
    recording = pathlib.Path(recording)
    if recording.suffix == ".zip":
        with zipfile.ZipFile(recording) as z:
            name = _member(z.namelist(), kind)
            if name is not None:
                return z.read(name).decode("utf-8")
        if kind != "skip":
            raise SystemExit(f"{recording} holds no single {'<name>.poses.jsonl' if kind == 'poses' else '<name>.jsonl'}.")
        path = recording.with_suffix(".skip.csv")
    elif kind == "recording":
        return recording.read_text()
    elif kind == "poses":
        return pathlib.Path(poses_path or recording.with_suffix(".poses.jsonl")).read_text()
    else:
        path = recording.with_suffix(".skip.csv")
    return path.read_text() if path.exists() else None


def rows_of(recording, kind="recording", poses_path=None):
    return [json.loads(line) for line in read_text(recording, kind, poses_path).splitlines() if line.strip()]


def load(recording, poses_path=None):
    rows = rows_of(recording)
    marks = [(r["t"], r["name"][5:], r["label"]) for r in rows if r["kind"] == "mark"]
    steps = {}
    for r in rows:
        if r.get("label"):
            a = steps.setdefault(r["label"], [r["t"], r["t"]])
            a[1] = r["t"]
    ps = rows_of(recording, "poses", poses_path)
    t = np.array([p["t"] for p in ps])
    k = np.array([p["pose"] for p in ps], dtype=np.float64).reshape(-1, 17, 3)
    if UPSAMPLE_BELOW and len(t) > 1 and len(t) / (t[-1] - t[0]) < UPSAMPLE_BELOW:
        t, k = upsample(t, k)
    return t, k, marks, steps


# NOTE: A recording of fewer frames a second than this (e.g., made while the computer was busy)
# is resampled to UPSAMPLE_RATE, so that its moves get as many labelled frames as those of the
# others, and look as the game sees them. 0 turns it off.
UPSAMPLE_BELOW = 20.0
UPSAMPLE_RATE = 30.0
# Across longer gaps (the player not seen), nothing is made up.
UPSAMPLE_MAX_GAP = 0.3


def upsample(t, k, rate=None, max_gap=UPSAMPLE_MAX_GAP):
    """The poses at `rate` frames a second, interpolated linearly between the recorded ones
    (which are kept), but not across gaps longer than max_gap."""
    rate = rate or UPSAMPLE_RATE
    times = []
    for a, b in zip(t[:-1], t[1:]):
        times.append(a)
        if b - a <= max_gap:
            n = int((b - a) * rate)
            times.extend(a + (b - a) * np.arange(1, n) / n)
    times.append(t[-1])
    times = np.array(times)
    return times, interpolate(t, k, times)


def load_skips(recording):
    """The time ranges to leave out of the training, from <recording>.skip.csv if it exists (in
    the zip, or next to it).

    Each line is "start,end,reason" in the time of the recording (seconds), e.g.
    "180.0,199.5,someone else in the picture"; lines starting with # are comments.
    """
    text = read_text(recording, "skip")
    if text is None:
        return []
    skips = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        start, end = line.split(",")[:2]
        skips.append((float(start), float(end)))
    return skips


# ---------------------------------------------------------------- features


def torso(k):
    sh = (k[..., 5, :2] + k[..., 6, :2]) / 2
    hip = (k[..., 11, :2] + k[..., 12, :2]) / 2
    return sh, np.linalg.norm(sh - hip, axis=-1)


def body_scales(t, k):
    """The median torso length over the last SCALE_HISTORY seconds, per frame."""
    _, length = torso(k)
    # NOTE: All the windows at once (as a loop, this took most of the time of the features): each
    # frame's window is the frames from the first within SCALE_HISTORY up to it, padded with NaN
    # to the longest window, so that one nanmedian does them all.
    start = np.searchsorted(t, t - SCALE_HISTORY, side="left")
    width = int((np.arange(len(t)) - start).max()) + 1
    padded = np.concatenate([np.full(width - 1, np.nan), length])
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)  # windows[i] ends at frame i
    columns = np.arange(width)[None, :]
    inside = columns >= (width - 1 - (np.arange(len(t)) - start))[:, None]
    return np.nanmedian(np.where(inside, windows, np.nan), axis=1)


def interpolate(t, k, at):
    """The poses at the times `at` (clamped to the stream), linearly interpolated."""
    at = np.clip(at, t[0], t[-1])
    j = np.searchsorted(t, at, side="right") - 1
    j = np.clip(j, 0, len(t) - 2)
    w = ((at - t[j]) / np.maximum(t[j + 1] - t[j], 1e-6)).clip(0, 1)
    return k[j] * (1 - w)[:, None, None] + k[j + 1] * w[:, None, None]


def features(t, k, scales, i):
    """The feature vector of frame i (looking back over OFFSETS)."""
    window = interpolate(t, k, t[i] - OFFSETS)  # [9, 17, 3]
    sh_now = (k[i, 5, :2] + k[i, 6, :2]) / 2
    rel = (window[:, POINTS, :2] - sh_now) / scales[i]  # [steps, points, 2]
    score = window[:, [9, 10], 2].min(axis=0)  # wrists' confidence over the window
    return np.concatenate([rel.ravel(), score])


FEATURE_COUNT = len(OFFSETS) * len(POINTS) * 2 + 2


def all_features(t, k):
    scales = body_scales(t, k)
    return np.array([features(t, k, scales, i) for i in range(len(t))], dtype=np.float32)


# ---------------------------------------------------------------- augmentation


def augment(k, rng, scale=None, child=None, jitter=1.5):
    """A whole stream, with one random body: size, place, child-like proportions, jitter.

    The scale wobbles slightly from frame to frame (as the size of a detected
    body does), and every keypoint jitters by `jitter` pixels.
    """
    k = k.copy()
    s = scale if scale is not None else rng.uniform(0.5, 1.3)
    if child is None:
        child = rng.random() < 0.5
    limbs = rng.uniform(0.8, 0.95) if child else rng.uniform(0.95, 1.05)  # children: shorter limbs
    head = rng.uniform(1.1, 1.3) if child else rng.uniform(0.95, 1.05)  # children: a bigger head
    xy = k[..., :2]
    sh = (xy[:, 5] + xy[:, 6]) / 2
    hip = (xy[:, 11] + xy[:, 12]) / 2
    # limbs: scale each segment and re-chain from the shoulder / hip
    for a, b, c in ((5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16)):
        upper = xy[:, b] - xy[:, a]
        lower = xy[:, c] - xy[:, b]
        xy[:, b] = xy[:, a] + upper * limbs
        xy[:, c] = xy[:, b] + lower * limbs
    xy[:, 0] = sh + (xy[:, 0] - sh) * head
    centre = hip.mean(axis=0)
    shift = rng.uniform(-80, 80, size=2)
    wobble = s * (1.0 + np.convolve(rng.normal(0, 0.01, len(xy)), np.ones(5) / 5, mode="same"))
    xy[:] = (xy - centre) * wobble[:, None, None] + centre + shift
    # NOTE: jitter in pixels, so a small (child-sized or far) body is relatively noisier
    xy += rng.normal(0, jitter, size=xy.shape)
    return k


def mirror(k, width=640.0):
    m = k.copy()
    for a, b in MIRROR.items():
        m[:, a] = k[:, b]
    m[..., 0] = width - m[..., 0]
    # the 4 face points we do not use stay as they are
    return m


# ---------------------------------------------------------------- the model


MAX_BIN = 64  # the bins of a feature in the histogram method of XGBoost


class Classifier:
    """An XGBoost model of all the CLASSES, as XGBClassifier, but it trains also when some class
    has no samples (the recordings of punches only have no kicks): the booster then gives that
    class a low probability. Takes the parameters of XGBClassifier."""

    def __init__(self, n_estimators=100, random_state=0, num_class=None, **params):
        import xgboost as xgb

        self._xgb = xgb
        self.rounds = n_estimators
        params.setdefault("objective", "multi:softprob")
        self.params = {**params, "num_class": num_class or len(CLASSES), "seed": random_state}
        if "learning_rate" in self.params:
            self.params["eta"] = self.params.pop("learning_rate")
        if "n_jobs" in self.params:
            # NOTE: As in scikit-learn, -1 is all the cores.
            n = self.params.pop("n_jobs")
            self.params["nthread"] = n if n and n > 0 else os.cpu_count()
        if self.params.get("tree_method") == "hist":
            # NOTE: Coarser bins than the default 256 train faster (export.py on 1.05 million rows: 11 minutes, where
            # it did not finish in an hour with a DMatrix of 256 bins).
            self.params.setdefault("max_bin", MAX_BIN)
        self.booster = None

    def fit(self, X, y, sample_weight=None):
        if self.params.get("tree_method") == "hist":
            # NOTE: The histogram method needs only the bins, so keep them instead of a copy of X.
            data = self._xgb.QuantileDMatrix(
                X, label=y, weight=sample_weight, max_bin=self.params["max_bin"], nthread=self.params.get("nthread")
            )
        else:
            data = self._xgb.DMatrix(X, label=y, weight=sample_weight)
        self.booster = self._xgb.train(self.params, data, num_boost_round=self.rounds)
        return self

    def predict_proba(self, X):
        return self.booster.predict(self._xgb.DMatrix(X))

    def get_booster(self):
        return self.booster


def classifier(**params):
    return Classifier(**params)


# ---------------------------------------------------------------- labels


def label_frames(t, k, marks, steps, skips=()):
    """Per frame: the class index, the event id (or -1), and the repetition index for the split.

    The frames in the skips (see load_skips) and the calls made in them are left out; so are
    the frames just after a skip, whose features still look back into it.
    """
    y = np.full(len(t), -1)  # -1: unlabelled, ignored
    event = np.full(len(t), -1)
    fold = np.full(len(t), -1)
    events = []

    sh = (k[:, 5, :2] + k[:, 6, :2]) / 2
    hip = (k[:, 11, :2] + k[:, 12, :2]) / 2
    _, length = torso(k)
    scale = np.median(length)

    def window(a, b):
        return np.where((t >= a) & (t <= b))[0]

    def peak_wrist(side, a, b):
        w = 9 if side == "left" else 10
        idx = window(a, b)
        rest = k[idx[0], w, :2] - sh[idx[0]]
        d = np.linalg.norm((k[idx, w, :2] - sh[idx]) - rest, axis=1)
        return t[idx[np.argmax(d)]]

    # static steps: none, split into 5 time chunks for the folds
    # NOTE: A plan recorded in several rounds labels the steps of the later ones "<label> #<round>".
    for name, (a, b) in steps.items():
        if name.split(" #")[0] not in NONE_STEPS:
            continue
        idx = window(a + 0.5, b - 0.2)
        y[idx] = 0
        fold[idx] = np.arange(len(idx)) * 5 // len(idx)

    count = {}
    calls = [(tc, n, lab) for tc, n, lab in marks]
    for ci, (tc, n, lab) in enumerate(calls):
        rep = count.get(lab, 0)
        count[lab] = rep + 1
        nxt = calls[ci + 1][0] if ci + 1 < len(calls) and calls[ci + 1][2] == lab else steps[lab][1]
        anchors = []
        if n.startswith(("straight_", "hook_", "uppercut_")):
            side = n.rsplit("_", 1)[1]
            # NOTE: Up to the next call of the step, else up to LATEST: a call out of the blue (active.py) is answered late.
            end = calls[ci + 1][0] if ci + 1 < len(calls) and calls[ci + 1][2] == lab else tc + LATEST
            anchors.append((n, peak_wrist(side, tc + 0.15, min(end, tc + LATEST))))
        elif n == "one_two":
            pl = peak_wrist("left", tc + 0.1, tc + 1.2)
            pr = peak_wrist("right", pl + 0.1, pl + 1.0)
            anchors += [("straight_left", pl), ("straight_right", pr)]
        else:
            raise ValueError(f"Unknown call {n!r} at {tc:.1f} s: the moves are {CLASSES[1:]}")
        for cls, at in anchors:
            eid = len(events)
            # NOTE: With LABEL_SHIFT, the frames labelled as the punch (and its "t") come later than its peak.
            events.append({"class": cls, "t": at + LABEL_SHIFT, "fold": rep % 5, "call": tc})
            idx = window(at - 0.05 + LABEL_SHIFT, at + 0.15 + LABEL_SHIFT)
            y[idx] = CLASSES.index(cls)
            event[idx] = eid
            fold[idx] = rep % 5
        # the rest of a move step, away from the move: none
        if anchors:
            idx = window(tc - 0.2, nxt - 0.1)
            far = np.ones(len(idx), bool)
            for _, at in anchors:
                far &= np.abs(t[idx] - at) > 0.6
            sel = idx[far & (y[idx] == -1)]
            y[sel] = 0
            fold[sel] = rep % 5
    for a, b in skips:
        y[(t >= a) & (t <= b + LOOK_BACK)] = -1
    kept = [e for e in events if not any(a <= e["call"] <= b for a, b in skips)]
    renumber = {id(e): i for i, e in enumerate(kept)}
    event = np.array([renumber.get(id(events[e]), -1) if e >= 0 else -1 for e in event])
    event[y < 0] = -1
    return y, event, fold, kept


# How late after its call the peak of a punch is looked for, at most: in the sessions of active.py
# the player reads a new call each time, and the punches peak 1.2 to 2.2 s after it.
LATEST = 2.4

# How much later than the peak of a punch its frames are labelled (seconds). Later, the features (which
# only look back) see the arm come back, which tells a punch from an arm stretched out and held (pointing,
# stretching, wiping the face); the game then recognizes the punch that much later.
LABEL_SHIFT = 0.0

# The steps of the plans (plans/*.csv) without moves: all of them is "none".
NONE_STEPS = {
    "stand 1", "guard", "look around", "bounce", "bounce 2", "stand 2",
    # plans/nopunch.csv:
    "move around", "rest", "wipe", "point", "talk", "stretch",
    # sign_game.py: between the levels (the song played back, the next move shown) and before the first
    "break",
}


# The span of the features into the past (see FEATURE_SPEC), a little more: the frames after a skip are left out so long.
LOOK_BACK = 1.05


if __name__ == "__main__":
    ((recording, poses),) = sources(sys.argv[1:])
    t, k, marks, steps = load(recording, poses)
    y, event, fold, events = label_frames(t, k, marks, steps, load_skips(recording))
    import collections

    print(collections.Counter(CLASSES[c] for c in y if c >= 0))
    print(len(events), "events")


def sequences(t, k, offsets):
    """[N, T, 2 * points] oldest first, relative to the shoulders now, in body scales; plus [N, 2] wrist scores.

    The reference of src/vision/moveFeatures.ts: the features of
    frame i are seq[i].ravel() followed by score[i].
    """
    scales = body_scales(t, k)
    at = (t[:, None] - offsets[None, :]).ravel()
    w = interpolate(t, k, at).reshape(len(t), len(offsets), 17, 3)
    sh = (k[:, 5, :2] + k[:, 6, :2]) / 2
    rel = (w[:, :, POINTS, :2] - sh[:, None, None, :]) / scales[:, None, None, None]
    seq = rel.reshape(len(t), len(offsets), -1)[:, ::-1].astype(np.float32)
    score = w[:, :, [9, 10], 2].min(axis=1).astype(np.float32)
    return seq, score


# ---------------------------------------------------------------- the features of the game
#
# The reference of src/vision/moveFeatures.ts (the parity test checks it, see parity_cases.py).
# A spec describes them; the model's moves.json carries it ("features"):
#
# * {"kind": "positions", "positions": offsets}: the poses at the offsets (seconds back), relative
#   to the shoulders now, in body scales, oldest first; then the lowest score of each wrist over
#   them (the first models; see sequences());
# * {"kind": "kinematics", "positions": ..., "kinematics": ..., "stats": ...}: the same positions,
#   then per arm the kinematics over the "kinematics" offsets, the statistics of the wrists over the
#   longer "stats" offsets, and the extras (see kinematics(), wrist_stats(), extras()). Compared in
#   ml/features_lab.py ("kin+long+extras"): the trees need the velocities, the angles and the reach
#   spelled out, they hardly find them in a list of positions.

POSITIONS_SPEC = {"kind": "positions", "positions": [0.0, 0.1, 0.2, 0.3]}
FEATURE_SPEC = {
    "kind": "kinematics",
    "positions": [0.0, 0.1, 0.2, 0.3],
    "kinematics": [round(0.05 * i, 2) for i in range(7)],
    "stats": [round(0.1 * i, 1) for i in range(11)],
}
ARMS = ((5, 7, 9), (6, 8, 10))  # left, right: shoulder, elbow, wrist


def _window(t, k, offsets, rows, scale):
    """[R, T, 17, 3]: the poses of the rows at t - offsets, oldest first; and the offsets so."""
    offsets = np.sort(np.asarray(offsets, dtype=np.float64))[::-1]
    w = interpolate(t, k, (t[rows, None] - offsets[None, :]).ravel()).reshape(len(rows), len(offsets), 17, 3)
    return w, offsets


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def _wrists(w, scale):
    """Per arm, [R, T, 2]: the wrist relative to the middle of the shoulders at its time, in body scales."""
    centre = (w[:, :, 5, :2] + w[:, :, 6, :2]) / 2
    return [(w[:, :, wr, :2] - centre) / scale[:, None, None] for _, _, wr in ARMS]


def kinematics(w, offsets, scale):
    """Per arm, at each pose: the wrist relative to its own shoulder, its reach (the length of
    that), the cosine of the elbow, the directions of the forearm and of the upper arm; between the
    poses: the velocity of the wrist (relative to the shoulders, a second) and its speed; over the
    window: the peak speed, which step it was in, the net displacement and the range of the reach."""
    n = len(w)
    dt = -np.diff(offsets)
    parts = []
    for (s, e, wr), wrist in zip(ARMS, _wrists(w, scale)):
        S, E, W = w[:, :, s, :2], w[:, :, e, :2], w[:, :, wr, :2]
        rel = (W - S) / scale[:, None, None]
        reach = np.linalg.norm(rel, axis=-1)
        a, b = S - E, W - E
        cos = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-6)
        v = np.diff(wrist, axis=1) / dt[None, :, None]
        speed = np.linalg.norm(v, axis=-1)
        parts += [rel.reshape(n, -1), reach, cos, _unit(b).reshape(n, -1), _unit(E - S).reshape(n, -1),
                  v.reshape(n, -1), speed, speed.max(1, keepdims=True), speed.argmax(1)[:, None].astype(np.float64),
                  wrist[:, -1] - wrist[:, 0], reach.max(1, keepdims=True) - reach.min(1, keepdims=True)]
    return parts


def wrist_stats(w, offsets, scale):
    """Per arm, over a longer window: the mean and the peak speed of the wrist, its lowest and
    highest x and y, and their standard deviations."""
    dt = -np.diff(offsets)
    parts = []
    for wrist in _wrists(w, scale):
        speed = np.linalg.norm(np.diff(wrist, axis=1), axis=-1) / dt[None]
        parts += [speed.mean(1, keepdims=True), speed.max(1, keepdims=True), wrist.min(1), wrist.max(1), wrist.std(1)]
    return parts


def extras(w, offsets, scale):
    """The width of the shoulders (in body scales, and over that of the hips: the turn of the
    trunk); per arm: the acceleration of the wrist and its peak, the length of the arm in the
    picture over the width of the shoulders (a jab towards the camera shortens it) and its change,
    and how far the wrist is from the nose, from the other wrist and from the other shoulder."""
    n = len(w)
    dt = -np.diff(offsets)
    width = np.maximum(np.linalg.norm(w[:, :, 5, :2] - w[:, :, 6, :2], axis=-1), 1e-6)
    hips = np.maximum(np.linalg.norm(w[:, :, 11, :2] - w[:, :, 12, :2], axis=-1), 1e-6)
    parts = [width / scale[:, None], width / hips]
    for (s, e, wr), (os_, _, owr), wrist in zip(ARMS, ARMS[::-1], _wrists(w, scale)):
        W = w[:, :, wr, :2]
        v = np.diff(wrist, axis=1) / dt[None, :, None]
        acc = np.diff(v, axis=1) / dt[None, 1:, None]
        arm = (np.linalg.norm(w[:, :, e, :2] - w[:, :, s, :2], axis=-1) + np.linalg.norm(W - w[:, :, e, :2], axis=-1)) / width
        parts += [acc.reshape(n, -1), np.linalg.norm(acc, axis=-1).max(1, keepdims=True), arm, np.diff(arm, axis=1),
                  np.linalg.norm(W - w[:, :, 0, :2], axis=-1) / scale[:, None],
                  np.linalg.norm(W - w[:, :, owr, :2], axis=-1) / scale[:, None],
                  np.linalg.norm(W - w[:, :, os_, :2], axis=-1) / scale[:, None]]
    return parts


def move_features(t, k, spec=None, rows=None):
    """[R, F] float32: the features of the frames `rows` (all by default) of the stream t, k."""
    spec = spec or FEATURE_SPEC
    rows = np.arange(len(t)) if rows is None else np.asarray(rows)
    scale = body_scales(t, k)[rows]
    w, _ = _window(t, k, spec["positions"], rows, scale)
    sh = (k[rows, 5, :2] + k[rows, 6, :2]) / 2
    rel = (w[:, :, POINTS, :2] - sh[:, None, None]) / scale[:, None, None, None]
    parts = [rel.reshape(len(rows), -1), w[:, :, [9, 10], 2].min(axis=1)]
    if spec["kind"] == "kinematics":
        kw, koffs = _window(t, k, spec["kinematics"], rows, scale)
        sw, soffs = _window(t, k, spec["stats"], rows, scale)
        parts += kinematics(kw, koffs, scale) + wrist_stats(sw, soffs, scale) + extras(kw, koffs, scale)
    elif spec["kind"] != "positions":
        raise ValueError(f"Unknown kind of features: {spec['kind']}")
    return np.hstack(parts).astype(np.float32)


def feature_span(spec=None):
    """How far back the features look, in seconds."""
    spec = spec or FEATURE_SPEC
    return max(max(spec.get(key, [0.0])) for key in ("positions", "kinematics", "stats"))
