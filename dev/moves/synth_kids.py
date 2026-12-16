"""Synthetic sessions of children for the move classifier: 3D skeletons, projected into 2D.

    venv-ml/bin/python dev/moves/synth_kids.py <out dir> [--kids 3] [--sessions 2] [--minutes 4] [--seed 1]

No rendering and no pose network: the classifier only sees the 17 key points (COCO) of the pose
pipeline, so each child is a parametric 3D skeleton (proportions of a child, in units of its
torso), moved by keyframes (the wrists by two-bone inverse kinematics, the trunk turning into the
punch, the knees dipping into an uppercut), and projected through a randomized webcam (azimuth,
height, field of view, framing, roll). On top, what RTMPose does: jitter, a slow wander, scores
that drop when the hand moves fast, points outside the picture clamped to its edge with a low score,
and 11 to 30 frames a second.

The motions follow the recordings of the kids in test_data/: a child mostly stands with the arms
hanging, and a punch is a fast raise of one arm (a jab ends up and towards the camera, a hook
sideways or across, an uppercut overhead), dropped right back; an older child sometimes holds a
guard. Between the punches, "none": standing, swaying, fidgeting, waving, wiping the face,
scratching the head, pointing, hands on the hips, stretching, stepping and looking around.

Each session is written as a session of the game of the signs (sign_game.py): rounds of one kind of
punch, the hands at random, each sign a step "cue #n" with its call (a "mark") 0.7 to 1.3 s before
the punch peaks, the pauses "rest #n" and the rest "break #n", all "none"; so the labeller of
ml/moves_ml.py labels it as it labels the real ones. Each is zipped: <name>.zip with <name>.jsonl and
<name>.poses.jsonl.
"""

import argparse
import json
import math
import pathlib
import zipfile

import numpy as np

WIDTH, HEIGHT = 640, 480

# The knobs of the generator, tuned against a discriminator of real vs synthetic (synth_tune.py): scales
# of the defaults (1 keeps them), but for the probabilities and the shift of the scores.
KNOBS = {
    "jitter": 1.0,  # the jitter of the key points
    "wander": 1.0,  # their slow wander
    "blur": 1.0,  # the extra noise of a fast hand
    "score": 0.0,  # added to the scores
    "speed": 1.0,  # of the punches
    "sway": 1.0,  # of the body, while standing
    "fidget": 1.0,  # of the arms, while standing
    "busy": 0.5,  # how often a pause has an action rather than standing
    "hard": 0.3,  # how often an action is one that looks like a punch
    "bounce": 0.4,  # how often a session bounces on the feet
    "framing": 1.0,  # of the size of the body in the picture
    "guard": 0.9,  # how often a kid waits in the guard
    "wild": 0.6,  # how often a kid throws a punch wild
}
KINDS = ["hook", "uppercut", "straight"]


# ---------------------------------------------------------------- keyframes


def minjerk(s):
    return s * s * s * (10 - 15 * s + 6 * s * s)


class Track:
    """A vector over time: keyframes, eased between them (minimum jerk), held outside."""

    def __init__(self, value):
        self.keys = [(-1e9, np.asarray(value, float))]

    def last(self):
        return self.keys[-1][1]

    def add(self, t, value):
        value = np.asarray(value, float)
        # NOTE: Keys come in order of time; a key before the last one replaces the tail.
        while self.keys and self.keys[-1][0] >= t:
            self.keys.pop()
        self.keys.append((t, value))

    def hold(self, t):
        """A key at t with the value the track has there, so that a move starts from where it is."""
        self.add(t, self.at(t))

    def at(self, t):
        times = [k[0] for k in self.keys]
        i = np.searchsorted(times, t, side="right")
        if i >= len(self.keys):
            return self.keys[-1][1].copy()
        if i == 0:
            return self.keys[0][1].copy()
        (t0, a), (t1, b) = self.keys[i - 1], self.keys[i]
        return a + (b - a) * minjerk((t - t0) / (t1 - t0))


class Wobble:
    """Smooth random motion: a few sines of random frequencies and phases."""

    def __init__(self, rng, dims, amp, fmin=0.08, fmax=0.7, n=3):
        self.f = rng.uniform(fmin, fmax, size=(n, dims))
        self.p = rng.uniform(0, 2 * np.pi, size=(n, dims))
        self.a = np.asarray(amp, float) * rng.uniform(0.5, 1.0, size=(n, dims)) / n * 1.6

    def at(self, t):
        return (self.a * np.sin(2 * np.pi * self.f * t + self.p)).sum(axis=0)


# ---------------------------------------------------------------- the body


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def two_bone(root, target, l1, l2, pole):
    """The middle joint and the end of a limb of segments l1, l2 from root towards target, bent
    towards pole."""
    v = target - root
    d = float(np.linalg.norm(v))
    n = v / max(d, 1e-9)
    d = min(max(d, abs(l1 - l2) + 1e-3), (l1 + l2) * 0.995)
    a = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
    h = math.sqrt(max(l1 * l1 - a * a, 0.0))
    q = pole - np.dot(pole, n) * n
    if np.linalg.norm(q) < 1e-6:
        q = np.cross(n, [1.0, 0, 0])
    q /= np.linalg.norm(q)
    return root + a * n + h * q, root + d * n


class Kid:
    """Proportions in units of the torso (the middle of the shoulders to the middle of the hips),
    as RTMPose places the key points: the real kids measured 0.62-0.69 shoulders, 0.41-0.43 hips,
    0.55-0.59 upper arms, 0.87-0.94 thighs, the nose 0.42 above the shoulders, the eyes 0.15-0.18
    and the ears 0.36-0.41 apart."""

    def __init__(self, rng, name, stature, guard, speed, adult=False):
        self.name = name
        self.adult = adult
        self.T = 0.28 * stature  # metres
        self.guard = guard  # how often a round is boxed in a guard rather than with the arms hanging
        self.speed = speed * KNOBS["speed"]
        self.sloppy = rng.uniform(0.6, 1.4) if not adult else rng.uniform(0.4, 1.0)
        self.wild = float(np.clip(KNOBS["wild"] + rng.uniform(-0.2, 0.2), 0, 1)) if not adult else rng.uniform(0.05, 0.25)
        if adult:
            # the adults of test_data/: shoulders 0.58-0.68, hips 0.36-0.55, upper arms 0.53-0.62, forearms
            # 0.46-0.50, the nose 0.36-0.42 above the shoulders, the eyes 0.12 and the ears 0.29 apart
            self.shoulders = rng.uniform(0.56, 0.68)
            self.hips = rng.uniform(0.38, 0.52)
            self.upper = rng.uniform(0.53, 0.62)
            self.fore = rng.uniform(0.44, 0.52)
            self.thigh = rng.uniform(0.92, 1.05)
            self.shank = rng.uniform(0.88, 1.0)
            self.nose = rng.uniform(0.35, 0.42)
            self.eyes = rng.uniform(0.055, 0.068)
            self.ears = rng.uniform(0.135, 0.155)
            self.stance = rng.uniform(0.4, 0.8)
            return
        self.shoulders = rng.uniform(0.62, 0.70)
        self.hips = rng.uniform(0.40, 0.46)
        self.upper = rng.uniform(0.53, 0.60)
        self.fore = rng.uniform(0.40, 0.48)
        self.thigh = rng.uniform(0.85, 0.95)
        self.shank = rng.uniform(0.80, 0.90)
        self.nose = rng.uniform(0.38, 0.44)
        self.eyes = rng.uniform(0.075, 0.09)
        self.ears = rng.uniform(0.18, 0.205)
        self.stance = rng.uniform(0.6, 0.95)  # feet apart, in torsos (the real kids: knees 0.69 apart)

    @property
    def arm(self):
        return self.upper + self.fore


# Arm targets in the frame of the trunk, relative to the shoulder, in arm lengths: (out, up,
# forward), "out" away from the body (mirrored per side); and the pole (where the elbow points).
HANG = ((0.10, -0.96, 0.10), (0.1, -0.2, -1.0))
# NOTE: The real kids' guard: the wrist 0.33 torsos from its shoulder in the picture, the elbow folded (cosine 0.99),
# the forearm pointing up; seen from the front, the forearm lies over the upper arm.
GUARD = ((-0.08, -0.22, 0.30), (0.25, -1.0, -0.2))


class Pose:
    """The state of a skeleton over time: per arm a track of target and pole (6 numbers), and the
    tracks of the body."""

    def __init__(self, kid, rng):
        self.kid = kid
        self.arms = {s: Track(np.r_[HANG[0], HANG[1]]) for s in (1, -1)}  # 1: left, -1: right
        # trunk yaw, lean forward, roll, hip drop (torsos), root x, root z (torsos), pelvis yaw, head yaw, head pitch
        self.body = Track(np.zeros(9))
        self.arm_add = []  # (t0, t1, side, f(t) -> 6), e.g., the waving
        self.body_add = []
        self.wob_body = Wobble(rng, 9, KNOBS["sway"] * np.array([0.06, 0.03, 0.03, 0.01, 0.08, 0.05, 0.08, 0.25, 0.08]))
        self.wob_arm = {s: Wobble(rng, 6, KNOBS["fidget"] * np.array([0.04, 0.04, 0.04, 0.2, 0.2, 0.2]), 0.1, 0.9) for s in (1, -1)}
        self.bounce = rng.uniform(0, 0.03) if rng.random() < KNOBS["bounce"] else 0.0
        self.bounce_f = rng.uniform(1.4, 2.4)

    def joints(self, t):
        """The 17 COCO key points in 3D (metres), the player facing +z, its left on +x."""
        k = self.kid
        b = self.body.at(t) + self.wob_body.at(t)
        for t0, t1, f in self.body_add:
            if t0 <= t <= t1:
                b += f(t)
        yaw, lean, roll, drop, rx, rz, pyaw, hyaw, hpitch = b
        drop += self.bounce * (0.5 + 0.5 * math.sin(2 * math.pi * self.bounce_f * t))
        T = 1.0  # everything in torsos, scaled to metres at the end
        hip_h = k.thigh + k.shank + 0.07 - drop
        P = np.array([rx, hip_h, rz])
        Rp = rot_y(pyaw)
        Rt = rot_y(pyaw + yaw) @ rot_x(lean) @ rot_z(roll)
        hips = {s: P + Rp @ np.array([s * k.hips / 2, 0, 0]) for s in (1, -1)}
        smid = P + Rt @ np.array([0, T, 0])
        out = np.zeros((17, 3))
        arms = {}
        for s in (1, -1):
            v = self.arms[s].at(t) + self.wob_arm[s].at(t)
            for t0, t1, side, f in self.arm_add:
                if side == s and t0 <= t <= t1:
                    v = v + f(t)
            target, pole = v[:3], v[3:]
            up = max(target[1], 0.0)
            sh = smid + Rt @ np.array([s * k.shoulders / 2, 0.06 * up, 0])  # the shoulder rises with the arm
            w = sh + Rt @ (np.array([s * target[0], target[1], target[2]]) * k.arm)
            p = Rt @ np.array([s * pole[0], pole[1], pole[2]])
            e, w = two_bone(sh, w, k.upper, k.fore, p)
            arms[s] = (sh, e, w)
        # the feet stay planted (they follow the root slowly, see steps); the knees bend forward
        feet = {s: np.array([self.feet_x(t) + s * k.stance / 2, 0.07, self.feet_z(t)]) for s in (1, -1)}
        legs = {}
        for s in (1, -1):
            knee, ankle = two_bone(hips[s], feet[s], k.thigh, k.shank, Rp @ np.array([0.15 * s, 0, 1.0]))
            legs[s] = (knee, ankle)
        Rh = rot_y(pyaw + 0.5 * yaw + hyaw) @ rot_x(hpitch)
        nose = smid + Rh @ np.array([0, k.nose * 0.93, k.nose * 0.33])
        out[0] = nose
        for s, (i_eye, i_ear) in ((1, (1, 3)), (-1, (2, 4))):
            out[i_eye] = nose + Rh @ np.array([s * k.eyes, 0.06, -0.05])
            out[i_ear] = smid + Rh @ np.array([s * k.ears, k.nose * 0.85, -0.04])
        for s, (i_sh, i_el, i_wr) in ((1, (5, 7, 9)), (-1, (6, 8, 10))):
            out[i_sh], out[i_el], out[i_wr] = arms[s]
        for s, (i_hip, i_kn, i_an) in ((1, (11, 13, 15)), (-1, (12, 14, 16))):
            out[i_hip] = hips[s]
            out[i_kn], out[i_an] = legs[s]
        return out * k.T

    # the feet: where the root was, lagging (steps are short slides; good enough for a webcam's view of the knees)
    def feet_x(self, t):
        return self.body.at(t - 0.25)[4]

    def feet_z(self, t):
        return self.body.at(t - 0.25)[5]


# ---------------------------------------------------------------- the moves


def arm_key(pose, side, t, target, pole):
    pose.arms[side].add(t, np.r_[target, pole])


def rest_of(guard):
    return GUARD if guard else HANG


def punch(pose, rng, kind, side, t_peak, guard):
    """Keyframes for one punch peaking at t_peak; returns when it is over."""
    k = pose.kid
    ext = rng.uniform(0.13, 0.30) / k.speed
    hold = rng.uniform(0.0, 0.12)
    ret = rng.uniform(0.2, 0.45) / k.speed
    ts = t_peak - ext
    # NOTE: The style is drawn per punch: from the guard, a child throws it wild (the arm up and out) as often as tidy.
    guard = guard and rng.random() >= k.wild
    arm = pose.arms[side]
    arm.hold(ts)
    start = arm.at(ts)
    sl = k.sloppy
    yaw_amp = 0.0
    keys = []
    if kind == "straight":
        # NOTE: The kids of test_data/ throw the jab up, the arm ending at or above the head.
        e = math.radians(rng.uniform(-5, 20) if guard else rng.uniform(5, 60))
        az = math.radians(rng.uniform(0, 22))
        reach = rng.uniform(0.85, 0.98)
        peak = reach * np.array([-math.sin(az) * math.cos(e), math.sin(e), math.cos(az) * math.cos(e)])
        keys = [(t_peak, peak, (0.4, -1.0, -0.2))]
        yaw_amp = rng.uniform(0.12, 0.35)
    elif kind == "hook":
        up = rng.uniform(-0.05, 0.25) if guard else rng.uniform(0.0, 0.5)
        across = (rng.uniform(-0.55, -0.25), up + rng.normal(0, 0.05), rng.uniform(0.4, 0.6))
        if guard or rng.random() < 0.4:
            side_pt = (rng.uniform(0.3, 0.5), up, rng.uniform(0.25, 0.4))
            keys = [(ts + 0.45 * ext, side_pt, (1.0, 0.4, -0.3)), (t_peak, across, (1.0, 0.4, 0.0))]
        else:
            # the wide swing of a child: up and out sideways, then across
            wide = (rng.uniform(0.6, 0.85), up + rng.uniform(0.0, 0.25), rng.uniform(0.15, 0.4))
            keys = [(ts + 0.55 * ext, wide, (0.2, -0.4, -1.0)), (t_peak, across, (1.0, 0.3, 0.2))]
        yaw_amp = rng.uniform(0.25, 0.55)
    else:  # uppercut
        if guard or rng.random() < 0.4:
            dip = (rng.uniform(-0.2, 0.05), rng.uniform(-0.55, -0.3), rng.uniform(0.25, 0.4))
            peak = (rng.uniform(-0.25, -0.05), rng.uniform(0.2, 0.6), rng.uniform(0.25, 0.45))
            keys = [(ts + 0.35 * ext, dip, (0.2, -1.0, 0.0)), (t_peak, peak, (0.1, -1.0, 0.4))]
            # the knees dip into it and push up
            pose.body.hold(ts - 0.1)
            b = pose.body.at(ts)
            b2 = b.copy()
            b2[3] += rng.uniform(0.04, 0.12)
            pose.body.add(ts + 0.35 * ext, b2)
            b3 = b.copy()
            b3[3] -= rng.uniform(0.0, 0.05)
            b3[1] -= rng.uniform(0.0, 0.08)
            pose.body.add(t_peak, b3)
            pose.body.add(t_peak + ret, b)
        else:
            # the arm thrown up overhead
            peak = (rng.uniform(-0.25, 0.15), rng.uniform(0.6, 0.95), rng.uniform(0.05, 0.35))
            keys = [(t_peak, peak, (0.5, -0.4, 0.6))]
        yaw_amp = rng.uniform(0.08, 0.25)
    for t, target, pole in keys:
        target = np.asarray(target) + rng.normal(0, 0.05 * sl, 3)
        arm_key(pose, side, t, target, pole)
    arm.add(t_peak + hold, arm.at(t_peak))
    arm.add(t_peak + hold + ret, start)
    # the trunk turns into the punch: the shoulder of the punch comes forward
    if kind != "uppercut" or not guard:
        pose.body.hold(ts - 0.05)
        b = pose.body.at(ts)
        b2 = b.copy()
        b2[0] -= side * yaw_amp
        b2[1] += rng.uniform(0.0, 0.12) if kind == "straight" else 0.0
        b2[2] += side * rng.uniform(-0.05, 0.12)  # leaning away from the arm
        pose.body.add(t_peak, b2)
        pose.body.add(t_peak + hold + ret, b)
    # the other arm: a child's often moves too
    other = pose.arms[-side]
    if rng.random() < 0.35:
        other.hold(ts)
        o = other.at(ts)
        o2 = o.copy()
        o2[:3] += rng.normal(0, 0.12, 3) + np.array([0, rng.uniform(0, 0.3), 0])
        other.add(t_peak, o2)
        other.add(t_peak + hold + ret + rng.uniform(0, 0.2), o)
    return t_peak + hold + ret


def none_action(pose, rng, t0, dur, guard):
    """Something without a punch, from t0 for about dur seconds; returns when it is over."""
    k = pose.kid
    rest = rest_of(guard)
    kinds = ["idle", "wipe", "wipe", "scratch", "hair", "wave", "point", "hips", "stretch", "stretch1", "stretch1", "reach", "step", "look", "swing", "clasp", "raise", "talk", "talk", "bounce"]
    # NOTE: The hard ones (a hand going up without a punch) are drawn more often: on the sessions without punches,
    # a model trained with a first version (slow two-armed stretches, slow wipes) took the stretches and wipes of an
    # adult for jabs, hooks and uppercuts.
    what = rng.choice(kinds) if rng.random() >= KNOBS["hard"] else rng.choice(["wipe", "stretch1", "raise", "hair", "reach"])
    side = rng.choice([1, -1])
    arm = pose.arms[side]
    t1 = t0 + dur
    if what == "idle":
        if rng.random() < 0.3:  # change between hanging and the guard, or shake the arms out
            for s in (1, -1):
                pose.arms[s].hold(t0)
                pose.arms[s].add(t0 + rng.uniform(0.4, 0.8), np.r_[rest_of(rng.random() < k.guard)[0], rest_of(False)[1]])
                pose.arms[s].add(t1, np.r_[rest[0], rest[1]])
        return t1
    if what in ("wipe", "scratch", "point", "raise", "hair", "stretch1"):
        target = {
            "hair": (rng.uniform(-0.3, 0.2), rng.uniform(0.6, 0.85), rng.uniform(-0.15, 0.1)),
            # one arm stretched up, or up and over to the side
            "stretch1": (rng.uniform(-0.35, 0.3), rng.uniform(0.85, 0.99), rng.uniform(-0.15, 0.25)),
            "wipe": (rng.uniform(-0.6, -0.35), rng.uniform(0.3, 0.5), rng.uniform(0.2, 0.35)),
            "scratch": (rng.uniform(-0.3, 0.1), rng.uniform(0.85, 1.0), rng.uniform(-0.1, 0.15)),
            "point": (rng.uniform(-0.3, 0.1), rng.uniform(-0.1, 0.4), rng.uniform(0.85, 0.97)),
            # a hand up, slowly, as to answer in class: the slow cousin of the uppercut
            "raise": (rng.uniform(-0.1, 0.25), rng.uniform(0.75, 0.98), rng.uniform(0.0, 0.3)),
        }[what]
        pole = (1.0, -0.6, 0.0) if what != "point" else (0.4, -1.0, 0.0)
        # as fast as a lazy punch, at times: what tells it from a punch is the path and the stay up there
        up = rng.uniform(0.25, 1.0) if what in ("wipe", "raise", "hair", "stretch1") else rng.uniform(0.5, 1.0)
        hold = max(dur - 2 * up, 0.3)
        arm.hold(t0)
        start = arm.at(t0)
        arm_key(pose, side, t0 + up, target, pole)
        if what in ("wipe", "scratch"):
            pose.arm_add.append((t0 + up, t0 + up + hold, side, lambda t, f=rng.uniform(2, 4): np.r_[0.04 * math.sin(2 * math.pi * f * t), 0.04 * math.sin(4 * math.pi * f * t), 0, 0, 0, 0]))
        arm_key(pose, side, t0 + up + hold, target, pole)
        arm.add(t0 + 2 * up + hold, start)
        return t0 + 2 * up + hold
    if what == "talk":
        # talking with the hands: both in front of the chest, moving about
        for s in (1, -1):
            pose.arms[s].hold(t0)
            st = pose.arms[s].at(t0)
            for j, tk in enumerate(np.arange(t0 + 0.4, t1 - 0.4, rng.uniform(0.25, 0.6))):
                target = (rng.uniform(-0.3, 0.3), rng.uniform(-0.45, 0.15), rng.uniform(0.3, 0.7))
                pose.arms[s].add(tk + s * 0.07, np.r_[target, (1.0, -1.0, 0.0)])
            pose.arms[s].add(t1, st)
        return t1
    if what == "bounce":
        # bouncing in the guard, the hands a little restless, the feet shifting
        f = rng.uniform(1.5, 2.6)
        a = rng.uniform(0.02, 0.06)
        for s in (1, -1):
            pose.arms[s].hold(t0)
            st = pose.arms[s].at(t0)
            pose.arms[s].add(t0 + 0.5, np.r_[GUARD[0], GUARD[1]])
            pose.arms[s].add(t1 - 0.5, np.r_[GUARD[0], GUARD[1]])
            pose.arms[s].add(t1, st)
            pose.arm_add.append((t0, t1, s, lambda t, s=s: np.r_[0.05 * math.sin(2 * math.pi * f * t + s), 0.05 * math.sin(2 * math.pi * f * t), 0, 0, 0, 0]))
        pose.body_add.append((t0, t1, lambda t: np.r_[0, 0, 0, a * (0.5 + 0.5 * math.sin(2 * math.pi * f * t)), 0.04 * math.sin(math.pi * f * t / 2), 0, 0, 0, 0]))
        return t1
    if what == "reach":
        # both arms stretched forwards (or one after the other), held, and down
        up = rng.uniform(0.4, 1.0)
        lag = rng.uniform(0.0, 0.5)
        hold = rng.uniform(0.5, 1.5)
        e = rng.uniform(-0.2, 0.6)
        for i, s in enumerate((side, -side)):
            pose.arms[s].hold(t0 + i * lag)
            st = pose.arms[s].at(t0 + i * lag)
            target = (rng.uniform(-0.2, 0.05), e + rng.normal(0, 0.05), rng.uniform(0.85, 0.97))
            pose.arms[s].add(t0 + i * lag + up, np.r_[target, (0.4, -1.0, 0.0)])
            pose.arms[s].add(t0 + i * lag + up + hold, np.r_[target, (0.4, -1.0, 0.0)])
            pose.arms[s].add(t0 + i * lag + 2 * up + hold, st)
        return t0 + lag + 2 * up + hold
    if what == "wave":
        up = rng.uniform(0.4, 0.8)
        target = (rng.uniform(0.15, 0.45), rng.uniform(0.55, 0.85), rng.uniform(0.1, 0.3))
        arm.hold(t0)
        start = arm.at(t0)
        arm_key(pose, side, t0 + up, target, (1.0, -0.5, -0.2))
        arm_key(pose, side, t1 - up, target, (1.0, -0.5, -0.2))
        f = rng.uniform(1.5, 3.0)
        pose.arm_add.append((t0 + up, t1 - up, side, lambda t: np.r_[0.15 * math.sin(2 * math.pi * f * t), 0, 0, 0, 0, 0]))
        arm.add(t1, start)
        return t1
    if what == "hips":
        for s in (1, -1):
            pose.arms[s].hold(t0)
            st = pose.arms[s].at(t0)
            pose.arms[s].add(t0 + 0.6, np.r_[(0.25, -0.55, -0.05), (1.0, 0.0, -0.4)])
            pose.arms[s].add(t1 - 0.6, np.r_[(0.25, -0.55, -0.05), (1.0, 0.0, -0.4)])
            pose.arms[s].add(t1, st)
        return t1
    if what == "stretch":
        up = rng.uniform(0.8, 1.4)
        for s in (1, -1):
            pose.arms[s].hold(t0)
            st = pose.arms[s].at(t0)
            target = (rng.uniform(0.0, 0.3), rng.uniform(0.85, 0.98), rng.uniform(-0.1, 0.15))
            pose.arms[s].add(t0 + up, np.r_[target, (1.0, 0.0, 0.0)])
            pose.arms[s].add(t0 + up + 0.6, np.r_[target, (1.0, 0.0, 0.0)])
            pose.arms[s].add(t0 + 2 * up + 0.6, st)
        return t0 + 2 * up + 0.6
    if what == "clasp":
        for s in (1, -1):
            pose.arms[s].hold(t0)
            st = pose.arms[s].at(t0)
            target = (-0.3, rng.uniform(-0.6, -0.2), rng.uniform(0.25, 0.4))
            pose.arms[s].add(t0 + 0.6, np.r_[target, (1.0, -1.0, 0.0)])
            pose.arms[s].add(t1 - 0.6, np.r_[target, (1.0, -1.0, 0.0)])
            pose.arms[s].add(t1, st)
        return t1
    if what == "swing":
        f = rng.uniform(0.7, 1.4)
        a = rng.uniform(0.15, 0.35)
        for s in (1, -1):
            pose.arm_add.append((t0, t1, s, lambda t, s=s: np.r_[0, 0.3 * a * (1 - math.cos(2 * math.pi * f * t)), s * a * math.sin(2 * math.pi * f * t), 0, 0, 0]))
        return t1
    if what == "step":
        pose.body.hold(t0)
        b = pose.body.at(t0)
        b2 = b.copy()
        b2[4] = np.clip(b2[4] + rng.uniform(-0.8, 0.8), -1.2, 1.2)
        b2[5] = np.clip(b2[5] + rng.uniform(-0.4, 0.4), -0.6, 0.6)
        pose.body.add(t0 + rng.uniform(0.5, 1.0), b2)
        return t0 + 1.2
    # look around: the head and the trunk turn
    pose.body.hold(t0)
    b = pose.body.at(t0)
    b2 = b.copy()
    b2[7] = rng.uniform(-0.9, 0.9)
    b2[6] = b2[7] * rng.uniform(0.0, 0.5)
    pose.body.add(t0 + 0.7, b2)
    pose.body.add(t1 - 0.6, b2)
    pose.body.add(t1, b)
    return t1


# ---------------------------------------------------------------- the camera and the pose network


class Camera:
    def __init__(self, rng, kid, pose):
        for _ in range(200):
            self.vfov = math.radians(rng.uniform(40, 55))
            self.f = (HEIGHT / 2) / math.tan(self.vfov / 2)
            # of the height of the picture, the torso: 0.27-0.30 in the kids' sessions, 0.35-0.40 in the adults'
            frac = KNOBS["framing"] * (rng.uniform(0.30, 0.45) if kid.adult else rng.uniform(0.22, 0.36))
            d = self.f * kid.T / (frac * HEIGHT)
            az = math.radians(rng.normal(0, 12))
            h = rng.uniform(0.35, 1.3)
            self.C = np.array([d * math.sin(az), h, d * math.cos(az)])
            # NOTE: The adults' sessions mostly cut the picture at the hips (and RTMPose then puts the knees near its bottom edge).
            look_y = (kid.thigh + kid.shank) * kid.T + (rng.uniform(0.5, 1.2) if kid.adult else rng.uniform(0.2, 0.9)) * kid.T
            L = np.array([rng.uniform(-0.25, 0.25), look_y, 0.0])
            fwd = L - self.C
            fwd /= np.linalg.norm(fwd)
            right = np.cross(fwd, [0, 1.0, 0])
            right /= np.linalg.norm(right)
            up = np.cross(right, fwd)
            roll = math.radians(rng.normal(0, 2))
            self.right = math.cos(roll) * right + math.sin(roll) * up
            self.up = -math.sin(roll) * right + math.cos(roll) * up
            self.fwd = fwd
            p = self.project(pose.joints(0.0))
            sh_y = (p[5, 1] + p[6, 1]) / 2
            # framed as the kids were: the head in the picture, the shoulders in its upper part
            if p[0, 1] > 25 and 120 < sh_y < 250 and 150 < p[0, 0] < 490 and (p[11, 1] + p[12, 1]) / 2 < HEIGHT + (40 if kid.adult else -40):
                return
        raise RuntimeError("no camera frames the kid")

    def project(self, X):
        v = X - self.C
        z = v @ self.fwd
        x = WIDTH / 2 + self.f * (v @ self.right) / z
        y = HEIGHT / 2 - self.f * (v @ self.up) / z
        return np.stack([x, y], axis=1)


# Typical scores of RTMPose on the kids, relative to a session's level (see the module doc).
SCORE_OFFSET = np.array([0.18, 0.12, 0.12, 0.0, 0.0, 0.0, 0.0, -0.05, -0.05, 0.0, 0.0, -0.08, -0.08, -0.12, -0.12, -0.35, -0.35])
JITTER = np.array([0.005, 0.005, 0.005, 0.006, 0.006, 0.006, 0.006, 0.008, 0.008, 0.009, 0.009, 0.010, 0.010, 0.013, 0.013, 0.016, 0.016])


def observe(rng, times, X, cam, kid):
    """2D key points and scores of the 3D joints X [N, 17, 3] at times, as the pose network gives them."""
    n = len(times)
    P = np.stack([cam.project(x) for x in X])  # [N, 17, 2]
    _, T = torso2d(P)
    T = np.median(T)
    level = rng.uniform(0.65, 0.9) + KNOBS["score"]
    jitter = rng.uniform(0.7, 1.4) * KNOBS["jitter"] * JITTER * T
    # a slow wander of each point (where the network puts a joint under the clothes), and the jitter
    wander = np.zeros((n, 17, 2))
    e = np.zeros((17, 2))
    for i in range(n):
        e = 0.85 * e + rng.normal(0, 1, (17, 2)) * 0.012 * KNOBS["wander"] * T * math.sqrt(1 - 0.85 ** 2)
        wander[i] = e
    # the faster a hand, the blurrier: noisier and less sure (T per second)
    speed = np.zeros((n, 17))
    if n > 1:
        dt = np.maximum(np.diff(times), 1e-3)
        speed[1:] = np.linalg.norm(np.diff(P, axis=0), axis=2) / dt[:, None] / T
        speed[0] = speed[1]
    noise = rng.normal(0, 1, (n, 17, 2)) * (jitter[None, :, None] + 0.004 * KNOBS["blur"] * T * speed[..., None])
    out = P + wander + noise
    score = level + SCORE_OFFSET[None, :] - 0.035 * np.clip(speed, 0, 12) + rng.normal(0, 0.04, (n, 17))
    # a wrist in front of the body, along the line of sight (the jab at the camera), is less sure
    for w, el in ((9, 7), (10, 8)):
        fore = np.linalg.norm(P[:, w] - P[:, el], axis=1) / T
        score[:, w] -= np.clip(0.3 - fore, 0, 0.3)
    inside = (out[..., 0] >= 0) & (out[..., 0] < WIDTH) & (out[..., 1] >= 0) & (out[..., 1] < HEIGHT)
    # NOTE: RTMPose puts a point below the picture near its bottom edge (the adults' knees: 440 to 495 px of 480).
    below = out[..., 1] >= HEIGHT
    out[..., 0] = np.clip(out[..., 0], 0, WIDTH - 6)
    out[..., 1] = np.where(below, HEIGHT + rng.uniform(-40, 15, below.shape), np.clip(out[..., 1], 0, HEIGHT - 6))
    score = np.where(inside, score, rng.uniform(0.01, 0.15, score.shape))
    score = np.clip(score, 0.01, 1.1)
    return np.concatenate([out, score[..., None]], axis=2)


def torso2d(P):
    sh = (P[..., 5, :2] + P[..., 6, :2]) / 2
    hip = (P[..., 11, :2] + P[..., 12, :2]) / 2
    return sh, np.linalg.norm(sh - hip, axis=-1)


# ---------------------------------------------------------------- a session


def nopunch_session(rng, kid, minutes):
    """No punch at all, as plans/nopunch.csv: the actions of none_action one after the other, as breaks."""
    pose = Pose(kid, rng)
    steps, t, n = [], 0.0, 0
    guard = False
    while t < minutes * 60:
        n += 1
        a = t
        if rng.random() < 0.3:
            guard = rng.random() < kid.guard
            for s in (1, -1):
                pose.arms[s].hold(t)
                pose.arms[s].add(t + 0.6, np.r_[rest_of(guard)[0], rest_of(guard)[1]])
        for _ in range(rng.integers(2, 6)):
            t = none_action(pose, rng, t, rng.uniform(1.5, 5.0), guard) + rng.uniform(0.0, 1.0)
        steps.append((f"break #{n}", a, t))
    return pose, steps, [], t


def session(rng, kid, minutes):
    pose = Pose(kid, rng)
    steps = []  # (label, start, end)
    marks = []  # (t, punch, label)
    t = 0.0
    n_cue = n_rest = n_break = 0

    def brk(t, length):
        nonlocal n_break
        n_break += 1
        a = t
        while t < a + length:
            t = none_action(pose, rng, t, rng.uniform(1.5, 4.0), guard) + rng.uniform(0.0, 0.8)
        steps.append((f"break #{n_break}", a, t))
        return t

    guard = False
    t = brk(t, rng.uniform(4, 8))
    order = list(rng.permutation(KINDS))
    r = 0
    while t < minutes * 60:
        kind = order[r % 3]
        r += 1
        new_guard = rng.random() < kid.guard
        if new_guard != guard:
            for s in (1, -1):
                pose.arms[s].hold(t)
                pose.arms[s].add(t + 0.6, np.r_[rest_of(new_guard)[0], rest_of(new_guard)[1]])
            guard = new_guard
        last, run = 0, 0
        for _ in range(rng.integers(6, 11)):
            # the pause before a sign: still, or fidgeting
            n_rest += 1
            a = t
            gap = rng.uniform(1.2, 3.5)
            if rng.random() < KNOBS["busy"]:
                t = none_action(pose, rng, t, gap, guard)
            else:
                t += gap
            steps.append((f"rest #{n_rest}", a, t))
            side = int(rng.choice([1, -1]))
            if side == last and run >= 3:
                side = -side
            run = run + 1 if side == last else 1
            last = side
            n_cue += 1
            label = f"cue #{n_cue}"
            t_call = t + rng.uniform(0.0, 0.4)
            t_peak = t_call + rng.uniform(0.7, 1.3)
            name = f"{kind}_{'left' if side == 1 else 'right'}"
            end = punch(pose, rng, kind, side, t_peak, guard)
            marks.append((t_call, name, label))
            t = end + rng.uniform(0.2, 0.6)
            steps.append((label, t_call - 0.3, t))
        t = brk(t, rng.uniform(5, 12))
    return pose, steps, marks, t


def write(out_dir, name, rng, kid, minutes, nopunch=False):
    pose, steps, marks, length = (nopunch_session if nopunch else session)(rng, kid, minutes)
    fps = float(rng.choice([12, 15, 20, 25, 30]))
    times = []
    t = 0.3
    while t < length:
        times.append(t)
        t += (1.0 / fps) * rng.uniform(0.85, 1.15)
    times = np.array(times)
    cam = Camera(rng, kid, pose)
    X = np.stack([pose.joints(t) for t in times])
    K = observe(rng, times, X, cam, kid)

    def label_at(t):
        for lab, a, b in steps:
            if a <= t <= b:
                return lab
        return ""

    rows = [{"kind": "info", "t": 0.0, "plan": "synth-kids", "width": WIDTH, "height": HEIGHT, "quick": False,
             "kid": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in vars(kid).items()}, "fps": fps}]
    events = [(t, 0, i) for i, t in enumerate(times)] + [(m[0], 1, i) for i, m in enumerate(marks)]
    for t, kind, i in sorted(events):
        if kind == 0:
            rows.append({"kind": "frame", "t": float(t), "index": i + 1, "label": label_at(t), "action": ""})
        else:
            tc, punch_name, lab = marks[i]
            rows.append({"kind": "mark", "t": float(tc), "name": f"mark:{punch_name}", "label": lab})
    poses = [{"t": float(t), "index": i + 1, "pose": [round(float(v), 3) for v in K[i].ravel()]} for i, t in enumerate(times)]
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_dir / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{name}.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
        z.writestr(f"{name}.poses.jsonl", "".join(json.dumps(p) + "\n" for p in poses))
    return len(times), len(marks), fps


def job(args):
    out, name, seed, person, minutes, nopunch, knobs = args
    KNOBS.update(knobs)
    rng = np.random.default_rng(seed)
    frames, calls, fps = write(out, name, rng, person, minutes, nopunch)
    return f"{name}: {frames} frames at {fps:.0f} a second, {calls} punches"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--kids", type=int, default=3)
    parser.add_argument("--adults", type=int, default=0)
    parser.add_argument("--sessions", type=int, default=2, help="of the game of the signs per person, each with another camera and frame rate")
    parser.add_argument("--nopunch", type=int, default=0, help="sessions without punches per person")
    parser.add_argument("--minutes", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--knobs", type=pathlib.Path, help="a JSON file of knobs (see KNOBS), e.g., as tuned by synth_tune.py")
    args = parser.parse_args()
    if args.knobs:
        KNOBS.update(json.loads(args.knobs.read_text()))
    rng = np.random.default_rng(args.seed)
    people = []
    # from about 6 to about 11 years: smaller, slower and wilder, to bigger and faster. As in the sessions of
    # test_data/, they wait in the guard (the arms folded, the fists at the shoulders: in the picture, the forearm
    # over the upper arm), and only now and then with the arms hanging.
    for i, h in enumerate(np.linspace(1.12, 1.48, args.kids) if args.kids > 1 else [1.27] * args.kids):
        a = i / max(args.kids - 1, 1)
        people.append(Kid(rng, f"kid{i + 1}", float(h), guard=float(np.clip(KNOBS["guard"] + rng.uniform(-0.1, 0.1), 0, 1)), speed=rng.uniform(0.8, 1.0) + 0.3 * a))
    # the adults mostly box in a guard, and faster
    for i in range(args.adults):
        people.append(Kid(rng, f"adult{i + 1}", float(rng.uniform(1.58, 1.92)), guard=rng.uniform(0.6, 0.95), speed=rng.uniform(1.1, 1.5), adult=True))
    jobs = []
    for p in people:
        for s in range(args.sessions):
            jobs.append((args.out, f"synth-s{args.seed}-{p.name}-{s + 1}", int(rng.integers(1 << 31)), p, args.minutes, False, dict(KNOBS)))
        for s in range(args.nopunch):
            jobs.append((args.out, f"synth-s{args.seed}-{p.name}-nopunch{s + 1}", int(rng.integers(1 << 31)), p, args.minutes, True, dict(KNOBS)))
    import multiprocessing

    with multiprocessing.Pool(args.jobs) as pool:
        for line in pool.imap_unordered(job, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
