"""Measure the footwork of boxers in motion capture, to tune the stepping of the game (src/game/boxer.ts).

    venv-ml/bin/python dev/footwork/measure.py 13_17.bvh 13_18.bvh 14_01.bvh 14_02.bvh 14_03.bvh 15_13.bvh

The takes are the boxing of the CMU motion capture database (mocap.cs.cmu.edu, free for any use), in the BVH
conversion by Bruce Hahne, e.g. https://github.com/una-dinosauria/cmu-mocap (data/013/13_17.bvh, ...).
For each take it prints the stance, the bob of the hips, the steps (how many, how long, how far, how high),
the pairs of steps (which foot first, how soon the other follows) and how the hips move.
"""

import re
import sys

import numpy as np
from scipy.spatial.transform import Rotation

UNIT = (1 / 0.45) * 0.0254  # CMU: one BVH unit in metres


def parse(path):
    text = open(path).read()
    head, motion = text.split("MOTION")
    joints, stack, order = [], [], []
    tokens = head.split()
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("ROOT", "JOINT"):
            joints.append({"name": tokens[i + 1], "parent": stack[-1] if stack else -1, "channels": []})
            i += 2
        elif tok == "End":
            joints.append({"name": joints[stack[-1]]["name"] + "_end", "parent": stack[-1], "channels": []})
            i += 2
        elif tok == "{":
            stack.append(len(joints) - 1)
            i += 1
        elif tok == "}":
            stack.pop()
            i += 1
        elif tok == "OFFSET":
            joints[stack[-1]]["offset"] = np.array([float(x) for x in tokens[i + 1 : i + 4]])
            i += 4
        elif tok == "CHANNELS":
            n = int(tokens[i + 1])
            joints[stack[-1]]["channels"] = tokens[i + 2 : i + 2 + n]
            i += 2 + n
        else:
            i += 1
    lines = motion.strip().splitlines()
    frame_time = float(lines[1].split(":")[1])
    data = np.array([[float(x) for x in l.split()] for l in lines[2:] if l.strip()])
    return joints, data, frame_time


def forward(joints, data):
    n = len(data)
    pos = np.zeros((len(joints), n, 3))
    rot = [None] * len(joints)
    col = 0
    for j, joint in enumerate(joints):
        chans = joint["channels"]
        values = data[:, col : col + len(chans)]
        col += len(chans)
        local = joint["offset"][None, :].repeat(n, 0)
        rots = [c for c in chans if c.endswith("rotation")]
        r = Rotation.identity(n)
        if rots:
            idx = [chans.index(c) for c in rots]
            r = Rotation.from_euler("".join(c[0] for c in rots), values[:, idx], degrees=True)
        if "Xposition" in chans:
            local = values[:, [chans.index("Xposition"), chans.index("Yposition"), chans.index("Zposition")]]
        p = joint["parent"]
        if p < 0:
            pos[j], rot[j] = local, r
        else:
            pos[j] = pos[p] + rot[p].apply(local)
            rot[j] = rot[p] * r
    return {joint["name"]: pos[j] * UNIT for j, joint in enumerate(joints)}, {joint["name"]: rot[j] for j, joint in enumerate(joints)}


def smooth(x, k):
    w = np.ones(k) / k
    return np.apply_along_axis(lambda c: np.convolve(c, w, "same"), 0, x)


def analyze(path):
    joints, data, dt = parse(path)
    P, R = forward(joints, data)
    fps = 1 / dt
    hips = P["Hips"]
    feet = {"L": P["LeftFoot"], "R": P["RightFoot"]}
    toes = {"L": P["LeftToeBase"], "R": P["RightToeBase"]}
    ground = min(np.percentile(feet[s][:, 1], 5) for s in "LR")
    # The body's frame: forward = the horizontal direction the hips face (BVH: z forward at rest), smoothed.
    fwd = R["Hips"].apply([0, 0, 1])
    fwd[:, 1] = 0
    fwd = smooth(fwd, int(fps * 0.5))
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    # NOTE: Boxers stand bladed, the hips turned away from the target: the facing is the direction of the punches,
    # a constant turn from the hips' forward, found from the frames where a hand is fully out.
    angles = []
    for s in ("Left", "Right"):
        reach = P[f"{s}Hand"] - P[f"{s}Arm"]
        length = np.linalg.norm(reach, axis=1)
        out = length > np.percentile(length, 97)
        h = reach[out][:, [0, 2]]
        f = fwd[out][:, [0, 2]]
        angles += list(np.arctan2(h[:, 0] * f[:, 1] - h[:, 1] * f[:, 0], np.sum(h * f, 1)))
    turn = float(np.median(angles))
    print(f"  punches go {np.degrees(turn):+.0f} deg from the hips' forward")
    c, sn = np.cos(turn), np.sin(turn)
    fwd = np.stack([fwd[:, 0] * c + fwd[:, 2] * sn, np.zeros(len(fwd)), -fwd[:, 0] * sn + fwd[:, 2] * c], 1)
    left = np.cross([0, 1, 0], fwd)  # y up: up x forward = the body's left
    rel = lambda v: np.stack([np.sum(v * left, 1), v[:, 1], np.sum(v * fwd, 1)], 1)
    relAt = lambda v, i: np.array([np.dot(v, left[i]), v[1], np.dot(v, fwd[i])])
    sep = rel(feet["L"] - feet["R"])
    print(f"\n== {path.split('/')[-1]}: {len(data) / fps:.1f} s at {fps:.0f} fps")
    print(f"  stance L-R: lateral {np.median(sep[:, 0]):+.2f} m, forward {np.median(sep[:, 2]):+.2f} m (median); width spread {np.percentile(np.hypot(sep[:, 0], sep[:, 2]), [10, 50, 90]).round(2)}")
    # The lead foot: the one forward.
    lead = "L" if np.median(sep[:, 2]) > 0 else "R"
    print(f"  lead foot: {lead}")
    hip_h = hips[:, 1] - ground
    hs = smooth(hip_h[:, None], int(fps * 0.05))[:, 0]
    band = hs - smooth(hs[:, None], int(fps * 1.0))[:, 0]
    spec = np.abs(np.fft.rfft(band - band.mean()))
    fr = np.fft.rfftfreq(len(band), dt)
    m = (fr > 0.8) & (fr < 6)
    print(f"  hips: height {np.median(hip_h):.2f} m, bounce (p90-p10 of the 1-s detrended) {np.percentile(band, 90) - np.percentile(band, 10):.3f} m at {fr[m][np.argmax(spec[m])]:.2f} Hz")
    # Steps: a foot moving horizontally faster than a threshold.
    steps = []
    for s in "LR":
        # NOTE: The middle of the heel and the ball: a pivot on the ball moves it little, a step moves it all.
        f = smooth((feet[s] + toes[s]) / 2, int(fps * 0.06))
        v = np.linalg.norm(np.diff(f[:, [0, 2]], axis=0), axis=1) * fps
        moving = v > 0.7
        edges = np.flatnonzero(np.diff(np.r_[0, moving.astype(int), 0]))
        spans = []
        for a, b in zip(edges[::2], edges[1::2]):
            if spans and (a - spans[-1][1]) / fps < 0.05:
                spans[-1][1] = b
            else:
                spans.append([a, b])
        for a, b in spans:
            # Widen to where the speed falls under a third of the threshold, for the whole step.
            while a > 0 and v[a - 1] > 0.25:
                a -= 1
            while b < len(v) - 1 and v[b] > 0.25:
                b += 1
            d = f[b] - f[a]
            d_rel = relAt(d, a)
            if np.hypot(d_rel[0], d_rel[2]) < 0.05:
                continue
            lift = (toes[s][a:b, 1] - ground).max() - min(toes[s][a, 1], toes[s][b, 1]) + ground
            body = hips[min(b, len(hips) - 1)] - hips[a]
            steps.append(dict(foot=s, t=a / fps, dur=(b - a) / fps, len=np.hypot(d_rel[0], d_rel[2]), dx=d_rel[0], dz=d_rel[2], lift=lift, peak=v[a:b].max(), body=relAt(body, a)))
    steps.sort(key=lambda s: s["t"])
    real = steps
    total = len(data) / fps
    print(f"  steps (>4 cm): {len(real)} in {total:.0f} s = {len(real) / total:.2f}/s; L {sum(s['foot'] == 'L' for s in real)}, R {sum(s['foot'] == 'R' for s in real)}")
    if real:
        a = lambda k: np.percentile([s[k] for s in real], [10, 50, 90]).round(3)
        print(f"  step duration {a('dur')} s, length {a('len')} m, lift {a('lift')} m, peak speed {a('peak')} m/s")
    # Pairs: a step by one foot followed by the other within 0.4 s, in the same direction: the classic step-drag.
    pairs = []
    for i, s in enumerate(real):
        for t in real[i + 1 :]:
            if t["t"] - s["t"] > 0.45:
                break
            if t["foot"] != s["foot"] and np.dot([s["dx"], s["dz"]], [t["dx"], t["dz"]]) > 0:
                pairs.append((s, t))
                break
    dirs = {}
    for s, t in pairs:
        d = np.array([s["dx"] + t["dx"], s["dz"] + t["dz"]])
        name = ["forward", "left", "back", "right"][int(((np.degrees(np.arctan2(d[0], d[1])) + 45) % 360) // 90)]
        first = "lead" if s["foot"] == lead else "rear"
        dirs.setdefault(name, []).append((first, t["t"] - s["t"], s["len"], t["len"]))
    print(f"  step-follow pairs: {len(pairs)} of {len(real)} steps")
    for name, v in sorted(dirs.items()):
        firsts = [x[0] for x in v]
        print(f"    {name:7s} n={len(v):3d} first: lead {firsts.count('lead')}, rear {firsts.count('rear')}; follow delay med {np.median([x[1] for x in v]):.2f} s; first len {np.median([x[2] for x in v]):.2f}, second {np.median([x[3] for x in v]):.2f}")
    # Gaps between steps (rhythm).
    ts = np.array([s["t"] for s in real])
    if len(ts) > 2:
        g = np.diff(ts)
        print(f"  gaps between steps: p10/50/90 {np.percentile(g, [10, 50, 90]).round(2)} s")
    # How the hips move relative to the feet: does the body move while a foot is stepping or between?
    hv = np.linalg.norm(np.diff(smooth(hips, int(fps * 0.05))[:, [0, 2]], axis=0), axis=1) * fps
    anymove = np.zeros(len(hv), bool)
    for s in real:
        a = int(s["t"] * fps)
        anymove[a : a + int(s["dur"] * fps)] = True
    print(f"  hip speed: while a foot steps {np.median(hv[anymove]):.2f} m/s, else {np.median(hv[~anymove]):.2f} m/s; share of time stepping {anymove.mean():.2f}")
    return real


if __name__ == "__main__":
    for path in sys.argv[1:]:
        analyze(path)
