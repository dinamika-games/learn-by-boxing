"""Active learning: record a player in short actions, keep training the move classifier on what was
just recorded, and ask for more of what the model gets wrong.

    venv-ml/bin/python dev/moves/active.py [--player NAME] [--minutes 5] [--camera 0]
        [--base test_data/*.zip] [--session-weight 3] [--out DIR]

It starts from a model trained on the base recordings (by default all of test_data/), then asks
the player for one short action after the other:

* a punch: one call (a left uppercut, a right jab, ...), 2.2 s;
* an action without a punch, 4 s: arms up, wipe the face, point to the left, wave, bounce in the
  guard, step to the sides, ... (QUIET).

It draws the next action from what the model of now gets wrong: the punches it misses most and
the actions in which it sees punches that were not thrown. So if stretching the arms up looks to
it like an uppercut, it asks for that stretch again, and says why on the screen.

Every 10 s it takes what was recorded since the last time (up to 2 s ago, so that the labels are
final), measures on it the model of now and the model of the start (neither has seen it), then
trains a new model on the base and on all the session so far, and shows it live. The window shows
both curves: punches classified and false moves a minute, over the last minute. The training runs
in a process of its own, at a low priority, so that the camera keeps its frame rate.

It saves the session as record.py does (<name>.jsonl and <name>.poses.jsonl, the plan "active";
the frame rows also carry the "action"), so the tools of ml/ take it as any other recording, and
<name>.active.csv: the measures of every update. For test_data/, keep all the steps: excerpt.py
--steps all.
"""

import argparse
import collections
import concurrent.futures
import csv
import datetime
import glob
import json
import multiprocessing
import os
import pathlib
import sys
import textwrap
import time

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent / "ml"))

import moves_ml as M  # noqa: E402
import quick  # noqa: E402

WINDOW = "Active learning of the moves"
ROOT = pathlib.Path(__file__).resolve().parents[2]
PUNCHES = M.CLASSES[1:7]
UPDATE = 10.0  # seconds between the updates
SETTLE = 2.0  # the labels of the last seconds are not final yet (a punch peaks up to 1.5 s after its call)
WINDOW_TICKS = 6  # the curves show the last minute
CALL_SHOWN = 0.9
PUNCH_SECONDS, CALL_AT = 2.2, 0.4
QUIET_SECONDS = 4.0
DECAY = 0.85  # per update, of what the planner remembers: the model changes
GREY = (170, 170, 170)

# The actions without a punch: (the step, one of M.NONE_STEPS, so that the training labels it none; the action; what to do).
QUIET = [
    ("stretch", "Arms up", "Stretch both arms up over your head, slowly, and down again."),
    ("stretch", "Arms to the sides", "Stretch your arms out to the sides, and back."),
    ("stretch", "Bend to the sides", "Bend slowly to the left, then to the right."),
    ("wipe", "Wipe your face", "Wipe your face with a hand, as after a round."),
    ("wipe", "Fix your hair", "Fix your hair with both hands."),
    ("wipe", "Scratch your head", "Scratch your head, then your neck."),
    ("point", "Point to the left", "Point at a button on your left, and hold it there."),
    ("point", "Point to the right", "Point at a button on your right, and hold it there."),
    ("point", "Point up", "Point at a button up high, and hold it there."),
    ("talk", "Talk with your hands", "Talk to someone beside you, moving your hands as you talk."),
    ("talk", "Wave", "Wave at someone, with one hand, then the other."),
    ("rest", "Shake out your arms", "Drop your hands and shake out your arms."),
    ("rest", "Roll your shoulders", "Roll your shoulders back, then forward."),
    ("rest", "Hands down", "Hands down by your sides, breathe."),
    ("bounce", "Bounce in your guard", "Bounce lightly on your feet in your guard, move your hands a little."),
    ("move around", "Step forward and back", "In your guard, step forward and back again."),
    ("move around", "Step to the sides", "In your guard, step to the left and to the right."),
    ("look around", "Look around", "Turn your head left and right, nod, look down and up."),
]
ACTIONS = {name: (step, instruction) for step, name, instruction in QUIET}


class Stats:
    """The called punches and their hits, per class; per action without a punch, its minutes of
    none and the false moves in them (with the classes the model took them for)."""

    def __init__(self):
        self.calls = np.zeros(len(PUNCHES))
        self.hits = np.zeros(len(PUNCHES))
        self.quiet = {}  # action -> [minutes, false moves]
        self.mistaken = {}  # action -> Counter of the classes of the false moves

    def add(self, other, decay=1.0):
        self.calls = self.calls * decay + other.calls
        self.hits = self.hits * decay + other.hits
        for q in set(self.quiet) | set(other.quiet):
            a = self.quiet.setdefault(q, [0.0, 0.0])
            m, f = other.quiet.get(q, (0.0, 0.0))
            a[0], a[1] = a[0] * decay + m, a[1] * decay + f
            self.mistaken.setdefault(q, collections.Counter()).update(other.mistaken.get(q, {}))

    def classified(self):
        return self.hits.sum() / self.calls.sum() if self.calls.sum() else None

    def false_rate(self):
        minutes = sum(m for m, _ in self.quiet.values())
        return sum(f for _, f in self.quiet.values()) / minutes if minutes > 0.05 else None


def measure(probs, t, y, events, action_of, lo, hi):
    """The stats of the frames in (lo, hi], as quick.score: a punch is classified when its class
    has the most probability around its peak; a false move is a run of frames of none on which
    the model gives a punch."""
    s = Stats()
    for e in events:
        if not lo < e["t"] <= hi:
            continue
        c = M.CLASSES.index(e["class"])
        near = (t >= e["t"] - 0.2) & (t <= e["t"] + 0.3)
        mean = probs[near].mean(0)
        mean[0] = 0
        s.calls[c - 1] += 1
        s.hits[c - 1] += mean.argmax() == c
    none = (y == 0) & (t > lo) & (t <= hi)
    best = probs.argmax(1)
    flagged = (best != 0) & none
    onsets = np.flatnonzero(flagged[1:] & ~flagged[:-1]) + 1
    fps = len(t) / max(t[-1] - t[0], 1e-6)
    for q in set(action_of[none]):
        mine = none & (action_of == q)
        mine_onsets = onsets[mine[onsets]]
        s.quiet[q] = [mine.sum() / fps / 60.0, float(len(mine_onsets))]
        s.mistaken[q] = collections.Counter(M.CLASSES[c] for c in best[mine_onsets])
    return s


# ---------------------------------------------------------------- the trainer, in a process of its own

_worker = {}


def _fit(X, y, extra=0, weight=1.0):
    counts = np.bincount(y, minlength=len(M.CLASSES)).astype(float)
    w = 1.0 / np.maximum(counts, 1)
    w = np.minimum((w / w[y].mean())[y], 20.0)
    if extra:
        w[-extra:] *= weight
    # NOTE: One thread at a low priority: the pose of the camera needs the cores more.
    return M.classifier(**quick.PARAMS, n_jobs=1).fit(X, y, sample_weight=w)


def worker_start(base_files, weight):
    os.nice(15)
    base = [quick.Recording(r, p, "current") for r, p in M.sources(base_files)]
    X = np.concatenate([r.train_X for r in base])
    y = np.concatenate([r.train_y for r in base])
    start = _fit(X, y)
    _worker.update(X=X, y=y, weight=weight, start=start, now=start, cutoff=0.0)


def worker_ready():
    return bytes(_worker["start"].booster.save_raw("ubj"))


def worker_update(t, k, marks, steps, actions):
    """Measure the models on what was recorded since the last update, then train anew."""
    now = t[-1]
    cutoff = now - SETTLE
    # NOTE: A call is labelled once the 1.5 s in which its punch peaks are over, and only when the player was seen then.
    marks = [m for m in marks if m[0] <= now - 1.6 and np.any((t >= m[0] + 0.15) & (t <= m[0] + 1.5))]
    y, _, _, events = M.label_frames(t, k, marks, steps)
    X = quick.features(t, k, "current")
    lo = _worker["cutoff"]
    start_stats = measure(_worker["start"].predict_proba(X), t, y, events, actions, lo, cutoff)
    now_stats = measure(_worker["now"].predict_proba(X), t, y, events, actions, lo, cutoff)

    keep = (y >= 0) & (t <= cutoff)
    keep[1::2] = False
    mirrored = quick.features(t, M.mirror(k), "current")
    sx = np.concatenate([X[keep], mirrored[keep]])
    sy = np.concatenate([y[keep], quick.mirror_labels(y)[keep]])
    model = _fit(np.concatenate([_worker["X"], sx]), np.concatenate([_worker["y"], sy]), len(sy), _worker["weight"])
    _worker.update(now=model, cutoff=cutoff)
    return {"cutoff": cutoff, "start": start_stats, "now": now_stats, "model": bytes(model.booster.save_raw("ubj"))}


# ---------------------------------------------------------------- the planner


class Planner:
    """The next action: drawn from what the model gets wrong, so that it gets more of it."""

    def __init__(self, rng):
        self.rng = rng
        self.count = 0
        self.stats = Stats()  # of the model of now, the recent updates weigh more

    def learn(self, stats):
        self.stats.add(stats, decay=DECAY)

    def badness(self):
        """Per punch, the chance that the model misses it; per action without a punch, the false
        moves it makes in one of them (15 of them a minute); both with a prior of half a mistake."""
        s = self.stats
        punch = (s.calls - s.hits + 0.5) / (s.calls + 1)
        quiet = {}
        for _, name, _ in QUIET:
            m, f = s.quiet.get(name, (0.0, 0.0))
            quiet[name] = min((f + 0.5) / (m * 60 / QUIET_SECONDS + 1), 1.5)
        return punch, quiet

    def next(self):
        self.count += 1
        punch, quiet = self.badness()
        # NOTE: The square urges what is worst; the 0.05 still tries everything now and then.
        p_punch = float(np.clip(punch.mean() / (punch.mean() + np.mean(list(quiet.values()))), 0.35, 0.65))
        s = self.stats
        if self.rng.random() < p_punch:
            w = punch**2 + 0.05
            c = int(self.rng.choice(len(PUNCHES), p=w / w.sum()))
            name = PUNCHES[c]
            n, missed = s.calls[c], s.calls[c] - s.hits[c]
            why = f"the model missed {missed:.0f} of the last {n:.0f}" if n >= 1 else "not measured yet"
            return {"label": f"punches #{self.count}", "action": name, "seconds": PUNCH_SECONDS, "call": name,
                    "title": name.replace("_", " ").upper(), "instruction": "Throw exactly this punch, ONE, and back to the guard.", "why": why}
        names = list(quiet)
        w = np.array([quiet[q] for q in names]) ** 2 + 0.05
        name = names[int(self.rng.choice(len(names), p=w / w.sum()))]
        step, instruction = ACTIONS[name]
        m, f = s.quiet.get(name, (0.0, 0.0))
        if m * 60 / QUIET_SECONDS >= 0.5:
            mistaken = s.mistaken.get(name)
            seen = f", mostly as {mistaken.most_common(1)[0][0].replace('_', ' ')}" if f >= 0.5 and mistaken else ""
            why = f"the model saw {f / (m * 60 / QUIET_SECONDS):.1f} punches in each{seen}"
        else:
            why = "not measured yet"
        return {"label": f"{step} #{self.count}", "action": name, "seconds": QUIET_SECONDS, "call": None,
                "title": name, "instruction": instruction + " Do not punch.", "why": why}


# ---------------------------------------------------------------- the screen


def rolling(history, which):
    """Per update: the classified punches and the false moves a minute, over the last minute."""
    out = []
    for i in range(len(history)):
        s = Stats()
        for h in history[max(0, i - WINDOW_TICKS + 1) : i + 1]:
            s.add(h[which])
        out.append((s.classified(), s.false_rate()))
    return out


def plot(panel, x0, y0, w, h, series, top, title, fmt):
    from record import text

    cv2.rectangle(panel, (x0, y0), (x0 + w, y0 + h), (25, 25, 25), -1)
    text(panel, title, (x0 + 8, y0 + 24), 0.7)
    n = max(len(s) for s, _ in series)
    for values, color in series:
        pts = [(x0 + 10 + int((w - 20) * i / max(n - 1, 1)), y0 + h - 10 - int((h - 50) * min(v, top) / top)) for i, v in enumerate(values) if v is not None]
        for a, b in zip(pts, pts[1:]):
            cv2.line(panel, a, b, color, 3, cv2.LINE_AA)
        if pts:
            cv2.circle(panel, pts[-1], 5, color, -1, cv2.LINE_AA)
            text(panel, fmt(values[-1]), (min(pts[-1][0] + 8, x0 + w - 80), pts[-1][1] - 6), 0.65, color)


def charts(history, size):
    """The panel of the curves: the model of the start (grey) and of now (gold); drawn once an update."""
    from record import GOLD, text

    W, H = size
    panel = np.zeros((2 * H + 100, W, 3), np.uint8)
    start, now = rolling(history, "start"), rolling(history, "now")
    plot(panel, 0, 0, W, H, [([c for c, _ in start], GREY), ([c for c, _ in now], GOLD)], 1.0, "punches classified", lambda v: f"{v:.0%}" if v is not None else "")
    plot(panel, 0, H + 12, W, H, [([f for _, f in start], GREY), ([f for _, f in now], GOLD)], 30.0, "false moves a minute", lambda v: f"{v:.1f}" if v is not None else "")
    text(panel, "grey: start   gold: now", (0, 2 * H + 76), 0.7, GREY)
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--player", default="player", help="a name for the files (no real names needed)")
    parser.add_argument("--minutes", type=float, default=5.0, help="how long the session lasts")
    parser.add_argument("--camera", default="0", help="the number of the camera, or a video file")
    parser.add_argument("--base", nargs="*", default=sorted(glob.glob(str(ROOT / "test_data/*.zip"))), help="the recordings to start from")
    parser.add_argument("--session-weight", type=float, default=3.0, help="how much more a frame of the session counts than one of the base")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", help="the folder of the recording")
    args = parser.parse_args()

    import vision
    import xgboost as xgb
    from live import LiveClassifier
    from record import GOLD, RED, centred, draw_pose, text

    pool = concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"), initializer=worker_start, initargs=(args.base, args.session_weight))
    print(f"Loading {len(args.base)} base recordings and training the start model (in the background) ...", flush=True)
    ready = pool.submit(worker_ready)

    class Live(LiveClassifier):
        def __init__(self):
            self.classes, self.offsets, self.booster = M.CLASSES, quick.OFFSETS, None
            self.reset()

        def use(self, raw):
            booster = xgb.Booster()
            booster.load_model(bytearray(raw))
            booster.set_param({"nthread": 1})
            self.booster = booster

        def observe(self, t, pose):
            return None if self.booster is None else super().observe(t, pose)

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"active-{args.player}-{stamp}"
    out = pathlib.Path(args.out) if args.out else pathlib.Path.home() / "learn-by-boxing-recordings" / name
    out.mkdir(parents=True, exist_ok=True)

    camera = cv2.VideoCapture(int(args.camera) if args.camera.isdigit() else args.camera)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_FPS, 30)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not camera.isOpened():
        sys.exit(f"Could not open the camera {args.camera}.")

    follower = vision.Follower()
    live = Live()
    version = 0
    planner = Planner(np.random.default_rng(args.seed))
    history = []
    panel = None
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 960)

    recording = open(out / f"{name}.jsonl", "w")
    poses = open(out / f"{name}.poses.jsonl", "w")
    # what the trainer gets: the poses of the session, with their actions, the calls and the spans of the steps
    s_t, s_k, s_actions, s_marks, s_steps = [], [], [], [], {}
    origin = time.monotonic()
    phase, seen_since, started = "waiting", None, None
    step, step_start = None, 0.0
    last_call = (None, -1e9)
    shown_move = (None, -1e9)
    pending, next_update = None, None
    index = 0
    stopped = False

    def write(row):
        recording.write(json.dumps(row) + "\n")

    try:
        while True:
            ok, bgr = camera.read()
            if not ok:
                print("The camera gave no picture.", file=sys.stderr)
                break
            t = time.monotonic() - origin
            if index == 0:
                write({"kind": "info", "t": t, "plan": "active", "width": bgr.shape[1], "height": bgr.shape[0], "quick": False})
            index += 1
            pose = follower.observe(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

            if ready is not None and ready.done():
                live.use(ready.result())
                print("  the start model is ready", flush=True)
                ready = None

            label, action = "", ""
            if phase == "waiting":
                seen_since = (seen_since or t) if pose is not None else None
                if ready is None and seen_since is not None and t - seen_since > 1.0:
                    phase, started = "countdown", t + 3.0
            elif phase == "countdown" and t >= started:
                phase, step_start, step = "session", started, planner.next()
                next_update = t + UPDATE
            if phase == "session":
                if t - started >= args.minutes * 60:
                    break
                if t - step_start >= step["seconds"]:
                    step_start += step["seconds"]
                    step = planner.next()
                    step["called"] = False
                label, action = step["label"], step["action"]
                if step["call"] and not step.get("called") and t - step_start >= CALL_AT:
                    step["called"] = True
                    write({"kind": "mark", "t": t, "name": f"mark:{step['call']}", "label": label})
                    s_marks.append((t, step["call"], label))
                    last_call = (step["call"], t)
                    sys.stdout.write("\a")
                    sys.stdout.flush()

            write({"kind": "frame", "t": t, "index": index, "label": label, "action": action})
            if label:
                s_steps.setdefault(label, [t, t])[1] = t
            if pose is not None:
                poses.write(json.dumps({"t": t, "index": index, "pose": [round(float(v), 3) for v in pose.ravel()]}) + "\n")
                if label:
                    s_t.append(t)
                    s_k.append(np.round(pose, 3))
                    s_actions.append(action)
                move = live.observe(t, pose)
                if move is not None:
                    shown_move = (move, t)
            else:
                live.reset()

            # the trainer: take its result, send it what was recorded since
            if pending is not None and pending.done():
                result = pending.result()
                pending = None
                history.append(result)
                planner.learn(result["now"])
                live.use(result["model"])
                version += 1
                panel = None
            if phase == "session" and pending is None and t >= next_update and len(s_t) >= 60:
                next_update = t + UPDATE
                pending = pool.submit(worker_update, np.array(s_t), np.array(s_k, dtype=np.float64), list(s_marks),
                                      {a: list(b) for a, b in s_steps.items()}, np.array(s_actions, dtype=object))

            screen = cv2.flip(bgr, 1)
            if pose is not None:
                draw_pose(screen, pose, bgr.shape[1])
            h, w = screen.shape[:2]
            screen = cv2.resize(screen, (w * 2, h * 2))
            if phase == "waiting":
                centred(screen, "Step in front of the camera," if ready is None else "Loading the model ...", 120, 1.3)
                centred(screen, "the whole body in the picture", 180, 1.3)
            elif phase == "countdown":
                centred(screen, f"{int(np.ceil(started - t))}", 520, 6, GOLD, 12)
            else:
                left = args.minutes * 60 - (t - started)
                text(screen, f"{step['title']}", (24, 60), 1.6, GOLD, 4)
                text(screen, f"{int(left) // 60}:{int(left) % 60:02d} left", (screen.shape[1] - 200, 50), 0.9)
                for i, line in enumerate(textwrap.wrap(step["instruction"], 60)):
                    text(screen, line, (24, 110 + 36 * i), 0.85)
                text(screen, f"why: {step['why']}", (24, 110 + 36 * 2), 0.75, GREY)
                progress = (t - step_start) / step["seconds"]
                cv2.rectangle(screen, (0, screen.shape[0] - 14), (int(screen.shape[1] * progress), screen.shape[0]), GOLD, -1)
                call, at = last_call
                if call is not None and t - at < CALL_SHOWN:
                    centred(screen, call.replace("_", " ").upper(), 520, 3.2, GOLD, 8)
                if history:
                    if panel is None:
                        panel = charts(history, (380, 170))
                    y0, x0 = 200, screen.shape[1] - panel.shape[1] - 16
                    roi = screen[y0 : y0 + panel.shape[0], x0 : x0 + panel.shape[1]]
                    np.copyto(roi, panel, where=panel.any(axis=2, keepdims=True))
                status = "training" if pending is not None else f"next update in {max(0, next_update - t):.0f} s"
                text(screen, f"model #{version}, {status}", (screen.shape[1] - 396, 200 + 2 * 170 + 120), 0.7)
            move, at = shown_move
            if move is not None and t - at < 1.2:
                text(screen, f"model: {move}", (24, screen.shape[0] - 40), 1.2, RED, 3)
            text(screen, "Esc: stop", (screen.shape[1] - 170, screen.shape[0] - 40), 0.8)
            cv2.imshow(WINDOW, screen)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                stopped = True
                break
    finally:
        recording.close()
        poses.close()
        camera.release()
        cv2.destroyAllWindows()
        pool.shutdown(wait=False, cancel_futures=True)

    with open(out / f"{name}.active.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "calls", "classified_start", "classified_now", "none_minutes", "false_start", "false_now"])
        for r in history:
            s0, s1 = r["start"], r["now"]
            minutes = sum(m for m, _ in s1.quiet.values())
            writer.writerow([f"{r['cutoff']:.1f}", int(s1.calls.sum()), int(s0.hits.sum()), int(s1.hits.sum()), f"{minutes:.2f}",
                             int(sum(x for _, x in s0.quiet.values())), int(sum(x for _, x in s1.quiet.values()))])
    frames = [r for r in s_t]
    fps = len(frames) / (frames[-1] - frames[0]) if len(frames) > 1 else 0.0
    print(("Stopped early; kept" if stopped else "Recorded") + f" {index} frames into {out}/ ({fps:.0f} poses a second in the session)")
    print(f"  {name}.jsonl, {name}.poses.jsonl and {name}.active.csv")
    total = {"start": Stats(), "now": Stats()}
    for r in history:
        total["start"].add(r["start"])
        total["now"].add(r["now"])
    for which, title in (("start", "start  "), ("now", "adapted")):
        s = total[which]
        c, fr = s.classified(), s.false_rate()
        print(f"  model of the {title} on what it had not seen: "
              f"{'-' if c is None else f'{c:.0%}'} of {int(s.calls.sum())} punches classified, "
              f"{'-' if fr is None else f'{fr:.1f}'} false moves a minute")
    worst = sorted(((f / max(m * 60 / QUIET_SECONDS, 1e-6), q) for q, (m, f) in total["now"].quiet.items() if m > 0), reverse=True)[:3]
    if worst:
        print("  the actions with the most false moves (of the adapted model, a time): " + ", ".join(f"{q} {x:.1f}" for x, q in worst))


if __name__ == "__main__":
    main()
