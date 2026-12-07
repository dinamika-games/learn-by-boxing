"""Punch the balls: a game for the kids which records the moves for the move classifier on the way.

    venv-ml/bin/python dev/moves/ball_game.py [--player NAME] [--camera 0] [--fullscreen]
        [--punches hook,uppercut,straight] [--level 1] [--frames] [--debug] [--out DIR]

The player sees themselves (mirrored) with their skeleton and a boxing glove on each hand. A ball
flies at them, slowly, in the colour of the glove that should hit it (left: red, right: blue):

* from the side: a hook, swinging across to meet it (a ball from the right: a left hook);
* from above, falling to the chin: an uppercut;
* from far away, growing as it comes closer: a straight punch (a jab).

Hit it with the glove, moving, and it bounces away; let it through, and it bonks you on the nose.
A level is LEVEL_BALLS balls; hit enough of them and the next level is faster. Escape quits.

The gloves follow the hands which YOLOX (body, head, hand; public/models/yolox/) finds on every
frame, matched to the wrists of the pose (vision.py: RTMO, then RTMPose-t, as the game); where it
finds no hand, the glove sits a little beyond the wrist, along the forearm.

It records as record.py does, into DIR (by default
~/learn-by-boxing-recordings/ball-game-<player>-<time>/), so the tools of ml/ take it as any other
recording (the plan "ball-game"):

* every ball is a step of its own, labelled "ball #<n>", its frames carry the "action" (the punch);
* a ball hit with the right glove gets a call ("mark") HIT_TO_CALL seconds before the hit, so that
  the labeller (label_frames in ml/moves_ml.py) finds the peak of the punch after it; a ball
  missed, or hit with the wrong glove, gets no call, and its frames stay unlabelled;
* "hit" rows tell which glove hit which ball and when (the tools of ml/ ignore them).

With --frames, it also saves every camera picture: only with the consent of the parents, and never
to commit nor to upload.
"""

import argparse
import collections
import concurrent.futures
import datetime
import json
import math
import pathlib
import random
import sys
import threading
import time

import cv2
import numpy as np
import pygame

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent / "ml"))

import vision  # noqa: E402
from live import LiveClassifier  # noqa: E402
from camera import open_camera  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
YOLOX_MODEL = ROOT / "public/models/yolox/yolox_n_body_head_hand_Nx3xHxW.onnx"
SOUNDS = ROOT / "public/sounds/punches"

NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 0, 5, 6, 7, 8, 9, 10
SURE = 0.3  # the score of a key point to trust it
WRIST_SURE = 0.1  # NOTE: A fist blurs in a fast punch, and the score of its wrist drops: trust it more.
GLOVE_HOLD = 0.25  # seconds a glove stays where it was when its wrist is lost
# The One Euro filter of the drawn gloves (Casiez et al., 2012): steady when still, little lag when fast.
EURO_MIN_CUTOFF = 1.5  # Hz
EURO_BETA = 0.01  # per pixel a second
EURO_D_CUTOFF = 1.0  # Hz

# ---------------------------------------------------------------- the game's tuning

LEVEL_BALLS = 10  # balls a level
LEVEL_PASS = 6  # hits of a level to go on to the next one
FIRST_FLIGHT = 4.0  # seconds a ball flies to the player on level 1
FASTER = 0.85  # each level, the flight takes this much of the one before
FASTEST_FLIGHT = 1.0
LINGER = 1.0  # seconds a ball waits at its spot for the punch before it bonks the player
PAUSE = 1.2  # seconds between the balls on level 1 (shrinks with the flight)
BALL_RADIUS = 0.42  # in shoulder widths
GLOVE_RADIUS = 0.36
MIN_SPEED = 1.3  # shoulder widths a second the glove has to move in the direction of the punch
STRAIGHT_NEAR = 0.1  # a ball for a straight punch is hittable from this much of its flight on
STRAIGHT_FROM = 3.0  # a ball for a straight punch starts this much bigger: near the camera, coming at the player
APPROACH = 1.5  # shoulder widths from its spot a ball for a hook or an uppercut fades in
LOST_GRACE = 0.6  # seconds the game goes on with the last pose when the player is lost
# A jab goes at the camera: the glove hardly moves in the picture, and the arm shortens so that
# where the glove is jumps about. So the move classifier of the game (public/models/moves/) alone
# decides: the ball, coming at the player, is hit when the classifier gave a jab of that hand at
# least JAB_P in the last JAB_SEEN seconds.
JAB_P = 0.4
JAB_SEEN = 0.4
# NOTE: The classifier was trained on an adult and misses the jabs of the kids, who reach for the
# ball with the arm up. So a jab also counts when the glove of that hand reaches the ball, its
# elbow is up at the shoulder (at least JAB_LIFT shoulder widths above it; negative: below), and
# the hand comes at the ball: the glove moves (JAB_SPEED shoulder widths a second) or the hand
# which YOLOX finds grows (JAB_GROWTH times its size in the last JAB_GROWTH_SEEN seconds: a fist
# coming at the camera gets bigger).
JAB_LIFT = -0.1
JAB_SPEED = 0.8
JAB_GROWTH = 1.25
JAB_GROWTH_SEEN = 0.6
HIT_TO_CALL = 1.0  # the call is recorded this many seconds before the hit
STEP_AFTER_HIT = 0.6  # the step of a ball lasts this much after its hit

LEFT_COLOR = (226, 52, 52)
RIGHT_COLOR = (40, 110, 235)
GOLD = (245, 194, 66)
WHITE = (245, 245, 245)
BONE = (255, 220, 90)


def flight_of(level):
    return max(FASTEST_FLIGHT, FIRST_FLIGHT * FASTER ** (level - 1))


# ---------------------------------------------------------------- YOLOX hands

YOLOX_WIDTH, YOLOX_HEIGHT = 320, 256
YOLOX_STRIDES = (8, 16, 32)


class HandDetector:
    """YOLOX-Body-Head-Hand (nano): the boxes of the hands, in frame pixels (as src/vision/yolox.ts)."""

    def __init__(self, model=YOLOX_MODEL, threshold=0.35):
        self.session = vision.session(model)
        self.input = self.session.get_inputs()[0].name
        self.threshold = threshold
        grids, strides = [], []
        for s in YOLOX_STRIDES:
            gy, gx = np.mgrid[0 : YOLOX_HEIGHT // s, 0 : YOLOX_WIDTH // s]
            grids.append(np.stack([gx.ravel(), gy.ravel()], axis=1))
            strides.append(np.full(gx.size, s))
        self.grid = np.concatenate(grids).astype(np.float32)
        self.stride = np.concatenate(strides).astype(np.float32)[:, None]

    def detect(self, rgb, max_count=4):
        """[n, 5]: x0, y0, x1, y1, score of the hands."""
        height, width = rgb.shape[:2]
        scale = min(YOLOX_WIDTH / width, YOLOX_HEIGHT / height)
        resized = cv2.resize(rgb, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((YOLOX_HEIGHT, YOLOX_WIDTH, 3), 114, np.float32)
        canvas[: resized.shape[0], : resized.shape[1]] = resized[..., ::-1]  # NOTE: BGR, as trained with OpenCV
        out = self.session.run(None, {self.input: canvas.transpose(2, 0, 1)[None]})[0][0]
        score = out[:, 4] * out[:, 7]
        keep = score >= self.threshold
        if not keep.any():
            return np.zeros((0, 5))
        out, score = out[keep], score[keep]
        centre = (out[:, :2] + self.grid[keep]) * self.stride[keep] / scale
        size = np.exp(out[:, 2:4]) * self.stride[keep] / scale
        boxes = np.concatenate([centre - size / 2, centre + size / 2, score[:, None]], axis=1)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
        kept = []
        for box in boxes[np.argsort(-boxes[:, 4])]:
            if len(kept) >= max_count:
                break
            if all(iou(box, k) <= 0.45 for k in kept):
                kept.append(box)
        return np.array(kept)


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------- the player on the screen


class Camera:
    """Reads the camera in a thread of its own, so that the next picture is ready when the game
    has worked through the last one (else the game waits for it and misses every other one).

    A video file is read in step instead, picture by picture.
    """

    def __init__(self, source, origin):
        self.capture = open_camera(source)
        self.live = source.isdigit()
        self.origin = origin
        self.latest = None  # (the picture, its time, its number)
        self.taken = 0
        self.stopped = False
        self.ready = threading.Condition()
        if self.live and self.capture.isOpened():
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def opened(self):
        return self.capture.isOpened()

    def _run(self):
        number = 0
        while not self.stopped:
            ok, bgr = self.capture.read()
            t = time.monotonic() - self.origin
            with self.ready:
                number += 1
                self.latest = (bgr, t, number) if ok else None
                if not ok:
                    self.stopped = True
                self.ready.notify_all()

    def read(self):
        """The newest picture not given yet, and the time it was taken; None when the camera stops."""
        if not self.live:
            ok, bgr = self.capture.read()
            return (bgr, time.monotonic() - self.origin) if ok else None
        with self.ready:
            self.ready.wait_for(lambda: self.stopped or (self.latest is not None and self.latest[2] > self.taken), timeout=2.0)
            if self.latest is None or self.latest[2] <= self.taken:
                return None
            bgr, t, self.taken = self.latest
            return bgr, t

    def release(self):
        self.stopped = True
        if self.live:
            self.thread.join(timeout=1.0)
        self.capture.release()


class View:
    """From the camera frame to the screen: mirrored, fitted and centred."""

    def __init__(self, frame_size, screen_size):
        self.fw, self.fh = frame_size
        self.sw, self.sh = screen_size
        self.scale = min(self.sw / self.fw, self.sh / self.fh)
        self.ox = (self.sw - self.fw * self.scale) / 2
        self.oy = (self.sh - self.fh * self.scale) / 2

    def point(self, x, y):
        return np.array([(self.fw - x) * self.scale + self.ox, y * self.scale + self.oy])

    def surface(self, bgr):
        rgb = cv2.cvtColor(cv2.flip(bgr, 1), cv2.COLOR_BGR2RGB)
        size = (round(self.fw * self.scale), round(self.fh * self.scale))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR)
        return pygame.image.frombuffer(rgb.tobytes(), size, "RGB")


class JabWatcher:
    """The move classifier of the game on every pose: how sure it was of a jab of each hand lately."""

    def __init__(self):
        self.classifier = LiveClassifier()
        self.left = self.classifier.classes.index("straight_left")
        self.right = self.classifier.classes.index("straight_right")
        self.history = collections.deque()

    def observe(self, t, pose):
        p = self.classifier.probabilities(t, pose)
        if p is not None:
            self.history.append((t, float(p[self.left]), float(p[self.right])))
        while self.history and self.history[0][0] < t - JAB_SEEN:
            self.history.popleft()

    def reset(self):
        self.classifier.reset()
        self.history.clear()

    def jab(self, side):
        """The most probability of a jab of that hand in the last JAB_SEEN seconds."""
        return max((pl if side == "left" else pr for _, pl, pr in self.history), default=0.0)


class OneEuro:
    """The One Euro filter of a vector: its cutoff rises with the speed, so that it smooths the
    jitter of a glove held still, and follows a punch with little lag."""

    def __init__(self, min_cutoff=EURO_MIN_CUTOFF, beta=EURO_BETA, d_cutoff=EURO_D_CUTOFF):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.t = self.x = None
        self.dx = None

    @staticmethod
    def alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, t, x):
        x = np.asarray(x, dtype=np.float64)
        if self.t is None or t <= self.t:
            self.t, self.x, self.dx = t, x, np.zeros_like(x)
            return x
        dt = t - self.t
        dx = (x - self.x) / dt
        a_d = self.alpha(self.d_cutoff, dt)
        self.dx = self.dx + a_d * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.dx))
        self.x = self.x + self.alpha(cutoff, dt) * (x - self.x)
        self.t = t
        return self.x


class Glove:
    """A glove on one hand.

    The game checks the hits on the raw positions (no lag; the path swept between two frames, so a
    fast fist does not jump over a ball); it draws the glove where the One Euro filter puts it.
    """

    def __init__(self, side):
        self.side = side
        self.color = LEFT_COLOR if side == "left" else RIGHT_COLOR
        self.position = None  # drawn, filtered (screen)
        self.angle = 0.0  # drawn, degrees, 0: the fingers up
        self.size = 1.0  # the radius in pixels
        self.raw = None  # the last raw position (screen)
        self.previous = None  # the raw position before it
        self.seen = -1e9
        self.lift = None  # how far the elbow is above the shoulder, in shoulder widths
        self.boxes = collections.deque()  # (t, the size of the hand YOLOX found, in frame pixels)
        self.history = collections.deque()
        self.position_filter = OneEuro()
        # NOTE: The direction of the forearm as a vector, which does not wrap around as an angle does.
        self.direction_filter = OneEuro(beta=0.0)
        self.size_filter = OneEuro(beta=0.0)

    def update(self, t, position, angle, radius):
        if position is None:
            if t - self.seen > GLOVE_HOLD:
                self.position = self.raw = self.previous = None
                self.history.clear()
                for f in (self.position_filter, self.direction_filter, self.size_filter):
                    f.reset()
            return
        self.seen = t
        self.previous = self.raw if self.raw is not None else position
        self.raw = position
        self.history.append((t, position))
        while len(self.history) > 2 and self.history[0][0] < t - 0.15:
            self.history.popleft()
        self.position = self.position_filter(t, position)
        a = math.radians(angle)
        d = self.direction_filter(t, [math.cos(a), math.sin(a)])
        self.angle = math.degrees(math.atan2(d[1], d[0]))
        self.size = float(self.size_filter(t, [radius])[0])

    def box(self, t, size):
        if size is not None:
            self.boxes.append((t, size))
        while self.boxes and self.boxes[0][0] < t - JAB_GROWTH_SEEN:
            self.boxes.popleft()

    def growth(self):
        """How much bigger the hand is now than at its smallest in the last JAB_GROWTH_SEEN seconds."""
        if len(self.boxes) < 2:
            return 1.0
        return self.boxes[-1][1] / max(1.0, min(s for _, s in self.boxes))

    def velocity(self):
        """Raw, pixels a second over the last 0.15 s."""
        if len(self.history) < 2:
            return np.zeros(2)
        (t0, p0), (t1, p1) = self.history[0], self.history[-1]
        return (p1 - p0) / max(t1 - t0, 1e-3)

    def distance_to(self, point):
        """How close the raw path of the last frame came to the point."""
        a, b = self.previous, self.raw
        ab = b - a
        n = float(ab @ ab)
        s = 0.0 if n < 1e-9 else min(1.0, max(0.0, float((point - a) @ ab) / n))
        return float(np.hypot(*(a + s * ab - point)))


def place_gloves(t, pose, hands, view, gloves, unit):
    """Match the YOLOX hands to the wrists; the glove of a wrist without a hand sits beyond it, along the forearm."""
    wanted = []
    for glove, shoulder, elbow, wrist in ((gloves["left"], L_SHOULDER, L_ELBOW, L_WRIST), (gloves["right"], R_SHOULDER, R_ELBOW, R_WRIST)):
        sure = pose is not None and pose[shoulder, 2] >= SURE and pose[elbow, 2] >= SURE
        glove.lift = (pose[shoulder, 1] - pose[elbow, 1]) * view.scale / unit if sure else None
        if pose is None or pose[wrist, 2] < WRIST_SURE:
            glove.update(t, None, 0, 0)
            glove.box(t, None)
            continue
        w = pose[wrist, :2]
        e = pose[elbow, :2] if pose[elbow, 2] >= SURE else w + np.array([0.0, unit / view.scale * 0.6])
        guess = w + 0.3 * (w - e)
        wanted.append((glove, w, e, guess))
    free = list(range(len(hands)))
    # NOTE: Greedy, closest first, each hand to one glove at most.
    pairs = sorted(
        ((np.hypot(*(((hands[i, :2] + hands[i, 2:4]) / 2) - guess)), g, i) for g, (_, _, _, guess) in enumerate(wanted) for i in free),
        key=lambda p: p[0],
    )
    chosen = {}
    for d, g, i in pairs:
        if g in chosen or i not in free or d > 0.9 * unit / view.scale:
            continue
        chosen[g] = i
        free.remove(i)
    for g, (glove, w, e, guess) in enumerate(wanted):
        forearm = w - e
        # NOTE: Clockwise from up in the frame, which is counterclockwise on the mirrored screen, as rotozoom turns.
        angle = math.degrees(math.atan2(forearm[0], -forearm[1]))
        if g in chosen:
            box = hands[chosen[g]]
            centre = (box[:2] + box[2:4]) / 2
            radius = max(0.5 * max(box[2] - box[0], box[3] - box[1]) * view.scale, GLOVE_RADIUS * unit)
            glove.box(t, float(np.sqrt((box[2] - box[0]) * (box[3] - box[1]))))
        else:
            centre, radius = guess, GLOVE_RADIUS * unit
            glove.box(t, None)
        glove.update(t, view.point(*centre), angle, min(radius, 0.7 * unit))


def glove_image(color, thumb_right, size=120):
    """A boxing glove, the fingers up, the cuff down."""
    surface = pygame.Surface((size, size), pygame.SRCALPHA)
    dark = tuple(int(c * 0.65) for c in color)
    light = tuple(min(255, int(c + (255 - c) * 0.45)) for c in color)
    cx = size // 2
    # the thumb, on the inner side, behind the fist: it points at the player, the fist at the camera
    shade = tuple(int(c * 0.5) for c in color)
    tx = cx + 24 if thumb_right else cx - 48
    pygame.draw.ellipse(surface, shade, (tx, 34, 24, 36))
    # the fist
    pygame.draw.ellipse(surface, dark, (cx - 38, 6, 76, 80))
    pygame.draw.ellipse(surface, color, (cx - 35, 8, 70, 74))
    pygame.draw.ellipse(surface, light, (cx - 22, 16, 26, 20))
    # the cuff
    pygame.draw.rect(surface, dark, (cx - 26, 74, 52, 38), border_radius=8)
    pygame.draw.rect(surface, WHITE, (cx - 24, 76, 48, 34), border_radius=7)
    pygame.draw.line(surface, (200, 200, 200), (cx - 22, 92), (cx + 22, 92), 3)
    return surface


# ---------------------------------------------------------------- the balls

PUNCHES = ("hook", "uppercut", "straight")


class Ball:
    """A ball for one punch; it flies to its spot near the player and waits there to be hit."""

    def __init__(self, number, punch, side, flight, start_t):
        self.number = number
        self.punch, self.side = punch, side
        self.name = f"{punch}_{side}"
        self.label = f"ball #{number}"
        self.color = LEFT_COLOR if side == "left" else RIGHT_COLOR
        self.flight = flight
        self.age = 0.0  # seconds of flight, frozen while the player is not seen
        self.start_t = start_t
        self.state = "flying"  # flying, hit, bonk, gone
        self.end_t = None  # the time the step of the ball ends
        self.position = None
        self.radius = 0.0
        self.velocity = np.zeros(2)
        self.spin = 0.0
        self.shrink = 1.0
        self.alpha = 255
        self.hit_age = 0.0
        self.start = None

    def spot(self, body):
        """Where the ball waits for the punch, and where it comes from (screen)."""
        nose, unit, sw, sh = body["nose"], body["unit"], body["sw"], body["sh"]
        sign = -1 if self.side == "left" else 1  # NOTE: Mirrored: the left of the player is on the left of the screen.
        if self.punch == "hook":
            # NOTE: A hook swings across, so it meets a ball coming from the other side: a left hook,
            # one from the right, which waits just right of the face.
            spot = nose + np.array([-sign * 0.55 * unit, 0.25 * unit])
            start = spot + np.array([-sign * APPROACH * unit, -0.3 * unit])
        elif self.punch == "uppercut":
            spot = nose + np.array([sign * 0.45 * unit, 0.55 * unit])
            start = spot + np.array([0.0, -APPROACH * unit])
        else:
            spot = nose + np.array([sign * 0.5 * unit, 0.1 * unit])
            # NOTE: On the line of the jab: it only comes closer, from the camera, growing smaller.
            start = spot.copy()
        return spot, start

    def progress(self):
        return min(1.0, self.age / self.flight)

    def hittable(self):
        return self.state == "flying" and (self.punch != "straight" or self.progress() >= STRAIGHT_NEAR)

    def fly(self, dt, body):
        """Advance by dt (seen: the player is seen, so the clock runs). Gives 'bonk' when the ball gets through."""
        if self.state == "flying":
            if body is None:
                return None
            self.age += dt
            spot, start = self.spot(body)
            # NOTE: Near the player, who may move: where it starts follows them.
            self.start = start
            p = self.progress()
            ease = 1 - (1 - p) ** 2
            unit = body["unit"]
            if self.punch == "straight":
                self.position = self.start + (spot - self.start) * ease
                self.radius = BALL_RADIUS * unit * (1 + (STRAIGHT_FROM - 1) * (1 - ease) ** 2)
                self.alpha = int(60 + 195 * ease)
            else:
                # NOTE: Fades in close to where it is hit, and glides to its spot.
                self.position = self.start + (spot - self.start) * ease
                self.radius = BALL_RADIUS * unit
                self.alpha = int(255 * min(1.0, 0.15 + 0.85 * p / 0.5))
            if self.age >= self.flight + LINGER:
                self.state = "bonk"
                self.velocity = (body["nose"] - self.position) * 4.0
                return "bonk"
        elif self.state == "bonk":
            self.position = self.position + self.velocity * dt
            self.velocity = self.velocity + np.array([0.0, 2500.0]) * dt
            if body is not None and self.velocity[1] < 1200 and np.hypot(*(self.position - body["nose"])) < 0.25 * body["unit"]:
                self.velocity = np.array([random.choice((-1, 1)) * 250.0, -500.0])  # NOTE: Bounces off the nose.
        elif self.state == "hit":
            self.position = self.position + self.velocity * dt
            self.velocity = self.velocity + np.array([0.0, 600.0]) * dt
            self.spin += 720 * dt
            self.hit_age += dt
            if self.punch == "straight":
                # NOTE: Back at the camera: it grows and fades.
                self.shrink *= 5.0**dt
                self.alpha = max(0, int(255 * (1 - self.hit_age / 0.5)))
        return None

    def strike(self, glove, unit, watcher):
        """Is it hit by the glove, moving the way of the punch (a jab: as the move classifier sees it)?"""
        if not self.hittable():
            return False
        if self.punch == "straight":
            if watcher.jab(glove.side) >= JAB_P:
                return "model"
            if glove.raw is None or glove.lift is None or glove.lift < JAB_LIFT:
                return False
            if glove.distance_to(self.position) > self.radius + glove.size:
                return False
            if np.hypot(*glove.velocity()) / unit >= JAB_SPEED:
                return "reach"
            if glove.growth() >= JAB_GROWTH:
                return "reach, growing"
            return False
        if glove.raw is None or glove.distance_to(self.position) > self.radius + 0.8 * glove.size:
            return False
        v = glove.velocity() / unit
        if self.punch == "hook":
            # NOTE: A hook swings across: the left glove to the right of the screen, the right one to the left.
            along = v[0] if glove.side == "left" else -v[0]
            return along >= MIN_SPEED
        # NOTE: An uppercut drives up.
        return -v[1] >= MIN_SPEED

    def bounce(self, glove, unit):
        self.state = "hit"
        v = glove.velocity()
        if self.punch == "hook":
            away = np.array([1.0 if self.side == "left" else -1.0, -0.6])
        elif self.punch == "uppercut":
            away = np.array([0.2 if self.side == "right" else -0.2, -1.0])
        else:
            self.velocity = np.zeros(2)
            return
        self.velocity = v * 0.8 + away / np.hypot(*away) * 9 * unit

    def off_screen(self, sw, sh):
        x, y = self.position
        r = self.radius * self.shrink
        if self.alpha <= 0:
            return True
        return x < -2 * r or x > sw + 2 * r or y > sh + 2 * r or y < -6 * r or r < 3


def draw_ball(screen, ball):
    if ball.position is None:
        return
    r = max(2, int(ball.radius * ball.shrink))
    if ball.alpha <= 0:
        return
    if ball.alpha < 255:
        # NOTE: See-through: drawn on a surface of its own, blended in.
        layer = pygame.Surface((2 * r + 2, 2 * r + 2), pygame.SRCALPHA)
        position = ball.position
        ball.position = np.array([r + 1.0, r + 1.0])
        alpha, ball.alpha = ball.alpha, 255
        draw_ball(layer, ball)
        ball.position, ball.alpha = position, alpha
        layer.set_alpha(alpha)
        screen.blit(layer, (int(position[0]) - r - 1, int(position[1]) - r - 1))
        return
    x, y = int(ball.position[0]), int(ball.position[1])
    dark = tuple(int(c * 0.6) for c in ball.color)
    pygame.draw.circle(screen, dark, (x, y), r)
    pygame.draw.circle(screen, ball.color, (x, y), int(r * 0.9))
    # the seam, turning as it spins
    a = math.radians(ball.spin)
    for k in (0, 1):
        b = a + k * math.pi
        pygame.draw.line(screen, dark, (x + r * 0.9 * math.cos(b), y + r * 0.9 * math.sin(b)), (x, y), max(1, r // 10))
    pygame.draw.circle(screen, (255, 255, 255), (int(x - r * 0.35), int(y - r * 0.35)), max(1, int(r * 0.22)))


# ---------------------------------------------------------------- effects


class Burst:
    def __init__(self, t, position, text, color, size):
        self.t, self.position, self.text, self.color, self.size = t, position, text, color, size
        angle = [random.uniform(0, 2 * math.pi) for _ in range(14)]
        self.sparks = [(math.cos(a), math.sin(a), random.uniform(0.6, 1.4)) for a in angle]

    def draw(self, screen, font, t):
        age = t - self.t
        if age > 0.8:
            return False
        x, y = self.position
        for dx, dy, speed in self.sparks:
            d = self.size * (0.5 + 3 * age * speed)
            pygame.draw.circle(screen, GOLD, (int(x + dx * d), int(y + dy * d)), max(2, int(self.size * 0.12 * (1 - age))))
        label = font.render(self.text, True, self.color)
        outline = font.render(self.text, True, (0, 0, 0))
        rect = label.get_rect(center=(x, y - self.size - 60 * age))
        for ox, oy in ((-3, 0), (3, 0), (0, -3), (0, 3)):
            screen.blit(outline, rect.move(ox, oy))
        screen.blit(label, rect)
        return True


def shadowed(screen, font, s, center, color=WHITE):
    label = font.render(s, True, color)
    outline = font.render(s, True, (0, 0, 0))
    rect = label.get_rect(center=center)
    for ox, oy in ((-3, 0), (3, 0), (0, -3), (0, 3), (-2, -2), (2, 2), (-2, 2), (2, -2)):
        screen.blit(outline, rect.move(ox, oy))
    screen.blit(label, rect)


def load_sounds():
    try:
        pygame.mixer.init()
    except pygame.error:
        return {"heavy": [], "medium": []}
    return {kind: [pygame.mixer.Sound(str(p)) for p in sorted(SOUNDS.glob(f"{kind}_*.ogg"))] for kind in ("heavy", "medium")}


def play(sounds, kind):
    if sounds[kind]:
        random.choice(sounds[kind]).play()


# ---------------------------------------------------------------- the game


def body_of(pose, view):
    """Where the player is on the screen: the nose (or the middle of the shoulders, a little up) and the shoulder width."""
    if pose is None or pose[L_SHOULDER, 2] < SURE or pose[R_SHOULDER, 2] < SURE:
        return None
    ls, rs = view.point(*pose[L_SHOULDER, :2]), view.point(*pose[R_SHOULDER, :2])
    unit = max(np.hypot(*(ls - rs)), 20.0)
    nose = view.point(*pose[NOSE, :2]) if pose[NOSE, 2] >= SURE else (ls + rs) / 2 - np.array([0, 0.7 * unit])
    return {"nose": nose, "unit": unit, "sw": view.sw, "sh": view.sh}


class Deck:
    """The punches of the next balls: every punch as often, shuffled."""

    def __init__(self, punches):
        self.kinds = [(p, s) for p in punches for s in ("left", "right")]
        self.bag = []
        self.last = None

    def draw(self):
        if not self.bag:
            self.bag = self.kinds[:]
            random.shuffle(self.bag)
            if len(self.bag) > 1 and self.bag[-1] == self.last:
                self.bag.insert(0, self.bag.pop())
        self.last = self.bag.pop()
        return self.last


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--player", default="player", help="a name for the files (no real names needed)")
    parser.add_argument("--camera", default="0", help="the number of the camera, or a video file")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--punches", default="hook,uppercut,straight", help="the punches of the balls, separated by commas")
    parser.add_argument("--level", type=int, default=1, help="the level to start on")
    parser.add_argument("--frames", action="store_true", help="also save every camera picture (only with consent)")
    parser.add_argument("--debug", action="store_true", help="show the hands YOLOX finds and the speeds of the gloves")
    parser.add_argument("--out", help="the folder of the recording")
    args = parser.parse_args()
    punches = [p.strip() for p in args.punches.split(",") if p.strip()]
    if not punches or any(p not in PUNCHES for p in punches):
        sys.exit(f"--punches takes some of {', '.join(PUNCHES)}.")

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"ball-game-{args.player}-{stamp}"
    out = pathlib.Path(args.out) if args.out else pathlib.Path.home() / "learn-by-boxing-recordings" / name
    out.mkdir(parents=True, exist_ok=True)
    frames_dir = out / f"{name}.frames"
    if args.frames:
        frames_dir.mkdir(exist_ok=True)

    origin = time.monotonic()
    camera = Camera(args.camera, origin)
    if not camera.opened():
        sys.exit(f"Could not open the camera {args.camera}.")
    first = camera.read()
    if first is None:
        camera.release()
        sys.exit("The camera gave no picture.")
    bgr, t = first

    pygame.init()
    pygame.display.set_caption("Punch the balls!")
    # NOTE: Drawn at the size of the camera picture, and scaled up to the window by SDL: a quarter
    # of the pixels of 1280x960 to draw, and the picture needs no resizing.
    flags = pygame.SCALED | (pygame.FULLSCREEN if args.fullscreen else 0)
    screen = pygame.display.set_mode((bgr.shape[1], bgr.shape[0]), flags)
    sw, sh = screen.get_size()
    view = View((bgr.shape[1], bgr.shape[0]), (sw, sh))
    big = pygame.font.Font(None, sh // 6)
    medium = pygame.font.Font(None, sh // 13)
    small = pygame.font.Font(None, sh // 26)
    sounds = load_sounds()
    gloves = {"left": Glove("left"), "right": Glove("right")}
    glove_art = {"left": glove_image(LEFT_COLOR, thumb_right=True), "right": glove_image(RIGHT_COLOR, thumb_right=False)}

    follower = vision.Follower()
    hands_detector = HandDetector()
    deck = Deck(punches)
    watcher = JabWatcher()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    recording = open(out / f"{name}.jsonl", "w")
    poses_file = open(out / f"{name}.poses.jsonl", "w")

    def write(row):
        recording.write(json.dumps(row) + "\n")

    write({"kind": "info", "t": 0.0, "plan": "ball-game", "width": bgr.shape[1], "height": bgr.shape[0], "quick": False})
    index = 0
    phase = "waiting"  # waiting, countdown, play, level
    seen_since = None
    phase_t = 0.0
    level = max(1, args.level)
    level_balls = level_hits = 0
    total_hits = total_balls = 0
    streak = best_streak = 0
    ball = None  # the current ball
    next_ball_t = 0.0
    number = 0
    bursts = []
    message = (None, 0.0)
    last_t = 0.0
    unit_smooth = None
    last_body, last_body_t = None, -1e9
    stopped = False

    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q)):
                    stopped = True
            if stopped:
                break
            if index > 0:
                got = camera.read()
                if got is None:
                    print("The camera gave no picture.", file=sys.stderr)
                    break
                bgr, t = got
            dt = min(t - last_t, 0.1)
            last_t = t
            index += 1
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            # NOTE: YOLOX runs beside the pose: onnxruntime lets go of the GIL.
            hands_job = pool.submit(hands_detector.detect, rgb)
            pose = follower.observe(rgb)
            hands = hands_job.result()
            body = body_of(pose, view)
            if body is not None:
                unit_smooth = body["unit"] if unit_smooth is None else 0.8 * unit_smooth + 0.2 * body["unit"]
                body["unit"] = unit_smooth
            unit = unit_smooth or 100.0
            place_gloves(t, pose, hands, view, gloves, unit)
            # NOTE: Lost for a frame or two (a blurred punch), the game goes on with the last pose.
            if body is not None:
                last_body, last_body_t = body, t
            elif last_body is not None and t - last_body_t < LOST_GRACE:
                body = last_body
            if pose is not None:
                watcher.observe(t, pose)
            elif t - last_body_t >= LOST_GRACE:
                watcher.reset()

            # ---- the game
            if phase == "waiting":
                seen_since = (seen_since or t) if body is not None else None
                if seen_since is not None and t - seen_since > 1.0:
                    phase, phase_t = "countdown", t + 3.0
            elif phase == "countdown" and t >= phase_t:
                phase, phase_t = "level", t + 2.0
            elif phase == "level" and t >= phase_t:
                phase, next_ball_t = "play", t
                level_balls = level_hits = 0

            if phase == "play" and ball is None and t >= next_ball_t and level_balls < LEVEL_BALLS:
                number += 1
                punch, side = deck.draw()
                ball = Ball(number, punch, side, flight_of(level), t)

            if ball is not None:
                result = ball.fly(dt, body)
                if result == "bonk":
                    streak = 0
                    message = ("Oops!", t)
                    play(sounds, "medium")
                    ball.end_t = t
                if ball.state == "flying" and body is not None:
                    for glove in gloves.values():
                        by = ball.strike(glove, unit, watcher)
                        if by:
                            right_glove = glove.side == ball.side
                            ball.bounce(glove, unit)
                            ball.end_t = t + STEP_AFTER_HIT
                            write({"kind": "hit", "t": t, "ball": ball.label, "punch": ball.name, "glove": glove.side, "right_glove": right_glove, "by": by if isinstance(by, str) else "glove"})
                            if right_glove:
                                write({"kind": "mark", "t": max(ball.start_t, t - HIT_TO_CALL), "name": f"mark:{ball.name}", "label": ball.label})
                                level_hits += 1
                                streak += 1
                                best_streak = max(best_streak, streak)
                                bursts.append(Burst(t, ball.position.copy(), random.choice(("POW!", "BAM!", "WHAM!", "BOOM!")), GOLD, ball.radius))
                                play(sounds, "heavy")
                            else:
                                streak = 0
                                other = "LEFT" if ball.side == "left" else "RIGHT"
                                message = (f"The {other} glove!", t)
                                play(sounds, "medium")
                            break
                if ball.state in ("hit", "bonk") and ball.end_t is not None and t >= ball.end_t and ball.off_screen(sw, sh):
                    level_balls += 1
                    total_balls += 1
                    ball = None
                    next_ball_t = t + PAUSE * flight_of(level) / FIRST_FLIGHT + 0.3
                    if level_balls >= LEVEL_BALLS:
                        total_hits += level_hits
                        passed = level_hits >= LEVEL_PASS
                        message = (f"{level_hits} of {LEVEL_BALLS}! " + ("Faster now!" if passed else "Once more!"), t)
                        if passed:
                            level += 1
                        phase, phase_t = "level", t + 3.0

            label = ball.label if ball is not None else ""
            write({"kind": "frame", "t": t, "index": index, "label": label, "action": ball.name if ball is not None else "",
                   "hands": [[round(float(v), 1) for v in box[:4]] + [round(float(box[4]), 3)] for box in hands]})
            if args.frames:
                cv2.imwrite(str(frames_dir / f"{index:05d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if pose is not None:
                poses_file.write(json.dumps({"t": t, "index": index, "pose": [round(float(v), 3) for v in pose.ravel()]}) + "\n")

            # ---- the screen
            screen.fill((20, 20, 30))
            screen.blit(view.surface(bgr), (view.ox, view.oy))
            dim = pygame.Surface((sw, sh), pygame.SRCALPHA)
            dim.fill((0, 0, 0, 70))
            screen.blit(dim, (0, 0))
            if pose is not None:
                width = max(3, int(unit * 0.06))
                for a, b in vision.BONES:
                    if pose[a, 2] >= SURE and pose[b, 2] >= SURE:
                        pygame.draw.line(screen, BONE, view.point(*pose[a, :2]), view.point(*pose[b, :2]), width)
                for i in range(vision.KEYPOINT_COUNT):
                    if pose[i, 2] >= SURE and i not in (L_WRIST, R_WRIST):
                        pygame.draw.circle(screen, WHITE, view.point(*pose[i, :2]), width)
            if args.debug:
                for box in hands:
                    a, b = view.point(box[0], box[1]), view.point(box[2], box[3])
                    pygame.draw.rect(screen, (0, 255, 0), (min(a[0], b[0]), a[1], abs(b[0] - a[0]), b[1] - a[1]), 2)
            in_front = ball is not None and (ball.state == "hit" or ball.punch == "straight")
            if ball is not None and not in_front:
                draw_ball(screen, ball)
            for glove in gloves.values():
                if glove.position is not None:
                    image = pygame.transform.rotozoom(glove_art[glove.side], glove.angle, 2.0 * glove.size / 80)
                    screen.blit(image, image.get_rect(center=(int(glove.position[0]), int(glove.position[1]))))
                    if args.debug:
                        v = glove.velocity() / unit
                        shadowed(screen, small, f"{v[0]:+.1f} {v[1]:+.1f}", (glove.position[0], glove.position[1] - glove.size - 20))
            if in_front:
                draw_ball(screen, ball)
            bursts = [b for b in bursts if b.draw(screen, medium, t)]

            if phase == "waiting":
                shadowed(screen, medium, "Step in front of the camera,", (sw // 2, sh // 6))
                shadowed(screen, medium, "the whole body in the picture", (sw // 2, sh // 6 + sh // 12))
            elif phase == "countdown":
                shadowed(screen, big, str(int(math.ceil(phase_t - t))), (sw // 2, sh // 2), GOLD)
            elif phase == "level":
                shadowed(screen, big, f"Level {level}", (sw // 2, sh // 3), GOLD)
                shadowed(screen, small, "Red ball: the red glove. Blue ball: the blue glove.", (sw // 2, sh // 3 + sh // 9))
            if phase in ("play", "level"):
                shadowed(screen, medium, f"Level {level}", (sw // 8, sh // 18), GOLD)
                shadowed(screen, medium, f"{level_hits}/{LEVEL_BALLS}", (sw // 2, sh // 18))
                if streak >= 3:
                    shadowed(screen, medium, f"{streak} in a row!", (sw * 7 // 8, sh // 18), GOLD)
            if phase == "play" and body is None:
                shadowed(screen, medium, "Come back into the picture!", (sw // 2, sh // 2))
            text, at = message
            if text and t - at < 1.5:
                shadowed(screen, medium, text, (sw // 2, sh - sh // 10), GOLD)
            shadowed(screen, small, "Esc: stop", (sw - 80, sh - 25))
            pygame.display.flip()
    finally:
        recording.close()
        poses_file.close()
        camera.release()
        pool.shutdown()
        pygame.quit()
    print(f"Level {level}; {total_hits} hits of {total_balls} balls in the finished levels; the best streak {best_streak}.")
    print(f"Recorded {index} frames into {out}/ ({name}.jsonl and {name}.poses.jsonl" + (f", the pictures in {name}.frames/)" if args.frames else ")"))


if __name__ == "__main__":
    main()
