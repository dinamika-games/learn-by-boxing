"""Throw the punch of the sign: a game for the kids which records the moves for the move classifier.

    venv-ml/bin/python dev/moves/sign_game.py [--player NAME] [--camera 0] [--fullscreen]
        [--punches hook,uppercut,straight] [--round 1] [--frames] [--debug] [--out DIR]

There is nothing to reach for: as in the quiz, the player sees a
sign of the punch to throw (an arrow of a hook, of an uppercut, a jab coming at you; red for the
left hand, blue for the right one, on the side of that hand) and throws it into the air. Their
boxer on the screen lands it on the opponent; a knock-out opens the next round. Between the signs
there is none, and the player waits in the guard. The hands come at random, and the time for a
sign adapts, so that about one sign in six comes too late and the opponent hits back.

A round has one kind of punch (hooks, then uppercuts, then jabs, and round again; its start
shows it), only the hand changes: so the kind is never wrong, and which hand threw it is easy to
tell from the wrists, without the classifier.

So the recording knows what the player meant, and when:

* a sign is a step "cue #<n>" (its frames carry the "action"); the punch is found with the move
  classifier of the game, whose probability of a punch of that hand (any kind) is raised by a
  prior (BOOST: the player was told to throw it): it is taken when the raised probability is at
  least 0.5 and the wrist of that hand moved more than the other one, or, where the classifier
  misses it, when that wrist alone moved far (MOTION_ONLY). A taken punch gets a call
  ("mark") HIT_TO_CALL seconds before it, so that the labeller (label_frames in ml/moves_ml.py)
  finds its peak; the "hit" row tells how it was taken ("model" or "motion"), to train on either;
* a punch of the other hand is "wrong": no call, the sign stays, and the player may try again;
* a sign which runs out gets no call: its frames stay unlabelled;
* the pause between the signs is a step "rest #<n>", all of it "none" (see NONE_STEPS); a pause
  in which the classifier saw a punch start (the player did not wait for the sign) goes into
  <name>.skip.csv, left out of the training.

The fighters are drawn by the game. To use sprites (e.g., CC0 or CC-BY art; keep its licence
beside it), put PNGs into dev/moves/sprites/player/ and dev/moves/sprites/opponent/, named
idle.png, straight.png, hook.png, uppercut.png, hurt.png, ko.png and win.png (any missing one is
drawn instead), the fighter facing right, the feet at the bottom of the picture.

With --frames, it also saves every camera picture: only with the consent of the parents, and never
to commit nor to upload.
"""

import argparse
import collections
import datetime
import json
import math
import pathlib
import random
import sys
import time

import cv2
import numpy as np
import pygame

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent / "ml"))

import vision  # noqa: E402
from screen import (  # noqa: E402
    BONE, GOLD, L_SHOULDER, L_WRIST, LEFT_COLOR, LOST_GRACE, R_SHOULDER, R_WRIST, RIGHT_COLOR, SURE, WHITE, WRIST_SURE,
    Burst, Camera, View, glove_image, load_sounds, play, shadowed,
)
from live import LiveClassifier  # noqa: E402

SPRITES = pathlib.Path(__file__).resolve().parent / "sprites"

# ---------------------------------------------------------------- the game's tuning

FIRST_CUE = 2.5  # seconds a sign waits for its punch at the start
# NOTE: The time adapts to the player: SOONER times as long after a punch in time, LATER times
# after a late one. It settles where ln(1/SOONER) / (ln(1/SOONER) + ln(LATER)) of the signs come
# too late: about one in six, so that the player takes a hit now and then.
SOONER = 0.95
LATER = 1.3
SHORTEST_CUE, LONGEST_CUE = 0.7, 4.0
MAX_RUN = 3  # signs of the same hand in a row, at most
REST = (1.6, 3.0)  # seconds between the signs, at random, so that the player cannot guess when the next one comes
OPPONENT_HITS = 8  # punches to knock the opponent out
PLAYER_HITS = 5  # signs run out to be knocked out
INTRO = 4.0  # seconds of the start of a round, which shows its punch
DEMO_EVERY = 0.8  # the boxer throws the punch of the round this often in the start of a round
STEP_AFTER = 0.6  # the step of a sign lasts this much after its punch

# How a punch is taken. The classifier gives p of a punch of the hand of the sign (any kind: the
# round has one); the player was told to throw it, so its odds are raised BOOST times:
# p * BOOST / (p * BOOST + 1 - p) >= 0.5, i.e., p >= 1 / (1 + BOOST). The wrist of that hand has
# to have moved too (MIN_MOTION shoulder widths from where it was, relative to the shoulders),
# at least as far as the other one.
BOOST = 4.0
MIN_MOTION = 0.25
# Where the classifier misses it: that wrist moved this far (a jab goes at the camera and moves
# little in the picture), more than the other one.
MOTION_ONLY = {"hook": 0.8, "uppercut": 0.8, "straight": 0.5}
MOTION_OTHER = 1.3  # the wrist of the sign moved this many times as far as the other one (a wrong hand: the other way round)
WRONG_GAP = 0.3  # the call of a punch after a wrong one is at least this long after it
REST_PUNCH_P = 0.6  # the classifier saw a punch in a pause: the pause is skipped
# NOTE: A pause starts while the classifier still sees the punch just taken (it is taken before its
# peak, and the classifier looks a second back): only a punch which starts in the pause counts, so
# the classifier has to see no punch (every one below REST_CALM) before.
REST_CALM = 0.3
HIT_TO_CALL = 1.2  # the call is recorded this many seconds before the punch is taken
EARLIEST = 0.15  # a punch is taken this long after its sign at the earliest

OPPONENTS = [  # (name, colour of the body, colour of the gloves)
    ("Bumble", (236, 178, 60), (60, 60, 70)),
    ("Ferro", (150, 160, 175), (230, 120, 40)),
    ("Mossy", (90, 170, 100), (200, 70, 140)),
    ("Duke Puff", (190, 120, 200), (250, 230, 90)),
    ("Captain Crunch", (210, 90, 70), (70, 160, 220)),
]
PLAYER_BODY = (245, 205, 170)
NAMES = {"straight": "JAB", "hook": "HOOK", "uppercut": "UPPERCUT"}


# ---------------------------------------------------------------- the fighters

# Where the gloves go, in units of the fighter (about 4.2 tall), facing right, from the hip, up
# negative: (the front glove, the back glove).
HIP = 1.3  # the height of the hip
GUARD = ((0.55, -1.35), (0.3, -1.25))
REACH = {"straight": (1.45, -1.4), "hook": (0.95, -1.55), "uppercut": (0.8, -1.9)}
PUNCH_SECONDS = 0.32


class Fighter:
    """A boxer, drawn with shapes (or from sprites), with a pose that plays out and returns to the guard."""

    def __init__(self, facing, body, gloves, sprite_dir=None):
        self.facing = facing  # 1: right, -1: left
        self.body = body
        self.gloves = gloves  # (front, back)
        self.pose, self.pose_t, self.side = "idle", -1e9, "left"
        self.sprites = {}
        if sprite_dir is not None and sprite_dir.is_dir():
            for p in sprite_dir.glob("*.png"):
                self.sprites[p.stem] = pygame.image.load(str(p)).convert_alpha()

    def act(self, pose, t, side="left"):
        self.pose, self.pose_t, self.side = pose, t, side

    def current(self, t):
        age = max(0.0, t - self.pose_t)
        if self.pose in NAMES and age > PUNCH_SECONDS:
            return "idle", 0.0
        if self.pose == "hurt" and age > 0.45:
            return "idle", 0.0

        return self.pose, age

    def draw(self, screen, x, ground, s, t):
        pose, age = self.current(t)
        sprite = self.sprites.get(pose)
        if sprite is None:
            self._draw_shapes(screen, x, ground, s, t, pose, age)
            return
        h = 4.2 * s
        image = pygame.transform.smoothscale(sprite, (max(1, int(sprite.get_width() * h / sprite.get_height())), int(h)))
        if self.facing < 0:
            image = pygame.transform.flip(image, True, False)
        screen.blit(image, image.get_rect(midbottom=(int(x), int(ground))))

    def _draw_shapes(self, screen, x, ground, s, t, pose, age):
        # NOTE: In units of the fighter, facing right, the feet at (0, 0), up is negative.
        bob = 0.05 * math.sin(t * 5.0) if pose in ("idle", "win") else 0.0
        angle, lean = 0.0, 0.0
        front, back = GUARD
        if pose in NAMES:
            f = math.sin(math.pi * min(1.0, age / PUNCH_SECONDS))  # out and back
            goal = REACH[pose]
            if self.side == "left":
                front = tuple(a + (b - a) * f for a, b in zip(front, goal))
            else:
                back = tuple(a + (b - a) * f for a, b in zip(back, goal))
            lean = 0.1 * f
        elif pose == "hurt":
            f = math.sin(math.pi * min(1.0, age / 0.45))
            lean, front, back = -0.25 * f, (0.6, -1.0), (0.1, -0.9)
        elif pose == "ko":
            angle = -85 * min(1.0, age / 0.6)
            front, back = (0.7, -0.8), (-0.2, -0.9)
        elif pose == "win":
            front, back = (0.35, -2.25), (-0.15, -2.2)
        rot = math.radians(angle)
        c, si = math.cos(rot), math.sin(rot)

        def at(px, py):
            if py < -HIP:  # the upper body leans and bobs
                px += lean * (-py - HIP)
                py += bob
            rx, ry = px * c - py * si, px * si + py * c  # turned about the feet when knocked out
            return int(x + self.facing * rx * s), int(ground + ry * s)

        dark = tuple(int(v * 0.6) for v in self.body)
        w = max(2, int(0.22 * s))
        hip = (0.0, -HIP)
        for fx in (-0.35, 0.35):
            pygame.draw.line(screen, dark, at(*hip), at(fx, 0.0), w + 2)
        up = lambda g: (g[0], g[1] - HIP)  # noqa: E731  the gloves are given from the hip
        self._arm(screen, at(-0.15, -HIP - 1.15), at(*up(back)), dark, self.gloves[1], s, w)
        rx, ry = int(0.48 * s), int(0.7 * s)
        body = pygame.Surface((2 * rx + 4, 2 * ry + 4), pygame.SRCALPHA)
        pygame.draw.ellipse(body, dark, (0, 0, 2 * rx + 4, 2 * ry + 4))
        pygame.draw.ellipse(body, self.body, (2, 2, 2 * rx, 2 * ry))
        body = pygame.transform.rotate(body, -angle * self.facing)
        screen.blit(body, body.get_rect(center=at(0.0, -HIP - 0.7)))
        head = at(0.12, -HIP - 1.65)
        r = int(0.38 * s)
        pygame.draw.circle(screen, dark, head, r + 2)
        pygame.draw.circle(screen, self.body, head, r)
        eye = (head[0] + int(self.facing * 0.17 * s), head[1] - int(0.06 * s))
        if pose == "ko":
            for d in (-1, 1):
                pygame.draw.line(screen, (30, 30, 30), (eye[0] - 4, eye[1] - 4 * d), (eye[0] + 4, eye[1] + 4 * d), 2)
            for k in range(3):
                a = t * 4 + k * 2.1
                pygame.draw.circle(screen, GOLD, (int(head[0] + math.cos(a) * r * 1.4), int(head[1] - r * 1.3 + math.sin(a) * r * 0.4)), max(2, r // 5))
        else:
            pygame.draw.circle(screen, (30, 30, 30), eye, max(2, int(0.07 * s)))
        self._arm(screen, at(0.25, -HIP - 1.15), at(*up(front)), dark, self.gloves[0], s, w)

    @staticmethod
    def _arm(screen, a, b, dark, color, s, w):
        pygame.draw.line(screen, dark, a, b, w)
        r = int(0.24 * s)
        pygame.draw.circle(screen, tuple(int(v * 0.6) for v in color), b, r + 2)
        pygame.draw.circle(screen, color, b, r)
        pygame.draw.circle(screen, tuple(min(255, int(v + (255 - v) * 0.5)) for v in color), (b[0] - r // 3, b[1] - r // 3), max(1, r // 3))


# ---------------------------------------------------------------- the signs


def bezier(p0, p1, p2, n=24):
    s = np.linspace(0, 1, n)[:, None]
    return (1 - s) ** 2 * np.array(p0) + 2 * (1 - s) * s * np.array(p1) + s**2 * np.array(p2)


def thick_arrow(screen, points, color, width):
    dark = tuple(int(v * 0.45) for v in color)
    tip, before = points[-1], points[-4]
    d = (tip - before) / max(1e-6, np.hypot(*(tip - before)))
    n = np.array([-d[1], d[0]])
    head = [(tip + d * width * 1.3).astype(int), (tip - d * width * 0.6 + n * width * 1.4).astype(int), (tip - d * width * 0.6 - n * width * 1.4).astype(int)]
    for color_, extra in ((dark, 6), (color, 0)):
        for a, b in zip(points[:-2], points[1:-1]):
            pygame.draw.line(screen, color_, a.astype(int), b.astype(int), width + extra)
        for q in points[:-1]:
            pygame.draw.circle(screen, color_, q.astype(int), (width + extra) // 2)
    pygame.draw.polygon(screen, color, head)
    pygame.draw.polygon(screen, dark, head, 3)


def draw_sign(screen, centre, size, punch, side, glove_art, font, t):
    """The sign of a punch, as the player sees themselves in a mirror: the left hand on the left."""
    color = LEFT_COLOR if side == "left" else RIGHT_COLOR
    sign = -1 if side == "left" else 1
    cx, cy = centre

    def p(x, y):
        return (cx + x * size, cy + y * size)

    width = max(6, int(size * 0.16))
    if punch == "hook":
        start = p(sign * 0.95, 0.25)
        thick_arrow(screen, bezier(start, p(sign * 0.45, -0.75), p(-sign * 0.3, -0.15)), color, width)
    elif punch == "uppercut":
        start = p(sign * 0.45, 0.85)
        thick_arrow(screen, bezier(start, p(sign * 0.7, -0.05), p(sign * 0.25, -0.8)), color, width)
    else:
        start = p(sign * 0.35, 0.05)
        # NOTE: Coming at you: rings that grow and fade around the glove, and lines out of it.
        for k in range(3):
            phase = (t * 1.6 + k / 3) % 1.0
            r = int(size * (0.35 + 0.75 * phase))
            layer = pygame.Surface((2 * r + 8, 2 * r + 8), pygame.SRCALPHA)
            pygame.draw.circle(layer, color + (int(220 * (1 - phase)),), (r + 4, r + 4), r, max(3, width // 2))
            screen.blit(layer, (start[0] - r - 4, start[1] - r - 4))
        for a in range(0, 360, 45):
            u = (math.cos(math.radians(a)), math.sin(math.radians(a)))
            pygame.draw.line(screen, color, (start[0] + u[0] * size * 0.45, start[1] + u[1] * size * 0.45),
                             (start[0] + u[0] * size * 0.62, start[1] + u[1] * size * 0.62), max(3, width // 3))
    scale = (0.75 if punch == "straight" else 0.5) * size / 60
    image = pygame.transform.rotozoom(glove_art[side], 0, scale)
    screen.blit(image, image.get_rect(center=(int(start[0]), int(start[1]))))
    shadowed(screen, font, f"{side.upper()} {NAMES[punch]}", (int(cx), int(cy + size * 1.25)), color)


def health_bar(screen, x, y, w, h, value, color, right_to_left=False):
    pygame.draw.rect(screen, (0, 0, 0), (x - 2, y - 2, w + 4, h + 4), border_radius=4)
    pygame.draw.rect(screen, (90, 20, 20), (x, y, w, h), border_radius=3)
    filled = int(w * max(0.0, min(1.0, value)))
    if filled > 0:
        pygame.draw.rect(screen, color, (x + (w - filled if right_to_left else 0), y, filled, h), border_radius=3)


# ---------------------------------------------------------------- what the player did


class Motion:
    """Where each wrist is relative to the middle of the shoulders, in shoulder widths (frame pixels)."""

    def __init__(self, recent=0.6):
        self.reference = {"left": None, "right": None}
        self.now = {"left": None, "right": None}
        self.recent = recent
        self.history = {"left": collections.deque(), "right": collections.deque()}

    @staticmethod
    def relative(pose, side):
        if pose is None or pose[L_SHOULDER, 2] < SURE or pose[R_SHOULDER, 2] < SURE:
            return None
        w = L_WRIST if side == "left" else R_WRIST
        if pose[w, 2] < WRIST_SURE:
            return None
        mid = (pose[L_SHOULDER, :2] + pose[R_SHOULDER, :2]) / 2
        unit = max(np.hypot(*(pose[L_SHOULDER, :2] - pose[R_SHOULDER, :2])), 10.0)
        return (pose[w, :2] - mid) / unit

    def start(self, pose):
        for side in ("left", "right"):
            self.reference[side] = self.relative(pose, side)
            self.now[side] = self.reference[side]

    def observe(self, t, pose):
        for side in ("left", "right"):
            r = self.relative(pose, side)
            if r is None:
                continue
            if self.reference[side] is None:
                self.reference[side] = r
            self.now[side] = r
            h = self.history[side]
            h.append((t, r))
            while h and h[0][0] < t - self.recent:
                h.popleft()

    def lately(self, side):
        """How far the wrist is now from where it was farthest in the last `recent` seconds (a move within them)."""
        h = self.history[side]
        if not h:
            return 0.0
        now = h[-1][1]
        return max(float(np.hypot(*(now - r))) for _, r in h)

    def moved(self, side):
        """How far the wrist is now from where it was at the start, in shoulder widths."""
        if self.reference[side] is None or self.now[side] is None:
            return 0.0
        return float(np.hypot(*(self.now[side] - self.reference[side])))


def judge(p, classes, name, motion, side):
    """Taken ("model" or "motion"), "wrong" (the other hand), or None.

    A round has one kind of punch, so the kind is never in doubt: only the hand is, and whether a
    punch was thrown at all. The classifier counts with any punch of the hand (an uppercut of a
    kid it takes for a jab is still a punch of that hand).
    """
    other_side = "right" if side == "left" else "left"
    punch = name.rsplit("_", 1)[0]
    mine, theirs = motion.moved(side), motion.moved(other_side)
    q = sum(float(p[i]) for i, c in enumerate(classes) if c.endswith("_" + side)) if p is not None else 0.0
    q = min(q, 0.999)
    raised = q * BOOST / (q * BOOST + 1 - q)
    if raised >= 0.5 and mine >= MIN_MOTION and mine >= theirs:
        return "model"
    if mine >= MOTION_ONLY[punch] and mine >= MOTION_OTHER * theirs:
        return "motion"
    if theirs >= MOTION_ONLY[punch] and theirs >= MOTION_OTHER * mine:
        return "wrong"
    return None


# ---------------------------------------------------------------- the game


class Cue:
    def __init__(self, number, punch, side, onset, seconds):
        self.number, self.punch, self.side = number, punch, side
        self.name = f"{punch}_{side}"
        self.label = f"cue #{number}"
        self.onset = onset
        self.left = seconds  # seconds the sign still waits, frozen while the player is not seen
        self.seconds = seconds
        self.after_wrong = -1e9  # the time of the last wrong punch
        self.done_t = None  # the time it was taken or ran out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--player", default="player", help="a name for the files (no real names needed)")
    parser.add_argument("--camera", default="0", help="the number of the camera, or a video file")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--punches", default="hook,uppercut,straight", help="the punches of the rounds, one a round, in this order, separated by commas")
    parser.add_argument("--round", type=int, default=1, help="the round to start on")
    parser.add_argument("--frames", action="store_true", help="also save every camera picture (only with consent)")
    parser.add_argument("--debug", action="store_true", help="show what the classifier and the wrists say")
    parser.add_argument("--out", help="the folder of the recording")
    args = parser.parse_args()
    punches = [p.strip() for p in args.punches.split(",") if p.strip()]
    if not punches or any(p not in NAMES for p in punches):
        sys.exit(f"--punches takes some of {', '.join(NAMES)}.")

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"fight-game-{args.player}-{stamp}"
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
    pygame.display.set_caption("Throw the punch of the sign!")
    flags = pygame.SCALED | (pygame.FULLSCREEN if args.fullscreen else 0)
    screen = pygame.display.set_mode((bgr.shape[1], bgr.shape[0]), flags)
    sw, sh = screen.get_size()
    # NOTE: The camera picture is small, in a corner: there is nothing on it to reach for.
    inset_w = int(sw * 0.27)
    inset = View((bgr.shape[1], bgr.shape[0]), (inset_w, int(inset_w * bgr.shape[0] / bgr.shape[1])))
    inset_x, inset_y = sw - inset_w - 8, sh - inset.sh - 8
    big = pygame.font.Font(None, sh // 6)
    medium = pygame.font.Font(None, sh // 13)
    small = pygame.font.Font(None, sh // 26)
    sounds = load_sounds()
    glove_art = {"left": glove_image(LEFT_COLOR, thumb_right=True), "right": glove_image(RIGHT_COLOR, thumb_right=False)}
    # NOTE: The player's boxer stands on the left facing right, so its left glove is the front one.
    player = Fighter(1, PLAYER_BODY, (LEFT_COLOR, RIGHT_COLOR), SPRITES / "player")

    follower = vision.Follower()
    classifier = LiveClassifier()
    classes = classifier.classes
    motion = Motion()
    cue_time = FIRST_CUE
    sides = []

    def pick_side():
        """At random, but not more than MAX_RUN of the same hand in a row."""
        side = random.choice(("left", "right"))
        if len(sides) >= MAX_RUN and all(x == side for x in sides[-MAX_RUN:]):
            side = "right" if side == "left" else "left"
        sides.append(side)
        return side

    def kind_of(round_):
        return punches[(round_ - 1) % len(punches)]

    recording = open(out / f"{name}.jsonl", "w")
    poses_file = open(out / f"{name}.poses.jsonl", "w")

    def write(row):
        recording.write(json.dumps(row) + "\n")

    write({"kind": "info", "t": 0.0, "plan": "fight-game", "width": bgr.shape[1], "height": bgr.shape[0], "quick": False})
    index = 0
    phase, phase_t = "waiting", 0.0  # waiting, countdown, intro, play, ko, down
    seen_since = None
    round_ = max(1, args.round)
    opponent = None
    opponent_hits = player_hits = 0
    cue = None
    lates = 0
    flash_t = -1e9
    rest_label, rest_start, rest_punch = None, None, None
    rest_calm = False
    rests = 0
    next_cue_t = 0.0
    number = 0
    skips = []
    taken = {"model": 0, "motion": 0}
    signs = 0
    reactions = []
    combo = best_combo = 0
    bursts = []
    message = (None, 0.0)
    last_t = t
    last_pose_t = -1e9
    pose = None
    stopped = False

    def new_opponent():
        n, body, gloves = OPPONENTS[(round_ - 1) % len(OPPONENTS)]
        f = Fighter(-1, body, (gloves, gloves), SPRITES / "opponent")
        f.name = n
        return f

    def start_rest(t):
        nonlocal rest_label, rest_start, rest_punch, rest_calm, rests, next_cue_t
        rests += 1
        rest_label, rest_start, rest_punch, rest_calm = f"rest #{rests}", t, None, False
        next_cue_t = t + random.uniform(*REST)

    def take_hit(t, text):
        nonlocal combo, player_hits, message, flash_t
        combo = 0
        player_hits += 1
        player.act("hurt", t)
        opponent.act(random.choice(("straight", "hook", "uppercut")), t, random.choice(("left", "right")))
        message, flash_t = (text, t), t
        play(sounds, "medium")
        if player_hits >= PLAYER_HITS:
            player.act("ko", t + 0.2)
            opponent.act("win", t + PUNCH_SECONDS)

    def end_rest(t):
        nonlocal rest_label
        if rest_label is not None and rest_punch is not None:
            skips.append((rest_start, t, f"{rest_label}: the classifier saw {rest_punch} before the sign"))
        rest_label = None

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
            pose = follower.observe(rgb)
            seen = pose is not None and pose[L_SHOULDER, 2] >= SURE and pose[R_SHOULDER, 2] >= SURE
            p = None
            if pose is not None:
                last_pose_t = t
                p = classifier.probabilities(t, pose)
                motion.observe(t, pose)
            elif t - last_pose_t >= LOST_GRACE:
                classifier.reset()

            # ---- the game
            if phase == "waiting":
                seen_since = (seen_since or t) if seen else None
                if seen_since is not None and t - seen_since > 1.0:
                    phase, phase_t = "countdown", t + 3.0
            elif phase == "countdown" and t >= phase_t:
                opponent = new_opponent()
                phase, phase_t = "intro", t + INTRO
            elif phase == "intro" and t < phase_t:
                # NOTE: The boxer shows the punch of the round, left and right, slowly.
                shown = int((INTRO - (phase_t - t)) / DEMO_EVERY)
                if shown != getattr(player, "shown", None):
                    player.shown = shown
                    player.act(kind_of(round_), t, ("left", "right")[shown % 2])
            elif phase == "intro" and t >= phase_t:
                phase = "play"
                opponent_hits = player_hits = 0
                start_rest(t)
            elif phase in ("ko", "down") and t >= phase_t:
                if phase == "ko":
                    round_ += 1
                    opponent = new_opponent()
                phase, phase_t = "intro", t + INTRO
                player.act("idle", t)
                opponent.act("idle", t)

            if phase == "play":
                if cue is None and rest_label is not None:
                    # A punch in the pause: the player did not wait for the sign.
                    if p is not None and max(p[1:]) < REST_CALM:
                        rest_calm = True
                    if p is not None and rest_calm and rest_punch is None:
                        best = int(np.argmax(p[1:])) + 1
                        if p[best] >= REST_PUNCH_P and motion.lately(classes[best].rsplit("_", 1)[1]) >= MIN_MOTION:
                            rest_punch = classes[best]
                            message = ("Wait for the sign!", t)
                    if t >= next_cue_t and seen:
                        end_rest(t)
                        number += 1
                        signs += 1
                        # NOTE: One kind a round: only the hand changes.
                        cue = Cue(number, kind_of(round_), pick_side(), t, cue_time)
                        motion.start(pose)
                elif cue is not None and cue.done_t is None:
                    if seen or t - last_pose_t < LOST_GRACE:
                        cue.left -= dt
                    verdict = None
                    if t - cue.onset >= EARLIEST and p is not None:
                        verdict = judge(p, classes, cue.name, motion, cue.side)
                    if verdict in ("model", "motion"):
                        cue.done_t = t
                        taken[verdict] += 1
                        reactions.append(t - cue.onset)
                        cue_time = max(SHORTEST_CUE, cue_time * SOONER)
                        write({"kind": "hit", "t": t, "cue": cue.label, "punch": cue.name, "by": verdict, "reaction": round(t - cue.onset, 3),
                               "p": round(float(p[classes.index(cue.name)]), 3)})
                        write({"kind": "mark", "t": max(cue.onset, cue.after_wrong + WRONG_GAP, t - HIT_TO_CALL), "name": f"mark:{cue.name}", "label": cue.label})
                        player.act(cue.punch, t, cue.side)
                        opponent.act("hurt", t)
                        opponent_hits += 1
                        combo += 1
                        best_combo = max(best_combo, combo)
                        play(sounds, "heavy")
                        word = random.choice(("POW!", "BAM!", "WHAM!", "BOOM!")) if combo < 3 else f"{combo} COMBO!"
                        bursts.append(Burst(t, np.array([sw * 0.6, sh * 0.5]), word, GOLD, sh * 0.05))
                        if opponent_hits >= OPPONENT_HITS:
                            opponent.act("ko", t)
                            player.act("win", t + PUNCH_SECONDS)
                            message = ("K.O.!", t)
                    elif verdict == "wrong" and t - cue.after_wrong > 0.8:
                        cue.after_wrong = t
                        write({"kind": "wrong", "t": t, "cue": cue.label, "punch": cue.name})
                        message = (f"The {cue.side.upper()} hand!", t)
                        play(sounds, "medium")
                    elif cue.left <= 0:
                        cue.done_t = t
                        write({"kind": "late", "t": t, "cue": cue.label, "punch": cue.name})
                        lates += 1
                        cue_time = min(LONGEST_CUE, cue_time * LATER)
                        take_hit(t, "Too slow!")
                if cue is not None and cue.done_t is not None and t >= cue.done_t + STEP_AFTER:
                    cue = None
                    if opponent_hits >= OPPONENT_HITS:
                        phase, phase_t = "ko", t + 2.5
                    elif player_hits >= PLAYER_HITS:
                        phase, phase_t = "down", t + 3.0
                        message = ("Up again, same round!", t)
                    else:
                        start_rest(t)
                if phase != "play":
                    end_rest(t)

            if cue is not None:
                label, action = cue.label, cue.name
            elif phase == "play" and rest_label is not None:
                label, action = rest_label, ""
            else:
                label, action = "", ""
            row = {"kind": "frame", "t": t, "index": index, "label": label, "action": action}
            if p is not None:
                row["p"] = [round(float(v), 3) for v in p]
            write(row)
            if args.frames:
                cv2.imwrite(str(frames_dir / f"{index:05d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if pose is not None:
                poses_file.write(json.dumps({"t": t, "index": index, "pose": [round(float(v), 3) for v in pose.ravel()]}) + "\n")

            # ---- the screen
            for y in range(0, sh, 4):
                k = y / sh
                pygame.draw.rect(screen, (int(30 + 40 * k), int(25 + 20 * k), int(60 - 20 * k)), (0, y, sw, 4))
            ground = int(sh * 0.9)
            pygame.draw.rect(screen, (70, 50, 40), (0, ground, sw, sh - ground))
            for k in range(3):  # the ropes
                y = int(sh * (0.52 + 0.08 * k))
                pygame.draw.line(screen, (200, 60, 60), (0, y), (sw, y), 3)
            s = sh * 0.1
            player.draw(screen, sw * 0.3, ground, s, t)
            if opponent is not None:
                opponent.draw(screen, sw * 0.55, ground, s, t)

            if t - flash_t < 0.35:  # hit: a red flash
                layer = pygame.Surface((sw, sh), pygame.SRCALPHA)
                layer.fill((220, 30, 30, int(110 * (1 - (t - flash_t) / 0.35))))
                screen.blit(layer, (0, 0))

            # the camera, small, with the skeleton
            screen.blit(inset.surface(bgr), (inset_x, inset_y))
            pygame.draw.rect(screen, WHITE, (inset_x - 2, inset_y - 2, inset_w + 4, inset.sh + 4), 2)
            if pose is not None:
                for a, b in vision.BONES:
                    if pose[a, 2] >= SURE and pose[b, 2] >= SURE:
                        pa = inset.point(*pose[a, :2]) + (inset_x, inset_y)
                        pb = inset.point(*pose[b, :2]) + (inset_x, inset_y)
                        pygame.draw.line(screen, BONE, pa, pb, 2)
                for side, w in (("left", L_WRIST), ("right", R_WRIST)):
                    if pose[w, 2] >= WRIST_SURE:
                        pygame.draw.circle(screen, LEFT_COLOR if side == "left" else RIGHT_COLOR, inset.point(*pose[w, :2]) + (inset_x, inset_y), 5)

            if phase in ("intro", "play", "ko", "down"):
                bar_w = int(sw * 0.36)
                health_bar(screen, 12, 12, bar_w, 16, 1 - player_hits / PLAYER_HITS, (90, 200, 90))
                health_bar(screen, sw - 12 - bar_w, 12, bar_w, 16, 1 - opponent_hits / OPPONENT_HITS, (90, 200, 90), right_to_left=True)
                shadowed(screen, small, "YOU", (12 + 25, 42))
                if opponent is not None:
                    shadowed(screen, small, opponent.name, (sw - 12 - 60, 42))
                shadowed(screen, small, f"ROUND {round_}", (sw // 2, 20), GOLD)
                if combo >= 2:
                    shadowed(screen, small, f"{combo} in a row", (sw // 2, 44), GOLD)

            if cue is not None and cue.done_t is None:
                size = sh * 0.13
                centre = (sw * (0.38 if cue.side == "left" else 0.62), sh * 0.27)
                draw_sign(screen, centre, size, cue.punch, cue.side, glove_art, medium, t)
                left = max(0.0, cue.left / cue.seconds)
                bw = int(sw * 0.3)
                pygame.draw.rect(screen, (0, 0, 0), (sw // 2 - bw // 2 - 2, int(sh * 0.47) - 2, bw + 4, 12))
                pygame.draw.rect(screen, GOLD if left > 0.3 else (230, 80, 60), (sw // 2 - bw // 2, int(sh * 0.47), int(bw * left), 8))

            bursts = [b for b in bursts if b.draw(screen, medium, t)]

            if phase == "waiting":
                shadowed(screen, medium, "Step in front of the camera,", (sw // 2, sh // 6))
                shadowed(screen, medium, "the whole body in the picture", (sw // 2, sh // 6 + sh // 12))
            elif phase == "countdown":
                shadowed(screen, big, str(int(math.ceil(phase_t - t))), (sw // 2, sh // 3), GOLD)
                shadowed(screen, small, "Throw the punch of the sign. No sign: wait in your guard.", (sw // 2, sh // 3 + sh // 9))
            elif phase == "intro":
                kind = kind_of(round_)
                shadowed(screen, big, f"Round {round_}: {NAMES[kind]}S", (sw // 2, sh // 6), GOLD)
                shadowed(screen, small, f"against {opponent.name}", (sw // 2, sh // 6 + sh // 11))
                for side, x in (("left", 0.38), ("right", 0.62)):
                    draw_sign(screen, (sw * x, sh * 0.36), sh * 0.09, kind, side, glove_art, small, t)
            elif phase == "ko":
                shadowed(screen, big, "K.O.!", (sw // 2, sh // 4), GOLD)
            if phase == "play" and not seen and t - last_pose_t > LOST_GRACE:
                shadowed(screen, medium, "Come back into the picture!", (sw // 2, sh // 2))
            text, at = message
            if text and t - at < 1.5:
                shadowed(screen, small if len(text) > 24 else medium, text, (sw // 2, int(sh * 0.56)), GOLD)
            if args.debug:
                lines = []
                if p is not None and cue is not None:
                    q = min(0.999, sum(float(p[i]) for i, c in enumerate(classes) if c.endswith("_" + cue.side)))
                    lines.append(f"p {cue.side} {q:.2f} raised {q * BOOST / (q * BOOST + 1 - q):.2f}; time {cue_time:.2f} s")
                lines.append(f"moved L {motion.moved('left'):.2f} R {motion.moved('right'):.2f}")
                if p is not None:
                    best = int(np.argmax(p))
                    lines.append(f"top {classes[best]} {p[best]:.2f}")
                for i, line in enumerate(lines):
                    screen.blit(small.render(line, True, WHITE), (10, sh // 2 + 20 + i * 18))
            shadowed(screen, small, "Esc: stop", (70, sh - 18))
            pygame.display.flip()
    finally:
        end_rest(last_t)
        recording.close()
        poses_file.close()
        if skips:
            with open(out / f"{name}.skip.csv", "w") as f:
                f.write("# start,end,reason: the pauses in which the player punched before the sign (written by sign_game.py)\n")
                for a, b, reason in skips:
                    f.write(f"{a:.3f},{b:.3f},{reason.replace(',', ';')}\n")
        camera.release()
        pygame.quit()
    done = taken["model"] + taken["motion"]
    print(f"Round {round_}; {done} of {signs} signs punched ({taken['model']} by the classifier, {taken['motion']} by the motion alone)"
          + (f", in {np.median(reactions):.2f} s at the median" if reactions else "") + f", {lates} too late; the best combo {best_combo}; "
          f"{len(skips)} pauses skipped.")
    print(f"Recorded {index} frames into {out}/ ({name}.jsonl and {name}.poses.jsonl" + (f", the pictures in {name}.frames/)" if args.frames else ")"))


if __name__ == "__main__":
    main()
