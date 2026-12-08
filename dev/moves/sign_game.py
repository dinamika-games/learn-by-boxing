"""Throw the punch of the sign: a game for the kids which records the moves for the move classifier.

    venv-ml/bin/python dev/moves/sign_game.py [--theme music|fight] [--player NAME] [--camera 0] [--fullscreen]
        [--punches hook,uppercut,straight] [--round 1] [--frames] [--debug] [--out DIR]

There is nothing to reach for: as in the quiz, the player sees a
sign of the punch to throw (an arrow of a hook, of an uppercut, a jab coming at you; red for the
left hand, blue for the right one, on the side of that hand) and throws it into the air. Between
the signs there is none, and the player waits in the guard. The hands come at random, and the
time for a sign adapts, so that about one sign in six comes too late.

The story around the signs is a theme; the signs, the judging and the recording are the same:

* music (the default): each punch strikes an instrument (a jab a drum, a hook a gong, an
  uppercut a bell) and plays the next note of a song; the song done, it is
  played back, and the next round has the next song. A musician facing the player makes the
  moves, as in a mirror. A late sign only goes "bonk". The sounds are made here (Synth).
* fight: the player's boxer lands the punch on the opponent, a knock-out opens the next round,
  and a late sign is a hit back.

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
  <name>.skip.csv, left out of the training;
* the rest (the start, the end of a round and the start of the next) is a step "break #<n>", all
  "none" too; where the classifier sees a punch in it (the tail of the last punch, a kid copying
  the move shown, dancing to the song), from where it left calm (every punch below REST_CALM) to
  where it is calm again, and BREAK_MARGIN more each side, goes into the skip.csv.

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
BREAK_MARGIN = 1.0  # seconds left out around a punch seen in a break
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


def draw_sign(screen, centre, size, punch, side, art, font, t, names=None):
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
    image = pygame.transform.rotozoom(art[side], 0, scale)
    screen.blit(image, image.get_rect(center=(int(start[0]), int(start[1]))))
    shadowed(screen, font, f"{side.upper()} {(names or NAMES)[punch]}", (int(cx), int(cy + size * 1.25)), color)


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


# ---------------------------------------------------------------- the themes
#
# The game (main) shows the signs, judges the punches and records; a theme tells the story around
# them: what is on the screen, what a punch in time and a late one do, when a round is won or lost.


class FightTheme:
    """A boxing match: the punches land on the opponent; a knock-out wins the round."""

    plan = "fight-game"
    caption = "Throw the punch of the sign!"
    names = NAMES
    rules = "Throw the punch of the sign. No sign: wait in your guard."
    late_text = "Too slow!"
    won_text = "K.O.!"
    lost_text = "Up again, same round!"
    won_seconds = 2.5
    lost_seconds = 3.0
    inset_corner = "bottom-right"

    def __init__(self, sw, sh, sounds):
        self.sw, self.sh, self.sounds = sw, sh, sounds
        # NOTE: The player's boxer stands on the left facing right, so its left glove is the front one.
        self.player = Fighter(1, PLAYER_BODY, (LEFT_COLOR, RIGHT_COLOR), SPRITES / "player")
        self.opponent = None
        self.opponent_hits = self.player_hits = 0
        self.bursts = []
        self.flash_t = -1e9
        self.sign_art = {"left": glove_image(LEFT_COLOR, thumb_right=True), "right": glove_image(RIGHT_COLOR, thumb_right=False)}

    def new_round(self, round_, kind, t, after):
        if after != "lost" or self.opponent is None:
            n, body, gloves = OPPONENTS[(round_ - 1) % len(OPPONENTS)]
            self.opponent = Fighter(-1, body, (gloves, gloves), SPRITES / "opponent")
            self.opponent.name = n
        self.opponent_hits = self.player_hits = 0
        self.player.act("idle", t)
        self.opponent.act("idle", t)

    def intro_lines(self, round_, kind):
        return f"Round {round_}: {self.names[kind]}S", f"against {self.opponent.name}"

    def demo(self, kind, side, t):
        self.player.act(kind, t, side)

    def landed(self, cue, t, combo):
        self.player.act(cue.punch, t, cue.side)
        self.opponent.act("hurt", t)
        self.opponent_hits += 1
        play(self.sounds, "heavy")
        word = random.choice(("POW!", "BAM!", "WHAM!", "BOOM!")) if combo < 3 else f"{combo} COMBO!"
        self.bursts.append(Burst(t, np.array([self.sw * 0.6, self.sh * 0.5]), word, GOLD, self.sh * 0.05))
        if self.opponent_hits >= OPPONENT_HITS:
            self.opponent.act("ko", t)
            self.player.act("win", t + PUNCH_SECONDS)
            return True
        return False

    def late(self, cue, t):
        self.player_hits += 1
        self.player.act("hurt", t)
        self.opponent.act(random.choice(("straight", "hook", "uppercut")), t, random.choice(("left", "right")))
        self.flash_t = t
        play(self.sounds, "medium")
        if self.player_hits >= PLAYER_HITS:
            self.player.act("ko", t + 0.2)
            self.opponent.act("win", t + PUNCH_SECONDS)
            return True
        return False

    def wrong(self, cue, t):
        play(self.sounds, "medium")

    def tick(self, t):
        pass

    def draw(self, screen, t, round_, combo, phase, fonts):
        sw, sh = self.sw, self.sh
        for y in range(0, sh, 4):
            k = y / sh
            pygame.draw.rect(screen, (int(30 + 40 * k), int(25 + 20 * k), int(60 - 20 * k)), (0, y, sw, 4))
        ground = int(sh * 0.9)
        pygame.draw.rect(screen, (70, 50, 40), (0, ground, sw, sh - ground))
        for k in range(3):  # the ropes
            y = int(sh * (0.52 + 0.08 * k))
            pygame.draw.line(screen, (200, 60, 60), (0, y), (sw, y), 3)
        s = sh * 0.1
        self.player.draw(screen, sw * 0.3, ground, s, t)
        if self.opponent is not None:
            self.opponent.draw(screen, sw * 0.55, ground, s, t)
        if t - self.flash_t < 0.35:  # hit: a red flash
            layer = pygame.Surface((sw, sh), pygame.SRCALPHA)
            layer.fill((220, 30, 30, int(110 * (1 - (t - self.flash_t) / 0.35))))
            screen.blit(layer, (0, 0))
        if phase in ("intro", "play", "won", "lost"):
            small = fonts["small"]
            bar_w = int(sw * 0.36)
            health_bar(screen, 12, 12, bar_w, 16, 1 - self.player_hits / PLAYER_HITS, (90, 200, 90))
            health_bar(screen, sw - 12 - bar_w, 12, bar_w, 16, 1 - self.opponent_hits / OPPONENT_HITS, (90, 200, 90), right_to_left=True)
            shadowed(screen, small, "YOU", (12 + 25, 42))
            if self.opponent is not None:
                shadowed(screen, small, self.opponent.name, (sw - 12 - 60, 42))
            shadowed(screen, small, f"ROUND {round_}", (sw // 2, 20), GOLD)
            if combo >= 2:
                shadowed(screen, small, f"{combo} in a row", (sw // 2, 44), GOLD)
        self.bursts = [b for b in self.bursts if b.draw(screen, fonts["medium"], t)]


# The tunes of the music, all old enough to be free: (title, MIDI notes, beats).
SONGS = [
    ("Twinkle, Twinkle, Little Star", [60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60], [1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 2]),
    ("Ode to Joy", [64, 64, 65, 67, 67, 65, 64, 62, 60, 60, 62, 64, 64, 62, 62], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1.5, 0.5, 2]),
    ("Frère Jacques", [60, 62, 64, 60, 60, 62, 64, 60, 64, 65, 67, 64, 65, 67], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 2]),
    ("Mary Had a Little Lamb", [64, 62, 60, 62, 64, 64, 64, 62, 62, 62, 64, 67, 67], [1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 1, 1, 2]),
    ("Jingle Bells", [64, 64, 64, 64, 64, 64, 64, 67, 60, 62, 64], [1, 1, 2, 1, 1, 2, 1, 1, 1.5, 0.5, 4]),
    ("Row, Row, Row Your Boat", [60, 60, 60, 62, 64, 64, 62, 64, 65, 67, 67, 65, 64, 62, 60], [1.5, 1.5, 1, 0.5, 1.5, 1, 0.5, 1, 0.5, 3, 1, 0.5, 1, 0.5, 3]),
    ("London Bridge Is Falling Down", [67, 69, 67, 65, 64, 65, 67, 62, 64, 65, 64, 65, 67], [1.5, 0.5, 1, 1, 1, 1, 2, 1, 1, 2, 1, 1, 2]),
    ("Old MacDonald Had a Farm", [67, 67, 67, 62, 64, 64, 62, 71, 71, 69, 69, 67], [1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 2]),
    ("Hot Cross Buns", [64, 62, 60, 64, 62, 60, 60, 60, 60, 60, 62, 62, 62, 62, 64, 62, 60], [1, 1, 2, 1, 1, 2, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1, 1, 2]),
    ("Yankee Doodle", [60, 60, 62, 64, 60, 64, 62, 55, 60, 60, 62, 64, 60, 59], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2]),
    ("Oh! Susanna", [60, 62, 64, 67, 67, 69, 67, 64, 60, 62, 64, 64, 62, 60, 62], [0.5, 0.5, 1, 1, 1.5, 0.5, 1, 1, 1.5, 0.5, 1, 1, 1, 1, 3]),
    ("When the Saints Go Marching In", [60, 64, 65, 67, 60, 64, 65, 67, 60, 64, 65, 67, 64, 60, 64, 62], [1, 1, 1, 4, 1, 1, 1, 4, 1, 1, 1, 2, 2, 2, 2, 4]),
    ("Brahms' Lullaby", [64, 64, 67, 64, 64, 67, 64, 67, 72, 71, 69, 69, 67], [0.5, 0.5, 2.5, 0.5, 0.5, 2.5, 0.5, 0.5, 1, 1.5, 0.5, 1, 2]),
    ("Au clair de la lune", [60, 60, 60, 62, 64, 62, 60, 64, 62, 62, 60], [1, 1, 1, 1, 2, 2, 1, 1, 1, 1, 4]),
    ("Amazing Grace", [55, 60, 64, 60, 64, 62, 60, 57, 55, 55, 60, 64, 60, 64, 62, 67], [1, 2, 0.5, 0.5, 2, 1, 2, 1, 2, 1, 2, 0.5, 0.5, 2, 1, 5]),
    ("Greensleeves", [69, 72, 74, 76, 77, 76, 74, 71, 67, 69, 71, 72, 69, 69, 68, 69, 71, 68, 64], [1, 2, 1, 1.5, 0.5, 1, 2, 1, 1.5, 0.5, 1, 2, 1, 1.5, 0.5, 1, 2, 1, 2]),
    ("Für Elise", [76, 75, 76, 75, 76, 71, 74, 72, 69, 60, 64, 69, 71, 64, 68, 71, 72], [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.5, 0.5, 0.5, 0.5, 1.5, 0.5, 0.5, 0.5, 1.5]),
    ("Eine kleine Nachtmusik", [67, 62, 67, 62, 67, 62, 67, 71, 74, 72, 69, 72, 69, 72, 69, 66, 69, 62], [2, 1, 2, 1, 1, 1, 1, 1, 4, 2, 1, 2, 1, 1, 1, 1, 1, 4]),
    ("Auld Lang Syne", [55, 60, 60, 60, 64, 62, 60, 62, 64, 62, 60, 60, 64, 67, 69], [1, 1.5, 0.5, 1, 1, 1.5, 0.5, 1, 0.5, 0.5, 1.5, 0.5, 1, 1, 3]),
    ("Deck the Halls", [67, 65, 64, 62, 60, 62, 64, 60, 62, 64, 65, 62, 64, 62, 60, 59, 60], [1.5, 0.5, 1, 1, 1, 1, 1, 1, 0.5, 0.5, 0.5, 0.5, 1.5, 0.5, 1, 1, 2]),
    ("We Wish You a Merry Christmas", [55, 60, 60, 62, 60, 59, 57, 57, 55, 55, 57, 62, 59, 60], [1, 1, 0.5, 0.5, 0.5, 0.5, 1, 1, 1, 0.5, 0.5, 1, 1, 2]),
    ("Joy to the World", [72, 71, 69, 67, 65, 64, 62, 60, 67, 69, 69, 71, 71, 72], [2, 1.5, 0.5, 3, 1, 2, 2, 3, 1, 3, 1, 3, 1, 4]),
    ("Itsy Bitsy Spider", [55, 60, 60, 60, 62, 64, 64, 64, 62, 60, 62, 64, 60], [0.5, 1, 0.5, 1, 0.5, 1.5, 1, 0.5, 1, 0.5, 1, 0.5, 1.5]),
    ("Bingo", [55, 60, 60, 55, 55, 57, 57, 55, 55, 60, 60, 62, 62, 64, 60], [1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1.5, 2.5]),
    ("La Cucaracha", [60, 60, 60, 65, 69, 60, 60, 60, 65, 69, 65, 65, 64, 64, 62, 62, 60], [0.5, 0.5, 0.5, 1.5, 1, 0.5, 0.5, 0.5, 1.5, 2, 1, 0.5, 0.5, 0.5, 0.5, 0.5, 2]),
]
assert all(len(melody) == len(beats) for _, melody, beats in SONGS)
BEAT = 0.36  # seconds a beat, when the finished song is played back
INSTRUMENTS = {"straight": "drum", "hook": "gong", "uppercut": "bell"}
MOVE_SECONDS = 0.45  # the musician's move


class Synth:
    """The sounds of the instruments, made here: a few decaying partials per note."""

    TIMBRES = {  # (octave shift, seconds, decay, partials (ratio, amplitude, decay factor), thump)
        "bell": (12, 1.4, 2.2, [(1, 1, 1), (2.0, 0.6, 1.3), (3.0, 0.35, 1.8), (4.16, 0.25, 2.5), (5.43, 0.12, 3)], 0.0),
        "gong": (0, 1.8, 1.3, [(1, 1, 1), (1.48, 0.35, 1.1), (2.0, 0.5, 1.2), (2.76, 0.4, 1.5), (3.9, 0.2, 2)], 0.3),
        "drum": (0, 0.8, 5.0, [(1, 1, 1), (3.93, 0.35, 2.5), (9.2, 0.08, 4)], 0.8),
    }

    def __init__(self):
        info = pygame.mixer.get_init()
        self.rate, self.channels = (info[0], info[2]) if info else (None, None)
        self.cache = {}

    def _sound(self, w):
        a = (w * 32767).astype(np.int16)
        if self.channels == 2:
            a = np.column_stack([a, a])
        return pygame.sndarray.make_sound(np.ascontiguousarray(a))

    def _wave(self, freq, seconds, decay, partials, thump, volume=0.45):
        tt = np.arange(int(self.rate * seconds)) / self.rate
        w = np.zeros_like(tt)
        for ratio, amp, k in partials:
            w += amp * np.sin(2 * np.pi * freq * ratio * tt) * np.exp(-tt * decay * k)
        if thump:
            # NOTE: A low thud whose pitch falls: the phase is the integral of the frequency.
            w += thump * np.sin(2 * np.pi * (55 * tt + 40 * (1 - np.exp(-tt * 30)) / 30)) * np.exp(-tt * 18)
        w *= np.minimum(1, tt / 0.004) * np.minimum(1, (seconds - tt) / 0.05)
        return w / max(1e-9, np.max(np.abs(w))) * volume

    def play(self, instrument, midi, volume=1.0):
        if self.rate is None:
            return
        key = (instrument, midi)
        if key not in self.cache:
            shift, seconds, decay, partials, thump = self.TIMBRES[instrument]
            freq = 440.0 * 2 ** ((midi + shift - 69) / 12)
            self.cache[key] = self._sound(self._wave(freq, seconds, decay, partials, thump))
        self.cache[key].set_volume(volume)
        self.cache[key].play()

    def bonk(self, volume=1.0):
        if self.rate is None:
            return
        if "bonk" not in self.cache:
            tt = np.arange(int(self.rate * 0.35)) / self.rate
            w = np.sign(np.sin(2 * np.pi * 300 * (1 - np.exp(-tt * 5)) / 5)) * 0.4 + np.sin(2 * np.pi * 300 * (1 - np.exp(-tt * 5)) / 5)
            w *= np.exp(-tt * 9) * np.minimum(1, tt / 0.004)
            self.cache["bonk"] = self._sound(w / np.max(np.abs(w)) * 0.35)
        self.cache["bonk"].set_volume(volume)
        self.cache["bonk"].play()


def smooth(f):
    return f * f * (3 - 2 * f)


def keyframes(points, f):
    """Where along the keyframes (f from 0 to 1, the keyframes evenly spaced) a point is."""
    n = len(points) - 1
    i = min(n - 1, int(f * n))
    g = smooth(f * n - i)
    a, b = np.array(points[i]), np.array(points[i + 1])
    return a + (b - a) * g


class Musician:
    """A musician facing the player, as in a mirror (its left hand on the left), who makes the moves."""

    def __init__(self):
        self.move, self.side, self.t0 = None, "left", -1e9
        self.oops_t = -1e9

    def act(self, move, side, t):
        self.move, self.side, self.t0 = move, side, t

    def oops(self, t):
        self.oops_t = t

    def hand(self, side, t):
        """Where the hand is (units: the feet at 0, up negative) and how big (it grows when it comes at you)."""
        sg = -1 if side == "left" else 1
        guard = (sg * 0.28, -2.72)
        f = (t - self.t0) / MOVE_SECONDS
        if self.move is None or side != self.side or not 0 <= f < 1:
            return np.array(guard), 1.0
        if self.move == "straight":
            g = math.sin(math.pi * f)
            return np.array(guard) + (np.array((sg * 0.1, -2.7)) - guard) * g, 1.0 + 0.9 * g
        if self.move == "hook":
            return keyframes([guard, (sg * 0.95, -2.62), (-sg * 0.18, -2.82), guard], f), 1.0
        return keyframes([guard, (sg * 0.34, -1.95), (sg * 0.2, -3.18), guard], f), 1.0

    def draw(self, screen, x, ground, s, t):
        wobble = 0.12 * math.exp(-(t - self.oops_t) * 4) * math.sin((t - self.oops_t) * 25) if t - self.oops_t < 1.5 else 0.0
        bob = 0.04 * math.sin(t * 4)

        def at(px, py):
            if py < -1.3:
                px += wobble * (-py - 1.3)
                py += bob
            return int(x + px * s), int(ground + py * s)

        skin, shirt, pants = (245, 205, 170), (90, 170, 120), (60, 70, 110)
        dark = (40, 40, 50)
        w = max(3, int(0.2 * s))
        for sx in (-1, 1):  # the legs
            pygame.draw.line(screen, pants, at(sx * 0.18, -1.3), at(sx * 0.3, 0.0), w + 2)
            pygame.draw.ellipse(screen, dark, (*at(sx * 0.3 - 0.16, -0.08), int(0.32 * s), int(0.14 * s)))
        torso = pygame.Rect(0, 0, int(0.9 * s), int(1.35 * s))
        torso.center = at(0.0, -1.95)
        pygame.draw.ellipse(screen, shirt, torso)
        head = at(0.0, -3.1)
        r = int(0.42 * s)
        pygame.draw.circle(screen, skin, head, r)
        pygame.draw.circle(screen, (120, 80, 50), (head[0], head[1] - r // 3), r, draw_top_left=True, draw_top_right=True)
        for ex in (-1, 1):
            pygame.draw.circle(screen, dark, (head[0] + int(ex * 0.15 * s), head[1] - int(0.02 * s)), max(2, int(0.05 * s)))
        if t - self.oops_t < 1.0:
            pygame.draw.circle(screen, dark, (head[0], head[1] + int(0.17 * s)), max(2, int(0.07 * s)), 2)
        else:
            pygame.draw.arc(screen, dark, (head[0] - int(0.15 * s), head[1], int(0.3 * s), int(0.22 * s)), math.pi * 1.1, math.pi * 1.9, 2)
        for side in ("left", "right"):
            sg = -1 if side == "left" else 1
            shoulder = np.array((sg * 0.42, -2.5))
            hand, grow = self.hand(side, t)
            elbow = (shoulder + hand) / 2 + np.array((sg * 0.2, 0.28))
            pygame.draw.line(screen, shirt, at(*shoulder), at(*elbow), w)
            pygame.draw.line(screen, skin, at(*elbow), at(*hand), w)
            color = LEFT_COLOR if side == "left" else RIGHT_COLOR
            hr = int(0.2 * s * grow)
            pygame.draw.circle(screen, tuple(int(v * 0.6) for v in color), at(*hand), hr + 2)
            pygame.draw.circle(screen, color, at(*hand), hr)


def mallet_image(color, size=120):
    """A mallet: a stick with a ball, as the sign of the music."""
    surface = pygame.Surface((size, size), pygame.SRCALPHA)
    cx = size // 2
    pygame.draw.line(surface, (120, 80, 40), (cx, size - 8), (cx, 40), 10)
    pygame.draw.circle(surface, tuple(int(v * 0.6) for v in color), (cx, 34), 26)
    pygame.draw.circle(surface, color, (cx, 34), 23)
    pygame.draw.circle(surface, (255, 255, 255), (cx - 8, 26), 7)
    return surface


def draw_note(screen, x, y, size, color, alpha=255):
    """A quaver."""
    layer = pygame.Surface((int(size * 1.6), int(size * 2.4)), pygame.SRCALPHA)
    c = color + (alpha,)
    pygame.draw.ellipse(layer, c, (0, int(size * 1.6), int(size * 0.9), int(size * 0.65)))
    pygame.draw.line(layer, c, (int(size * 0.82), int(size * 1.9)), (int(size * 0.82), int(size * 0.15)), max(2, int(size * 0.14)))
    pygame.draw.line(layer, c, (int(size * 0.82), int(size * 0.15)), (int(size * 1.4), int(size * 0.75)), max(2, int(size * 0.14)))
    screen.blit(layer, (int(x - size * 0.5), int(y - size * 1.9)))


def draw_instrument(screen, kind, cx, cy, size, trim, age):
    """A drum, a gong or a bell, shaking for a while after it was struck `age` seconds ago."""
    ring = math.exp(-age * 5) if age >= 0 else 0.0
    if kind == "drum":
        squash = 0.12 * ring * abs(math.sin(age * 30))
        body = pygame.Rect(int(cx - 0.65 * size), int(cy - 0.2 * size), int(1.3 * size), int(0.95 * size))
        pygame.draw.rect(screen, (200, 60, 50), body)
        for k in range(6):  # the cords
            x0 = body.left + k * body.width / 6
            pygame.draw.line(screen, (240, 230, 200), (x0, body.top + 6), (x0 + body.width / 12, body.bottom - 6), 2)
            pygame.draw.line(screen, (240, 230, 200), (x0 + body.width / 12, body.bottom - 6), (x0 + body.width / 6, body.top + 6), 2)
        pygame.draw.rect(screen, trim, (body.left, body.top, body.width, int(0.12 * size)))
        pygame.draw.rect(screen, trim, (body.left, body.bottom - int(0.12 * size), body.width, int(0.12 * size)))
        top = pygame.Rect(0, 0, int(1.3 * size), int(0.38 * size * (1 - squash)))
        top.center = (int(cx), int(cy - 0.2 * size))
        pygame.draw.ellipse(screen, (245, 240, 225), top)
        pygame.draw.ellipse(screen, trim, top, 3)
        if ring > 0.05:
            for k in range(2):
                rr = pygame.Rect(0, 0, int(top.width * (1 + age * 2 + k * 0.3)), int(top.height * (1 + age * 2 + k * 0.3)))
                rr.center = top.center
                pygame.draw.ellipse(screen, (255, 255, 255), rr, 2)
    elif kind == "gong":
        dx = 0.08 * size * ring * math.sin(age * 30)
        post = (110, 70, 40)
        for sx in (-1, 1):
            pygame.draw.rect(screen, post, (int(cx + sx * 0.9 * size - 0.07 * size), int(cy - 1.0 * size), int(0.14 * size), int(1.95 * size)))
        pygame.draw.rect(screen, post, (int(cx - 1.0 * size), int(cy - 1.05 * size), int(2.0 * size), int(0.16 * size)))
        for sx in (-1, 1):
            pygame.draw.line(screen, trim, (int(cx + sx * 0.3 * size), int(cy - 0.9 * size)), (int(cx + dx + sx * 0.25 * size), int(cy - 0.6 * size)), 3)
        centre = (int(cx + dx), int(cy))
        r = int(0.68 * size)
        pygame.draw.circle(screen, (150, 110, 30), centre, r + 3)
        pygame.draw.circle(screen, (225, 180, 60), centre, r)
        for k in (0.75, 0.5, 0.25):
            pygame.draw.circle(screen, (195, 150, 45), centre, int(r * k), 2)
        pygame.draw.circle(screen, (250, 220, 120), centre, int(r * 0.18))
        if ring > 0.05:
            for k in range(3):
                pygame.draw.circle(screen, (255, 230, 150), centre, int(r * (1.05 + age * 1.5 + k * 0.15)), 2)
    else:
        angle = 18 * ring * math.sin(age * 12)
        pygame.draw.rect(screen, (110, 70, 40), (int(cx - 0.7 * size), int(cy - 1.05 * size), int(1.4 * size), int(0.14 * size)))
        bell = pygame.Surface((int(1.6 * size), int(1.6 * size)), pygame.SRCALPHA)
        b = bell.get_width() / 2
        profile = [(-0.12, 0.05), (-0.28, 0.2), (-0.32, 0.55), (-0.5, 0.95), (0.5, 0.95), (0.32, 0.55), (0.28, 0.2), (0.12, 0.05)]
        pts = [(b + x * size, y * size) for x, y in profile]
        pygame.draw.polygon(bell, (200, 160, 40), pts)
        pygame.draw.polygon(bell, (150, 110, 30), pts, 3)
        pygame.draw.circle(bell, (150, 110, 30), (int(b), int(0.98 * size)), int(0.1 * size))
        pygame.draw.line(bell, trim, (b - 0.3 * size, 0.62 * size), (b + 0.3 * size, 0.62 * size), 5)
        bell = pygame.transform.rotate(bell, angle)
        screen.blit(bell, bell.get_rect(center=(int(cx), int(cy - 0.92 * size + 0.8 * size))))
        if ring > 0.05:
            for k in range(2):
                a0 = math.radians(200 + k * 30)
                for sx in (-1, 1):
                    rr = int(size * (0.9 + age * 2))
                    pygame.draw.arc(screen, (255, 235, 160), (int(cx - rr), int(cy - rr), 2 * rr, 2 * rr), a0 if sx < 0 else math.pi - a0 - 0.4, (a0 if sx < 0 else math.pi - a0 - 0.4) + 0.4, 2)


class MusicTheme:
    """A band: each move strikes an instrument and plays the next note of a song; the song done wins the round."""

    plan = "music-game"
    caption = "Play the music!"
    names = NAMES  # NOTE: The names of boxing, as in the quiz.
    rules = "Throw the punch of the sign. No sign: wait, hands up at your chin."
    late_text = "Oops, too late!"
    won_text = "Bravo!"
    lost_text = ""
    won_seconds = 3.0
    lost_seconds = 0.0
    inset_corner = "top-left"

    def __init__(self, sw, sh, sounds):
        self.sw, self.sh = sw, sh
        self.synth = Synth()
        self.musician = Musician()
        self.sign_art = {"left": mallet_image(LEFT_COLOR), "right": mallet_image(RIGHT_COLOR)}
        self.kind = "hook"
        self.title, self.melody, self.beats = SONGS[0]
        self.played = 0
        self.struck = {"left": -1e9, "right": -1e9}
        self.notes = []  # (t, x, y, colour) of the notes flying up
        self.playback = []  # (t, midi) of the song played back, still to play
        self.spot = 0.0

    def new_round(self, round_, kind, t, after):
        self.kind = kind
        self.title, self.melody, self.beats = SONGS[(round_ - 1) % len(SONGS)]
        self.played = 0
        self.playback = []

    def intro_lines(self, round_, kind):
        return f"Song {round_}: {self.names[kind]}", f"“{self.title}” on the {INSTRUMENTS[kind]}s"

    def where(self, side):
        return (self.sw * (0.17 if side == "left" else 0.83), self.sh * 0.72)

    def strike(self, side, t, midi, volume=1.0):
        self.synth.play(INSTRUMENTS[self.kind], midi, volume)
        self.struck[side] = t
        x, y = self.where(side)
        self.notes.append((t, x + random.uniform(-15, 15), y - self.sh * 0.12, LEFT_COLOR if side == "left" else RIGHT_COLOR))

    def demo(self, kind, side, t):
        self.musician.act(kind, side, t)
        self.strike(side, t + MOVE_SECONDS * 0.5, self.melody[0], 0.6)

    def landed(self, cue, t, combo):
        midi = self.melody[self.played]
        self.played += 1
        self.musician.act(cue.punch, cue.side, t)
        self.strike(cue.side, t, midi)
        if self.played >= len(self.melody):
            # NOTE: The whole song, played back, while the musician dances.
            at = t + 0.8
            for m, b in zip(self.melody, self.beats):
                self.playback.append((at, m))
                at += b * BEAT
            self.won_seconds = at - t + 1.0
            return True
        return False

    def late(self, cue, t):
        self.synth.bonk()
        self.musician.oops(t)
        return False

    def wrong(self, cue, t):
        self.synth.bonk(0.5)

    def tick(self, t):
        while self.playback and self.playback[0][0] <= t:
            _, midi = self.playback.pop(0)
            side = random.choice(("left", "right"))
            self.musician.act(self.kind, side, t - MOVE_SECONDS * 0.5)
            self.strike(side, t, midi)

    def draw(self, screen, t, round_, combo, phase, fonts):
        sw, sh = self.sw, self.sh
        for y in range(0, sh, 4):  # the hall
            k = y / sh
            pygame.draw.rect(screen, (int(35 + 25 * k), int(20 + 15 * k), int(60 + 30 * k)), (0, y, sw, 4))
        floor = int(sh * 0.88)
        pygame.draw.rect(screen, (150, 95, 55), (0, floor, sw, sh - floor))
        for k in range(8):
            pygame.draw.line(screen, (125, 78, 45), (0, floor + k * (sh - floor) // 8), (sw, floor + k * (sh - floor) // 8), 1)
        lights = pygame.Surface((sw, sh), pygame.SRCALPHA)  # the spotlights
        for k, x in enumerate((0.2, 0.5, 0.8)):
            sway = math.sin(t * 0.7 + k * 2) * sw * 0.05
            color = ((255, 120, 120, 28), (255, 240, 180, 32), (120, 160, 255, 28))[k]
            pygame.draw.polygon(lights, color, [(sw * x - 10, 0), (sw * x + 10, 0), (sw * x + sway + sw * 0.13, floor), (sw * x + sway - sw * 0.13, floor)])
        screen.blit(lights, (0, 0))
        for side in ("left", "right"):
            x, y = self.where(side)
            draw_instrument(screen, INSTRUMENTS[self.kind], x, y, sh * 0.13, LEFT_COLOR if side == "left" else RIGHT_COLOR, t - self.struck[side])
        self.musician.draw(screen, sw * 0.5, sh * 0.96, sh * 0.115, t)
        kept = []
        for t0, x, y, color in self.notes:
            age = t - t0
            if age < 0 or age > 1.2:
                if age < 0:
                    kept.append((t0, x, y, color))
                continue
            kept.append((t0, x, y, color))
            draw_note(screen, x + 12 * math.sin(age * 8), y - age * sh * 0.2, sh * 0.035, color, int(255 * (1 - age / 1.2)))
        self.notes = kept
        if phase in ("intro", "play", "won"):
            small = fonts["small"]
            shadowed(screen, small, f"SONG {round_}: {self.title}", (sw // 2, 18), GOLD)
            n = len(self.melody)
            gap = min(26, int(sw * 0.5 / n))
            x0 = sw // 2 - gap * (n - 1) // 2
            for i in range(n):
                done = i < self.played
                pygame.draw.circle(screen, (0, 0, 0), (x0 + i * gap, 42), gap // 3 + 2)
                pygame.draw.circle(screen, GOLD if done else (90, 80, 110), (x0 + i * gap, 42), gap // 3)
            if combo >= 2:
                shadowed(screen, small, f"{combo} in a row", (sw // 2, 64), GOLD)


THEMES = {"music": MusicTheme, "fight": FightTheme}


# ---------------------------------------------------------------- the game


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--theme", default="music", choices=sorted(THEMES), help="music: play songs on instruments; fight: box an opponent")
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
    name = f"{THEMES[args.theme].plan}-{args.player}-{stamp}"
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
    flags = pygame.SCALED | (pygame.FULLSCREEN if args.fullscreen else 0)
    screen = pygame.display.set_mode((bgr.shape[1], bgr.shape[0]), flags)
    sw, sh = screen.get_size()
    sounds = load_sounds()
    theme = THEMES[args.theme](sw, sh, sounds)
    pygame.display.set_caption(theme.caption)
    # NOTE: The camera picture is small, in a corner: there is nothing on it to reach for.
    inset_w = int(sw * (0.27 if theme.inset_corner == "bottom-right" else 0.2))
    inset = View((bgr.shape[1], bgr.shape[0]), (inset_w, int(inset_w * bgr.shape[0] / bgr.shape[1])))
    inset_x, inset_y = (sw - inset_w - 8, sh - inset.sh - 8) if theme.inset_corner == "bottom-right" else (8, 8)
    fonts = {"big": pygame.font.Font(None, sh // 6), "medium": pygame.font.Font(None, sh // 13), "small": pygame.font.Font(None, sh // 26)}
    big, medium, small = fonts["big"], fonts["medium"], fonts["small"]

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

    write({"kind": "info", "t": 0.0, "plan": theme.plan, "width": bgr.shape[1], "height": bgr.shape[0], "quick": False})
    index = 0
    phase, phase_t = "waiting", 0.0  # waiting, countdown, intro, play, won, lost
    seen_since = None
    round_ = max(1, args.round)
    cue = None
    round_over = None  # "won" or "lost", once the sign which ends the round is done
    lates = 0
    rest_label, rest_start, rest_punch = None, None, None
    rest_calm = False
    rests = 0
    break_label, breaks = None, 0
    hot_since, hot_punch = None, None  # in a break: since when the classifier sees a move, and the punch it saw
    next_cue_t = 0.0
    number = 0
    skips = []
    taken = {"model": 0, "motion": 0}
    signs = 0
    reactions = []
    combo = best_combo = 0
    message = (None, 0.0)
    last_t = t
    last_pose_t = -1e9
    demo_shown = None
    pose = None
    stopped = False

    def start_rest(t):
        nonlocal rest_label, rest_start, rest_punch, rest_calm, rests, next_cue_t
        rests += 1
        rest_label, rest_start, rest_punch, rest_calm = f"rest #{rests}", t, None, False
        next_cue_t = t + random.uniform(*REST)

    def end_break(t):
        nonlocal break_label, hot_since, hot_punch
        if hot_since is not None and hot_punch is not None:
            skips.append((hot_since - BREAK_MARGIN, t + BREAK_MARGIN, f"{break_label}: the classifier saw {hot_punch}"))
        break_label, hot_since, hot_punch = None, None, None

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
                theme.new_round(round_, kind_of(round_), t, None)
                phase, phase_t, demo_shown = "intro", t + INTRO, None
            elif phase == "intro" and t < phase_t:
                # NOTE: The move of the round, shown left and right, slowly.
                shown = int((INTRO - (phase_t - t)) / DEMO_EVERY)
                if shown != demo_shown:
                    demo_shown = shown
                    theme.demo(kind_of(round_), ("left", "right")[shown % 2], t)
            elif phase == "intro" and t >= phase_t:
                phase = "play"
                start_rest(t)
            elif phase in ("won", "lost") and t >= phase_t:
                if phase == "won":
                    round_ += 1
                theme.new_round(round_, kind_of(round_), t, phase)
                phase, phase_t, demo_shown = "intro", t + INTRO, None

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
                        combo += 1
                        best_combo = max(best_combo, combo)
                        if theme.landed(cue, t, combo):
                            round_over = "won"
                            message = (theme.won_text, t)
                    elif verdict == "wrong" and t - cue.after_wrong > 0.8:
                        cue.after_wrong = t
                        write({"kind": "wrong", "t": t, "cue": cue.label, "punch": cue.name})
                        message = (f"The {cue.side.upper()} hand!", t)
                        theme.wrong(cue, t)
                    elif cue.left <= 0:
                        cue.done_t = t
                        write({"kind": "late", "t": t, "cue": cue.label, "punch": cue.name})
                        lates += 1
                        combo = 0
                        cue_time = min(LONGEST_CUE, cue_time * LATER)
                        message = (theme.late_text, t)
                        if theme.late(cue, t):
                            round_over = "lost"
                if cue is not None and cue.done_t is not None and t >= cue.done_t + STEP_AFTER:
                    cue = None
                    if round_over == "won":
                        phase, phase_t = "won", t + theme.won_seconds
                    elif round_over == "lost":
                        phase, phase_t = "lost", t + theme.lost_seconds
                        message = (theme.lost_text, t)
                    else:
                        start_rest(t)
                    round_over = None
                if phase != "play":
                    end_rest(t)
            theme.tick(t)
            if phase != "play":
                if break_label is None:
                    breaks += 1
                    break_label = f"break #{breaks}"
                if p is not None:
                    top = int(np.argmax(p[1:])) + 1
                    if p[top] < REST_CALM:
                        if hot_since is not None and hot_punch is not None:
                            skips.append((hot_since - BREAK_MARGIN, t + BREAK_MARGIN, f"{break_label}: the classifier saw {hot_punch}"))
                        hot_since, hot_punch = None, None
                    else:
                        hot_since = t if hot_since is None else hot_since
                        if p[top] >= REST_PUNCH_P and hot_punch is None:
                            hot_punch = classes[top]
            elif break_label is not None:
                end_break(t)

            if cue is not None:
                label, action = cue.label, cue.name
            elif phase == "play" and rest_label is not None:
                label, action = rest_label, ""
            elif break_label is not None:
                label, action = break_label, ""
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
            theme.draw(screen, t, round_, combo, phase, fonts)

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

            if cue is not None and cue.done_t is None:
                size = sh * 0.13
                centre = (sw * (0.38 if cue.side == "left" else 0.62), sh * 0.27)
                draw_sign(screen, centre, size, cue.punch, cue.side, theme.sign_art, medium, t, theme.names)
                left = max(0.0, cue.left / cue.seconds)
                bw = int(sw * 0.3)
                pygame.draw.rect(screen, (0, 0, 0), (sw // 2 - bw // 2 - 2, int(sh * 0.47) - 2, bw + 4, 12))
                pygame.draw.rect(screen, GOLD if left > 0.3 else (230, 80, 60), (sw // 2 - bw // 2, int(sh * 0.47), int(bw * left), 8))

            if phase == "waiting":
                shadowed(screen, medium, "Step in front of the camera,", (sw // 2, sh // 6))
                shadowed(screen, medium, "the whole body in the picture", (sw // 2, sh // 6 + sh // 12))
            elif phase == "countdown":
                shadowed(screen, big, str(int(math.ceil(phase_t - t))), (sw // 2, sh // 3), GOLD)
                shadowed(screen, small, theme.rules, (sw // 2, sh // 3 + sh // 9))
            elif phase == "intro":
                kind = kind_of(round_)
                title, subtitle = theme.intro_lines(round_, kind)
                shadowed(screen, medium if len(title) > 14 else big, title, (sw // 2, sh // 6), GOLD)
                shadowed(screen, small, subtitle, (sw // 2, sh // 6 + sh // 11))
                for side, x in (("left", 0.38), ("right", 0.62)):
                    draw_sign(screen, (sw * x, sh * 0.36), sh * 0.09, kind, side, theme.sign_art, small, t, theme.names)
            elif phase == "won":
                shadowed(screen, big, theme.won_text, (sw // 2, sh // 4), GOLD)
            if phase == "play" and not seen and t - last_pose_t > LOST_GRACE:
                shadowed(screen, medium, "Come back into the picture!", (sw // 2, sh // 2))
            text, at = message
            if text and t - at < 1.5 and phase != "won":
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
            shadowed(screen, small, "Esc: stop", (sw - 70 if theme.inset_corner == "top-left" else 70, sh - 18))
            pygame.display.flip()
    finally:
        end_rest(last_t)
        end_break(last_t)
        recording.close()
        poses_file.close()
        if skips:
            with open(out / f"{name}.skip.csv", "w") as f:
                f.write("# start,end,reason: the pauses and breaks in which the classifier saw a punch (written by sign_game.py)\n")
                for a, b, reason in skips:
                    f.write(f"{a:.3f},{b:.3f},{reason.replace(',', ';')}\n")
        camera.release()
        pygame.quit()
    done = taken["model"] + taken["motion"]
    print(f"Round {round_}; {done} of {signs} signs punched ({taken['model']} by the classifier, {taken['motion']} by the motion alone)"
          + (f", in {np.median(reactions):.2f} s at the median" if reactions else "") + f", {lates} too late; the best combo {best_combo}; "
          f"{len(skips)} spans skipped (pauses and breaks with a punch).")
    print(f"Recorded {index} frames into {out}/ ({name}.jsonl and {name}.poses.jsonl" + (f", the pictures in {name}.frames/)" if args.frames else ")"))


if __name__ == "__main__":
    main()
