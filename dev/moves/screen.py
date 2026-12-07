"""What the games of the kids (sign_game.py) draw and how they read the camera: the camera in a
thread of its own, the mirrored picture on the screen, a boxing glove, bursts and outlined text,
and the sounds of the punches.
"""

import math
import pathlib
import random
import threading
import time

import cv2
import numpy as np
import pygame

from camera import open_camera

ROOT = pathlib.Path(__file__).resolve().parents[2]
SOUNDS = ROOT / "public/sounds/punches"

NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 0, 5, 6, 7, 8, 9, 10
SURE = 0.3  # the score of a key point to trust it
WRIST_SURE = 0.1  # NOTE: A fist blurs in a fast punch, and the score of its wrist drops: trust it more.
LOST_GRACE = 0.6  # seconds the game goes on with the last pose when the player is lost

LEFT_COLOR = (226, 52, 52)
RIGHT_COLOR = (40, 110, 235)
GOLD = (245, 194, 66)
WHITE = (245, 245, 245)
BONE = (255, 220, 90)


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

