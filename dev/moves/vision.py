"""The pose pipeline of the game, in Python: the same as src/vision/ (rtmo.ts, rtmpose.ts,
pose.ts and the tracking of worker.ts), so that the poses of the recordings are the poses the
game sees.

RTMO finds the player (the biggest person, a little favoured in the middle) when nobody is
followed; RTMPose-t then follows them on every frame in the box of their last pose. The frame on
which RTMO found the player gives RTMO's pose.

    follower = Follower()            # loads the models from public/models/
    pose = follower.observe(rgb)     # [17, 3] (x, y, score in pixels of the frame), or None
"""

import pathlib

import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parents[2]
RTMO_MODEL = ROOT / "public/models/rtmo/rtmo_t_body7_416x416.onnx"
RTMPOSE_MODEL = ROOT / "public/models/rtmpose/rtmpose_t_body7_256x192.onnx"

KEYPOINT_COUNT = 17
NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR, LEFT_SHOULDER, RIGHT_SHOULDER = range(7)
HEAD = [NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR]

# The bones, to draw the skeleton.
BONES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]

RTMO_SIZE = 416
RTMO_PAD = 114.0
RTMPOSE_WIDTH = 192
RTMPOSE_HEIGHT = 256
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def session(path):
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


# ---------------------------------------------------------------- RTMO


def rtmo_preprocess(rgb, size=RTMO_SIZE):
    """The frame fitted into [1, 3, size, size] BGR, centred, padded with 114, bilinear (as rtmoPreprocess)."""
    height, width = rgb.shape[:2]
    scale = min(size / width, size / height)
    pad_x = (size - width * scale) * 0.5
    pad_y = (size - height * scale) * 0.5
    sy = (np.arange(size) + 0.5 - pad_y) / scale - 0.5
    sx = (np.arange(size) + 0.5 - pad_x) / scale - 0.5
    inside_y = (sy >= -0.5) & (sy <= height - 0.5)
    inside_x = (sx >= -0.5) & (sx <= width - 0.5)
    sy = sy.clip(0, height - 1)
    sx = sx.clip(0, width - 1)
    y0 = sy.astype(np.int64)
    x0 = sx.astype(np.int64)
    y1 = np.minimum(y0 + 1, height - 1)
    x1 = np.minimum(x0 + 1, width - 1)
    fy = (sy - y0)[:, None, None]
    fx = (sx - x0)[None, :, None]
    image = rgb.astype(np.float32)
    p0 = image[y0][:, x0] + (image[y0][:, x1] - image[y0][:, x0]) * fx
    p1 = image[y1][:, x0] + (image[y1][:, x1] - image[y1][:, x0]) * fx
    out = p0 + (p1 - p0) * fy
    out[~(inside_y[:, None] & inside_x[None, :])] = RTMO_PAD
    # NOTE: MMPose loads with OpenCV, so the model expects BGR.
    return out[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32), (scale, pad_x, pad_y)


def rtmo_decode(dets, keypoints, letterbox, person_threshold=0.3):
    """The persons as [n, 17, 3] in frame pixels (as rtmoDecode)."""
    scale, pad_x, pad_y = letterbox
    dets = dets.reshape(-1, 5)
    keypoints = keypoints.reshape(-1, KEYPOINT_COUNT, 3).astype(np.float64)
    keep = dets[:, 4] >= person_threshold
    out = keypoints[keep].copy()
    out[..., 0] = (out[..., 0] - pad_x) / scale
    out[..., 1] = (out[..., 1] - pad_y) / scale
    return out


def head_of(pose, threshold):
    head = pose[HEAD]
    ok = head[:, 2] >= threshold
    return None if not ok.any() else head[ok, :2].mean(axis=0)


def unit_of(pose, threshold):
    def distance(a, b):
        if pose[a, 2] < threshold or pose[b, 2] < threshold:
            return None
        d = float(np.hypot(*(pose[a, :2] - pose[b, :2])))
        return d if d > 1 else None

    shoulders = distance(LEFT_SHOULDER, RIGHT_SHOULDER)
    if shoulders is not None:
        return shoulders
    ears = distance(LEFT_EAR, RIGHT_EAR)
    if ears is not None:
        return ears * 2.2
    eyes = distance(LEFT_EYE, RIGHT_EYE)
    return eyes * 4.4 if eyes is not None else None


def pick_player(poses, threshold, frame_width):
    """The biggest (closest) person, a little penalized off the middle (as pickPlayer)."""
    best, best_score = None, -np.inf
    for pose in poses:
        head = head_of(pose, threshold)
        unit = unit_of(pose, threshold)
        if head is None or unit is None:
            continue
        score = unit * (1 - 0.5 * abs(head[0] - 0.5 * frame_width) / frame_width)
        if score > best_score:
            best, best_score = pose, score
    return best


# ---------------------------------------------------------------- RTMPose-t


def rtmpose_preprocess(rgb, cx, cy, w, h):
    """The box cut out into [1, 3, 256, 192] RGB, normalized; nearest pixels, black outside (as rtmposePreprocess)."""
    height, width = rgb.shape[:2]
    iy = np.trunc(cy - h / 2 + (np.arange(RTMPOSE_HEIGHT) + 0.5) * h / RTMPOSE_HEIGHT).astype(np.int64)
    ix = np.trunc(cx - w / 2 + (np.arange(RTMPOSE_WIDTH) + 0.5) * w / RTMPOSE_WIDTH).astype(np.int64)
    inside = ((iy >= 0) & (iy < height))[:, None] & ((ix >= 0) & (ix < width))[None, :]
    out = rgb[iy.clip(0, height - 1)][:, ix.clip(0, width - 1)].astype(np.float32)
    out[~inside] = 0
    out = (out - MEAN) / STD
    return out.transpose(2, 0, 1)[None].astype(np.float32)


class RtmPoseTracker:
    """Follows the player frame by frame in the box of their last pose (as RtmPoseTracker)."""

    track_threshold = 0.4
    seed_threshold = 0.3
    min_keypoints = 5

    def __init__(self, model=RTMPOSE_MODEL):
        self.session = session(model)
        self.box = None

    @property
    def tracking(self):
        return self.box is not None

    def seed(self, pose):
        return self._set_box(pose, self.seed_threshold)

    def lose(self):
        self.box = None

    def track(self, rgb):
        if self.box is None:
            return None
        cx, cy, w, h = self.box
        inputs = rtmpose_preprocess(rgb, cx, cy, w, h)
        simcc_x, simcc_y = self.session.run(None, {self.session.get_inputs()[0].name: inputs})
        simcc_x = simcc_x.reshape(KEYPOINT_COUNT, -1)
        simcc_y = simcc_y.reshape(KEYPOINT_COUNT, -1)
        bx = simcc_x.argmax(axis=1)
        by = simcc_y.argmax(axis=1)
        pose = np.empty((KEYPOINT_COUNT, 3))
        pose[:, 0] = cx - w / 2 + (bx / 2) * w / RTMPOSE_WIDTH
        pose[:, 1] = cy - h / 2 + (by / 2) * h / RTMPOSE_HEIGHT
        pose[:, 2] = np.minimum(simcc_x[np.arange(KEYPOINT_COUNT), bx], simcc_y[np.arange(KEYPOINT_COUNT), by])
        return pose if self._set_box(pose, self.track_threshold) else None

    def _set_box(self, pose, threshold):
        sure = pose[pose[:, 2] >= threshold]
        if len(sure) < self.min_keypoints:
            self.box = None
            return False
        x0, y0 = sure[:, 0].min(), sure[:, 1].min()
        x1, y1 = sure[:, 0].max(), sure[:, 1].max()
        w = (x1 - x0) * 1.25
        h = (y1 - y0) * 1.25
        if w * RTMPOSE_HEIGHT > h * RTMPOSE_WIDTH:
            h = w * RTMPOSE_HEIGHT / RTMPOSE_WIDTH
        else:
            w = h * RTMPOSE_WIDTH / RTMPOSE_HEIGHT
        self.box = ((x0 + x1) / 2, (y0 + y1) / 2, w, h)
        return True


class Follower:
    """RTMO finds the player, RTMPose-t follows them: the poses of the game (as worker.ts)."""

    def __init__(self, rtmo=RTMO_MODEL, rtmpose=RTMPOSE_MODEL):
        self.rtmo = session(rtmo)
        self.tracker = RtmPoseTracker(rtmpose)

    def find(self, rgb):
        inputs, letterbox = rtmo_preprocess(rgb)
        outputs = dict(zip([o.name for o in self.rtmo.get_outputs()], self.rtmo.run(None, {self.rtmo.get_inputs()[0].name: inputs})))
        return pick_player(rtmo_decode(outputs["dets"], outputs["keypoints"], letterbox), 0.5, rgb.shape[1])

    def observe(self, rgb):
        """The pose of the player in the RGB frame [h, w, 3] as [17, 3], or None."""
        if self.tracker.tracking:
            return self.tracker.track(rgb)
        pose = self.find(rgb)
        if pose is not None:
            self.tracker.seed(pose)
        return pose
