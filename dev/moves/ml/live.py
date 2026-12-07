"""The move classifier of the game run live on a stream of poses, to show what it makes of them
(see record.py). Not the decision of the game (src/vision/moveClassifier.ts), only a quick look:
the class of the most probability, when it rises over 0.5, at most once in half a second.
"""

import json
import pathlib

import numpy as np
import xgboost as xgb

import moves_ml as M

MODEL = pathlib.Path(__file__).resolve().parents[3] / "public/models/moves"
HISTORY = M.SCALE_HISTORY + 0.5


class LiveClassifier:
    def __init__(self, model_dir=MODEL):
        description = json.loads((pathlib.Path(model_dir) / "moves.json").read_text())
        self.classes = description["classes"]
        self.spec = description.get("features") or {"kind": "positions", "positions": description["offsets"]}
        self.booster = xgb.Booster()
        self.booster.load_model(str(pathlib.Path(model_dir) / description["model"]))
        # NOTE: One thread, without a DMatrix: a single row is then about a millisecond, not 30.
        self.booster.set_param({"nthread": 1})
        self.reset()

    def reset(self):
        self.times = []
        self.poses = []
        self.fired = -1e9
        self.high = False

    def probabilities(self, t, pose):
        """Take the pose [17, 3] at the time t; give the probability of every class (self.classes), or
        None while too little has been seen."""
        self.times.append(t)
        self.poses.append(np.asarray(pose, dtype=np.float64))
        while self.times[0] < t - HISTORY:
            self.times.pop(0)
            self.poses.pop(0)
        if len(self.times) < 2 or t - self.times[0] < self.spec["positions"][-1]:
            return None
        x = M.move_features(np.array(self.times), np.array(self.poses), self.spec, rows=[len(self.times) - 1])
        return self.booster.inplace_predict(x)[0]

    def observe(self, t, pose):
        """Take the pose [17, 3] at the time t; give the name of a move which fires now, or None."""
        p = self.probabilities(t, pose)
        if p is None:
            return None
        best = int(np.argmax(p))
        high = best != 0 and p[best] >= 0.5
        fire = high and not self.high and t - self.fired >= 0.5
        self.high = high
        if fire:
            self.fired = t
            return f"{self.classes[best]} {p[best]:.0%}"
        return None
