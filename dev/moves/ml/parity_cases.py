"""Recompute the features of the parity test of the move features with the Python of the training.

python parity_cases.py [<cases.json>]

The cases (by default test/data/move_features_cases.json) hold a synthetic
pose stream at an uneven frame rate ("t", "poses", the "spec" of the features) and its
"features" frame by frame; test/moveFeatures.test.ts checks that the game
(src/vision/moveFeatures.ts) computes the same. Run this after changing the features
(moves_ml.move_features, FEATURE_SPEC) to rewrite the "features" of the stream.
"""

import json
import pathlib
import sys

import numpy as np

import moves_ml as M

DEFAULT = pathlib.Path(__file__).parents[3] / "test/data/move_features_cases.json"


def main():
    path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    cases = json.loads(path.read_text())
    t = np.array(cases["t"])
    k = np.array(cases["poses"], dtype=np.float64).reshape(-1, 17, 3)
    cases["spec"] = M.FEATURE_SPEC
    cases["offsets"] = M.FEATURE_SPEC["positions"]
    features = M.move_features(t, k, cases["spec"])
    cases["features"] = features.tolist()
    path.write_text(json.dumps(cases))
    print(f"Wrote {len(features)} frames of {features.shape[1]} features into {path}")


if __name__ == "__main__":
    main()
