# Test data

## `punches-p1-20261206-excerpt.zip`

An excerpt of a recording of one adult player, made with `dev/moves/record.py` on 2026-12-06 (the plan `dev/moves/plans/punches.csv`, a laptop webcam, about 21 frames a second).
Only the body poses, no pictures.

It keeps the steps of the punches and one step without them:

* bouncing in the guard (none);
* 6 jabs, 6 hooks and 8 uppercuts with each hand;
* the mixed step: hooks and uppercuts, 2 hooks and 3 uppercuts with each hand.

In all, 50 called punches (11 uppercuts with each hand) over 2,166 frames.

The tools of `dev/moves/ml/` read it as it is, without unzipping it, e.g.:

```
cd dev/moves/ml
../../../venv-ml/bin/python evaluate.py --model ../../../public/models/moves ../../../test_data/punches-p1-20261206-excerpt.zip
```

A zip of a recording holds `<name>.jsonl` and `<name>.poses.jsonl`, and optionally `<name>.skip.csv` (which may also lie next to the zip).
