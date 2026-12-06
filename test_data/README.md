# Test data

Excerpts of the recordings made with `dev/moves/record.py` (the plan `dev/moves/plans/punches.csv`), cut with `dev/moves/excerpt.py`.
Only the body poses, no pictures.

| Excerpt | Player | Frames a second | Frames | Called punches |
|---|---|---|---|---|
| `punches-p1-20261206-180245-excerpt.zip` | p1, an adult | 21 | 2,166 | 50 |
| `punches-p1-20261206-181904-excerpt.zip` | p1, an adult | 24 | 2,488 | 50 |

Each keeps the steps of the punches and one step without them:

* bouncing in the guard (none);
* 6 jabs, 6 hooks and 8 uppercuts with each hand;
* the mixed step: 2 hooks and 3 uppercuts with each hand.

So 50 called punches, 11 uppercuts with each hand.

The tools of `dev/moves/ml/` read the zips as they are, without unzipping them, e.g.:

```
cd dev/moves/ml
../../../venv-ml/bin/python evaluate.py --model ../../../public/models/moves ../../../test_data/*.zip
../../../venv-ml/bin/python cross_session.py ../../../test_data/*.zip
```

A zip of a recording holds `<name>.jsonl` and `<name>.poses.jsonl`, and optionally `<name>.skip.csv` (which may also lie next to the zip).
