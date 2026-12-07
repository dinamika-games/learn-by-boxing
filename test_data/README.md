# Test data

Excerpts of the recordings made with `dev/moves/record.py` (the plan `dev/moves/plans/punches.csv`), cut with `dev/moves/excerpt.py`.
Only the body poses, no pictures.

| Excerpt | Player | Frames a second | Frames | Called punches |
|---|---|---|---|---|
| `punches-p1-20261206-180245-excerpt.zip` | p1, an adult | 21 | 2,166 | 50 |
| `punches-p1-20261206-181904-excerpt.zip` | p1, an adult | 24 | 2,488 | 50 |
| `punches-p1-20261206-183107-excerpt.zip` | p1, an adult | 27 | 2,874 | 50 |
| `punches-p1-20261206-190516-excerpt.zip` | p1, an adult, the plan twice (`--rounds 2`) | 7.7 (the computer was busy) | 1,671 | 100 |
| `punches-p1-20261206-202607-excerpt.zip` | p1, an adult | 28 | 3,092 | 50 |
| `punches-p1-20261206-205418-excerpt.zip` | p1, an adult | 29 | 3,096 | 50 |

The punch sessions (`punches-*-excerpt.zip`) keep the steps of the punches (in every round) and one step without them:

* bouncing in the guard (none);
* 6 jabs, 6 hooks and 8 uppercuts with each hand;
* the mixed step: 2 hooks and 3 uppercuts with each hand.

So 50 called punches a round, 11 uppercuts with each hand.

The `190516` one has poses only every 130 ms, against 33–50 ms in the others and in the game: mind it before training on it.

`nopunch-p1-20261206-191941.zip` is a whole session of the plan `dev/moves/plans/nopunch.csv` (29 frames a second, 4,743 frames, 167 s): no punch at all, all of it "none".
Standing, bouncing and moving around in the guard, resting, wiping the face, pointing as at the buttons, looking around, talking with the hands and stretching.
It shows what the classifier takes for a punch when there is none (mostly an uppercut, whenever a hand goes up).
`nopunch-p1-20261206-192605.zip` is the same plan twice (`--rounds 2`; 29 frames a second, 9,366 frames, 331 s).
`nopunch-p1-20261206-203910.zip` is the plan twice again, later that evening (`--rounds 2`; 29 frames a second, 9,570 frames, 330 s).

`active-p1-20261206-210553.zip` is a whole session of `dev/moves/active.py` (its first version, in blocks of about 12 s; 16 frames a second while it trained, 4,876 frames, 5 minutes): 9 blocks of punches with 53 calls and 16 blocks without punches (rest, look around, stretch, wipe, talk, move around, bounce, point), chosen from what the model got wrong.

`active-p1-20261207-125620.zip` is a whole session of `dev/moves/active.py` with the laptop on the ground (actions of 2.2 s for a punch and 4 s without; 15 frames a second while it trained, 8,327 frames, 10 minutes): 70 called punches and 101 actions without a punch (wipe 34, rest 23, stretch 15, move around 10, bounce 7, look around 7, wave 5), no pointing and no talking with the hands.
`active-p1-20261207-130815.zip` is the next one, also with the laptop on the ground (15 frames a second, 5,058 frames, 6 minutes): 39 called punches and 62 actions without a punch (rest 18, wipe 13, stretch 13, move around 8, bounce 4, look around 4, wave 3).

`ball-game-p1-20261207-171350.zip` is a session of the game of the balls (`dev/moves/ball_game.py`; 27 frames a second, 5.5 minutes, levels 1 to 13): only the steps of the balls (`--steps all`; 5,226 frames), each ball a step "ball #n".
114 called punches (hook left 20, hook right 17, straight left 18, straight right 19, uppercut left 20, uppercut right 20): the balls hit with the right glove, each called 1 s before its hit; the 6 balls missed or hit with the wrong glove are steps without a call, unlabelled.
The hooks swing wide across to meet a ball from the other side, rather than at the height of the chin as in the plan; the jabs were confirmed by the move classifier of the game of then (`05e4833`), so they are the jabs it already knew.

`ball-game-boy1-20261207-175032.zip` is a session of the game of the balls with a kid, a boy (29 frames a second, 3.5 minutes, levels 1 to 8; `9ae4bc8`): only the steps of the balls (`--steps all`; 3,269 frames), each ball a step "ball #n".
65 called punches (hook left 11, hook right 10, straight left 11, straight right 10, uppercut left 11, uppercut right 12); the 6 balls missed or hit with the wrong glove are steps without a call, unlabelled.
The jabs were mostly not seen by the move classifier: of the 24 jab balls hit, 21 counted by the reach of the glove (elbow up at the shoulder, the hand coming at the ball) and only 3 by the classifier, so they are the jabs of a kid which it does not know yet.

`ball-game-girl1-20261207-175601.zip` is a session of the game of the balls with another kid, a girl (29 frames a second, 6.5 minutes, levels 1 to 13; `9ae4bc8`): only the steps of the balls (`--steps all`; 6,853 frames), each ball a step "ball #n".
114 called punches (hook left 17, hook right 17, straight left 19, straight right 19, uppercut left 20, uppercut right 22); the 17 balls missed or hit with the wrong glove are steps without a call, unlabelled.
As with the boy, of the 38 jab balls hit, 35 counted by the reach of the glove and only 3 by the move classifier.

The tools of `dev/moves/ml/` read the zips as they are, without unzipping them, e.g.:

```
cd dev/moves/ml
../../../venv-ml/bin/python evaluate.py --model ../../../public/models/moves ../../../test_data/*.zip
../../../venv-ml/bin/python cross_session.py ../../../test_data/*.zip
```

A zip of a recording holds `<name>.jsonl` and `<name>.poses.jsonl`, and optionally `<name>.skip.csv` (which may also lie next to the zip).
