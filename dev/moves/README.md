# Recording the moves and training the move classifier

The game finds the punches with a classifier trained on recordings of players who throw the punches they are called to throw.
It knows seven classes: `none` and the six punches (`straight_left` and `straight_right`, the jabs; `hook_left`, `hook_right`, `uppercut_left` and `uppercut_right`).
No guard, no block, no kicks: everything else is `none`.

The tools are in Python and need no browser:

* `record.py` records a player who follows a plan of calls (`plans/punches.csv`, about 3 minutes);
* `vision.py` is the pose pipeline of the game (RTMO finds the player, RTMPose-t follows them; the same as `src/vision/`, to within a thousandth of a pixel);
* `ml/` labels the recordings, trains the classifier and measures it.

## Setting up

```
python3 -m venv venv-ml
venv-ml/bin/pip install -r dev/moves/requirements.txt
```

## 1. Record

```
venv-ml/bin/python dev/moves/record.py --player p1
```

Stand 2.5–3 m in front of the camera, with the whole body in the picture.
On Linux, the tools switch off the *exposure auto priority* of the webcam (`camera.py`): else most webcams drop to 15 frames a second in a dim room, and the fast punches blur.
The recorder waits until it sees you, counts down, and walks you through the plan: standing, looking around, bouncing in the guard (the "none" the model has to learn), then six jabs, six hooks and eight uppercuts with each hand, hooks and uppercuts mixed, and more uppercuts.
Each call shows big on the screen; throw that one punch.
The window also shows what the current model of the game makes of your moves.
Escape stops early and keeps what was recorded.

It saves only the poses, not the pictures, into `~/learn-by-boxing-recordings/<plan>-<player>-<time>/`:

* `<name>.jsonl`: every frame (its time and the step of the plan) and every call;
* `<name>.poses.jsonl`: the 17 key points of the player on every frame (x, y and score).

With `--frames`, it also saves every camera picture (`<name>.frames/`).
Then you can compute the poses again (`poses.py`, e.g., after the pose pipeline changed) and find other people in the picture (`ml/people.py`).
Record the pictures only with the consent of the player (for a child, of the parents), and never commit nor upload them.

Record several sessions: other players (children above all), days, clothes, light and places of the camera.

To keep an excerpt of a recording in the repository (`test_data/`), only its poses and only the steps of the punches:

```
venv-ml/bin/python dev/moves/excerpt.py <recording.jsonl> test_data/<name>-excerpt.zip
```

A recording is the pair of files, or a zip of them (and of its `.skip.csv`, if any): every tool of `ml/` takes either, without unzipping, e.g., the excerpt in `test_data/`.
Where the examples below give `<rec1.jsonl> <rec1.poses.jsonl>`, a `<rec1.zip>` does as well.

### The game of the balls

```
venv-ml/bin/python dev/moves/ball_game.py --player p1 [--fullscreen]
```

For the kids, who soon tire of a plan of calls: balls come at them slowly, and they punch them away with the gloves drawn on their hands (YOLOX finds the hands; a One Euro filter keeps the drawn gloves steady).
Each ball fades in close to where it is to be hit, red for the left glove, blue for the right one:

* from the side, a hook, swung across to meet it (a ball from the right: a left hook);
* from above, to the chin, an uppercut;
* in front of a shoulder, big and see-through, shrinking as it comes at the player from the camera, a jab.

A hook or an uppercut hits when the glove's path crosses the ball, moving the way of the punch; a jab hardly moves the glove in the picture, so the move classifier of the game decides it (a jab of that hand, at least 40%).
A level is 10 balls; with 6 hits the next level is faster (a ball takes 4 s on level 1, 15% less each level after, at least 1 s).
It records as `record.py` does (the plan "ball-game"; each ball a step "ball #n"): a ball hit with the right glove gets a call 1 s before the hit; a ball missed or hit with the wrong glove gets none, and its frames stay unlabelled.
For `test_data/`, cut it with `excerpt.py --steps all`.
`--punches hook,uppercut` leaves out the jabs; `--debug` shows the hands found and the speeds of the gloves.

### The fight of the signs

```
venv-ml/bin/python dev/moves/fight_game.py --player p1 [--fullscreen] [--debug]
```

The punches of the game of the balls are reaches for a ball, not what the kids throw in the quiz, where they read a card and punch into the air; the reaches also look like stretching and pointing.
So here, as in the quiz, there is nothing to reach for: a sign shows which punch to throw (the arrow of a hook or of an uppercut, or a glove coming at you; red for the left hand, blue for the right, on the side of that hand), the kid throws it, and their boxer lands it on the opponent; a knock-out opens the next round, with less time for each sign.
Between the signs there is none, and the kid waits in the guard.
The camera picture is small, in a corner.

A round has one kind of punch: hooks, then uppercuts, then jabs, and round again (`--punches` sets the order); its start shows it, the boxer throwing it left and right.
Only the hand changes from sign to sign, so the kind is never wrong, and which hand threw it is easy to tell from the wrists.

The recording knows which punch was meant and roughly when, so it only has to find the punch:

* the probability the move classifier of the game gives a punch of the hand of the sign (any kind) is raised by a prior (`BOOST`, 4: taken from p ≥ 0.2), if the wrist of that hand moved, at least as far as the other one;
* where the classifier misses it, that wrist moving far (`MOTION_ONLY`), more than the other one, takes it;
* the other hand moving so is wrong: the sign stays, to try again, and it gets no call.

Each sign is a step `cue #<n>`, with a call 1.2 s before the punch was taken; a sign which runs out gets none, and its frames stay unlabelled.
The `hit` rows tell how each was taken (`"by": "model"` or `"motion"`); the frame rows carry the probabilities of the classifier (`p`).
Each pause is a step `rest #<n>`, all of it `none`; a pause in which the classifier saw a punch (the kid did not wait for the sign) goes into `<name>.skip.csv`.
For `test_data/`, cut it with `excerpt.py --steps all`.

Replayed on the two kids' sessions of the game of the balls, with the model from before they were trained on, this found 168 of their 179 hits (42 confirmed by the classifier, the others by the motion alone), where the classifier alone (p ≥ 0.5 of the punch) found 6.

The fighters are drawn by the game; to use sprites (CC0 or CC-BY, with their licence beside them), put PNGs into `dev/moves/sprites/player/` and `dev/moves/sprites/opponent/`: `idle`, `straight`, `hook`, `uppercut`, `hurt`, `ko` and `win`, facing right, the feet at the bottom.

### Active learning

```
venv-ml/bin/python dev/moves/active.py --player p1 --minutes 5
```

Instead of a fixed plan, it asks for one short action after the other (a punch, 2.8 s; or an action without a punch, 4 s: arms up, wipe the face, wave, ...), drawn from what the model gets wrong: the punches it misses most, and the actions in which it sees punches that were not thrown.
Every 10 s it measures the model of the start and the model of now on what was just recorded (neither has seen it), trains a new model on `test_data/` and the session so far, and shows both curves.
The training runs in a process of its own, so that the camera keeps its frame rate.
It saves the session as `record.py` does; to keep it in `test_data/`, cut it with `excerpt.py --steps all`.

`ml/quick.py <recordings> --new <new recordings>` tells in half a minute what new recordings bring: every other recording is tested on a model trained on the rest, without and with the new ones.

## 2. Check the labels

```
venv-ml/bin/python dev/moves/ml/viewer.py <recording.jsonl>
```

It plays the recording with the skeleton (on the pictures, if there are any), the calls, and the label the training gives every frame.
Each punch is labelled where the wrist is farthest from where it started, within 1.5 s after the call.
Space pauses; the arrows step a frame.
Where the player missed a call, threw the wrong punch, or someone else came into the picture, list the times in `<recording>.skip.csv` next to the recording, one span a line: `start,end,reason` (`#` starts a comment).
The training leaves those spans out.

## 3. Train and measure

Measure across the sessions, each tested on a model trained on the others:

```
cd dev/moves/ml
../../../venv-ml/bin/python cross_session.py <rec1.jsonl> <rec1.poses.jsonl> <rec2.jsonl> <rec2.poses.jsonl> ...
```

`train.py` cross-validates within one recording (5 folds); `frame_rates.py` checks the model at 15 and at 30 frames a second.

Train on all the recordings, and write the model into the game:

```
../../../venv-ml/bin/python export.py ../../../public/models/moves <rec1.jsonl> <rec1.poses.jsonl> ...
```

It augments every recording (shrunk and enlarged copies, half of them with the proportions of a child, a jitter of the key points, and all of them mirrored, left for right) and trains XGBoost from scratch.

Compare models, punch by punch, on a recording neither was trained on:

```
../../../venv-ml/bin/python evaluate.py --model ../../../public/models/moves --model <other dir> <rec.jsonl> <rec.poses.jsonl>
```

## In the game

The game reads the model from `public/models/moves/` (`moves.json` and `moves_xgboost.json`) and evaluates it in TypeScript (`src/vision/gbt.ts`).
It decides only among the punches of the level: in a level of four answers, a punch of the left arm is a left hook or a left uppercut.
The features (`moves_ml.move_features`, `src/vision/moveFeatures.ts`; `moves.json` carries their spec) are 368 numbers:

* the last four poses, 0.1 s apart, relative to the shoulders, in units of the torso;
* per arm, over the last 0.3 s at 0.05 s steps: where the wrist is relative to its shoulder and how far it reaches, the angle of the elbow, the directions of the forearm and of the upper arm, the velocity of the wrist, its peak speed and when it was;
* per wrist, over the last second: its mean and peak speed, how low, high, far left and right it went;
* extras: the acceleration of the wrists, the length of the arms in the picture (a jab towards the camera shortens it), how far each wrist is from the nose, the other wrist and the other shoulder, the turn of the trunk.

`ml/features_lab.py` compares feature sets in a few seconds each (`--last`: trained on all but the last recording, tested on the last).
`ml/adapt_lab.py` tries to adapt the recordings of the adult to the kids (their proportions, how far and how fast they move): it did not help, the kids' own sessions of the game did (see its docstring).
`ml/seq_lab.py` compares sequence models (GRU, LSTM, a 1D CNN, on the last second of poses) with the trees of the game, also as the game decides (fires at 0.5, again only below 0.3); it needs torch (`venv-ml/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu`).
So far the trees win: as many punches classified, half the false moves or fewer.
`ml/labels_lab.py` checks the labels of the punches: when after its call the labeller puts each peak (`--paths`: the path of the wrist around it), and which punches the trees get wrong (`--errors`).
The trees need the velocities, the angles and the reach spelled out: with them, 96% of the punches of a session were classified rather than 64%, the uppercuts 95% rather than 55%.
After changing the features, run `ml/parity_cases.py` to rewrite the cases which `test/moveFeatures.test.ts` checks.
