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

### The game of the signs

```
venv-ml/bin/python dev/moves/sign_game.py --player p1 [--theme music|fight] [--fullscreen] [--debug]
```

For the kids, who soon tire of a plan of calls.
As in the quiz, there is nothing to reach for: a sign shows which punch to throw (the arrow of a hook or of an uppercut, or a hand coming at you; red for the left hand, blue for the right, on the side of that hand), and the kid throws it.
The hands come at random (at most 3 of one in a row), and the time for a sign adapts (shorter after a punch in time, longer after a late one), so that about one sign in six comes too late.

The story is a theme; the signs, the judging and the recording are the same in both:

* `music` (the default), without a fight: each punch strikes an instrument and plays the next note of a song (a jab a drum, a hook a gong, an uppercut a bell; the signs name the punches as in boxing and in the quiz); the song done, it is played back, and the next round has the next song (25 old tunes, all in the public domain: traditional songs and nursery rhymes, and Beethoven, Mozart and Brahms; from Twinkle, Twinkle, Ode to Joy, Frère Jacques, Mary Had a Little Lamb and Jingle Bells to La Cucaracha, `SONGS` in `sign_game.py`). A musician facing the kid makes the moves as in a mirror; a late sign only goes "bonk".
* `fight`: the kid's boxer lands the punch on the opponent, a knock-out opens the next round, and a late sign is a hit back.
Between the signs there is none, and the kid waits in the guard.
The camera picture is small, in a corner.

A round has one kind of punch, never mixed: hooks, then uppercuts, then jabs, and round again (`--punches` sets the order); its start shows it, left and right.
Only the hand changes from sign to sign, so the kind is never wrong, and which hand threw it is easy to tell from the wrists.

The recording knows which punch was meant and roughly when, so it only has to find the punch:

* the probability the move classifier of the game gives a punch of the hand of the sign (any kind) is raised by a prior (`BOOST`, 4: taken from p ≥ 0.2), if the wrist of that hand moved, at least as far as the other one;
* where the classifier misses it, that wrist moving far (`MOTION_ONLY`), more than the other one, takes it;
* the other hand moving so is wrong: the sign stays, to try again, and it gets no call.

Each sign is a step `cue #<n>`, with a call 1.2 s before the punch was taken; a sign which runs out gets none, and its frames stay unlabelled.
The `hit` rows tell how each was taken (`"by": "model"` or `"motion"`); the frame rows carry the probabilities of the classifier (`p`).
Each pause is a step `rest #<n>`, all of it `none`; a pause in which the classifier saw a punch (the kid did not wait for the sign) goes into `<name>.skip.csv`.
The rest of the session (the start, the end of a round and the start of the next) is a step `break #<n>`, all `none` too; where the classifier sees a punch in a break (the tail of the last punch, a kid copying the move shown, dancing to the song), from where it left calm to where it is calm again, and 1 s more each side, goes into the `.skip.csv`.
For `test_data/`, cut it with `excerpt.py --steps all`.

An earlier game had the kids punch balls coming at them; it was dropped, with its recordings: the kids reached for the balls rather than punching, which taught the classifier that a reach is a punch (on a session without punches, 1.7 false moves a minute instead of 0.4), and its labels, 1 s before the ball was hit, did not match the punches.
Replayed on its two kids' sessions, with the model from before they were trained on, the judging of this game found 168 of their 179 hits (42 confirmed by the classifier, the others by the motion alone), where the classifier alone (p ≥ 0.5 of the punch) found 6.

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

### Synthetic sessions

```
venv-ml/bin/python dev/moves/synth_kids.py <out dir> --kids 8 --adults 5 --sessions 2 --nopunch 1 --minutes 3
```

The classifier sees only the 17 key points, so there is no rendering: each person is a 3D skeleton with the proportions of a child (about 6 to 11 years) or of an adult, moved by keyframes (the wrists by two-bone inverse kinematics, the trunk turning into the punch, the knees dipping into an uppercut), and projected through a random webcam (azimuth, height, field of view, framing, roll), with the jitter of RTMPose, scores which drop when a hand moves fast, and 12 to 30 frames a second.
The kids wait as those of `test_data/` do, in a tight guard (the fists at the shoulders: in the picture, the forearm lies over the upper arm), and punch often wild, the arm thrown up (the jab up and towards the camera, the hook sideways or across, the uppercut overhead); the adults mostly tidy, and framed down to the hips.
A session is a session of the game of the signs (`cue #n` with its call, `rest #n`, `break #n`), so the labeller treats it as a real one; `--nopunch` adds sessions without punches, of the actions which the classifier took for punches (stretching one arm, wiping the face, a hand raised, pointing, reaching forward, talking with the hands, bouncing in the guard, ...).
`export.py ... --synthetic <zips> --synthetic-weight 0.5` trains with them: only mirrored, each sample weighing half a real one, the classes balanced on the real recordings.
`synth_tune.py` tunes the knobs of the generator (`KNOBS`: the noise, the sway, how busy the pauses are, ...) against a discriminator of real vs synthetic.

So far they do not go into the model of the game.
With the label shift, 24 sessions of 8 synthetic kids (weight 0.3) had 74% of the punches of the real kids classified rather than 68%, but more false moves: 2.9 a minute rather than 2.4 on the kids, 9.3 rather than 6.6 on the adults, and up to 9.9 on a session without punches.
A discriminator still tells them from the real kids (AUC 0.9), and tuning the knobs did not change that: what gives them away is the build of the two real children (their stance, their knees) and how still they wait in the guard.
Synthetic adults raised the false moves on the adults even more.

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
../../../venv-ml/bin/python export.py ../../../public/models/moves --label-shift 0.15 <rec1.jsonl> <rec1.poses.jsonl> ...
```

`--label-shift 0.15` labels each punch 0.15 s after its peak rather than at it: the features only look back, so at the peak a punch looks like an arm stretched out and held (pointing, stretching, wiping the face); 0.15 s later they see it come back.
With it, the kids' sessions (each child held out) had 68% of their punches classified rather than 66%, the uppercuts 89% rather than 83%, and 2.4 false moves a minute rather than 4.0; the sessions of the adults and those without punches stayed about where they were (6.6 a minute rather than 6.1, the sessions without punches 1.9, 2.3 and 0.6 rather than 1.9, 2.3 and 1.0). 0.25 s was worse than 0.15 s.
The game recognizes a punch that much later.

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
`ml/seq_lab.py` compares sequence models (GRU, LSTM, a 1D CNN, on the last second of poses) with the trees of the game, also as the game decides (fires at 0.5, again only below 0.3); it needs torch (`venv-ml/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu`).
So far the trees win: as many punches classified, half the false moves or fewer.
`ml/labels_lab.py` checks the labels of the punches: when after its call the labeller puts each peak (`--paths`: the path of the wrist around it), and which punches the trees get wrong (`--errors`).
The trees need the velocities, the angles and the reach spelled out: with them, 96% of the punches of a session were classified rather than 64%, the uppercuts 95% rather than 55%.
After changing the features, run `ml/parity_cases.py` to rewrite the cases which `test/moveFeatures.test.ts` checks.
