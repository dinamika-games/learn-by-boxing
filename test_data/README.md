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
| `punches-adult1-20261216-150423-excerpt.zip` | adult1, the laptop on a table, framed down to the hips | 18 | 1,895 | 50 |

The punch sessions (`punches-*-excerpt.zip`) keep the steps of the punches (in every round) and one step without them:

* bouncing in the guard (none);
* 6 jabs, 6 hooks and 8 uppercuts with each hand;
* the mixed step: 2 hooks and 3 uppercuts with each hand.

So 50 called punches a round, 11 uppercuts with each hand.

The `190516` one has poses only every 130 ms, against 33–50 ms in the others and in the game: mind it before training on it.

In the `adult1-20261216-150423` one, the model of then mistook 6 of the 62 called punches; checked by hand on the paths of the wrists, 5 were thrown right (an uppercut which first dips outward, taken for a hook; a wide hook, taken for a jab at its start), and its `.skip.csv` leaves out the sixth, a called right hook that was only a short move out and down.

`nopunch-p1-20261206-191941.zip` is a whole session of the plan `dev/moves/plans/nopunch.csv` (29 frames a second, 4,743 frames, 167 s): no punch at all, all of it "none".
Standing, bouncing and moving around in the guard, resting, wiping the face, pointing as at the buttons, looking around, talking with the hands and stretching.
It shows what the classifier takes for a punch when there is none (mostly an uppercut, whenever a hand goes up).
`nopunch-p1-20261206-192605.zip` is the same plan twice (`--rounds 2`; 29 frames a second, 9,366 frames, 331 s).
`nopunch-p1-20261206-203910.zip` is the plan twice again, later that evening (`--rounds 2`; 29 frames a second, 9,570 frames, 330 s).

`active-p1-20261206-210553.zip` is a whole session of `dev/moves/active.py` (its first version, in blocks of about 12 s; 16 frames a second while it trained, 4,876 frames, 5 minutes): 9 blocks of punches with 53 calls and 16 blocks without punches (rest, look around, stretch, wipe, talk, move around, bounce, point), chosen from what the model got wrong.

`active-p1-20261207-125620.zip` is a whole session of `dev/moves/active.py` with the laptop on the ground (actions of 2.2 s for a punch and 4 s without; 15 frames a second while it trained, 8,327 frames, 10 minutes): 70 called punches and 101 actions without a punch (wipe 34, rest 23, stretch 15, move around 10, bounce 7, look around 7, wave 5), no pointing and no talking with the hands.
`active-p1-20261207-130815.zip` is the next one, also with the laptop on the ground (15 frames a second, 5,058 frames, 6 minutes): 39 called punches and 62 actions without a punch (rest 18, wipe 13, stretch 13, move around 8, bounce 4, look around 4, wave 3).

`fight-game-adult1-20261207-212314.zip` is a whole session of the game of the signs (`dev/moves/sign_game.py`, then `fight_game.py` of `4053f8e`; 24 frames a second, 12,342 frames, 8.5 minutes, rounds 1 to 16): 120 signs, each a step "cue #n" with its call 1.2 s before the punch was taken (20 of each punch; a round of one kind, the hands taking turns), all of them taken by the classifier, and 120 pauses between them, steps "rest #n", all "none".
Its `.skip.csv` leaves out the one pause in which a punch started (the game first took the end of the punch before each pause for one, in 21 pauses; rechecked on the probabilities in the frame rows).

`music-game-adult1-20261207-221654.zip` is a whole session of the game of the signs with the theme of the music (`dev/moves/sign_game.py --theme music`; 24 frames a second, 12,525 frames, 8.7 minutes, songs 1 to 7): 99 signs, a song of one kind each (hooks, uppercuts, jabs, and again), the hands at random; 96 taken by the classifier, 3 too late (no call). The labeller keeps 93 of the 96 calls: 3 came right after one of the 3 pauses in which a jab started before the sign, which its `.skip.csv` leaves out.
It was recorded before the game labelled its breaks: the 8 stretches outside the signs and the pauses (the start, each song played back with the start of the next, the end; 2,482 frames) were made steps "break #n" afterwards, as the game now does, and the one window in which the classifier saw a punch (the tail of the last punch of a song) went into the `.skip.csv`. In all, 7,381 frames of "none".

`music-game-adult2-20261207-224015.zip` is a session of the game of the signs with the theme of the music with another adult, in a dark room (`dev/moves/sign_game.py --theme music`, `1e10705`; 29 frames a second, 6,480 frames, 3.7 minutes, songs 1 to 4): 46 signs (hooks 14, uppercuts 18, jabs 14), 43 in time (42 taken by the classifier, 1 by the motion alone), 3 too late. Its `.skip.csv` leaves out 23 spans in which the classifier saw a punch: 10 pauses (6 of the first 8) and 13 windows of the breaks; in the dark the poses are less steady, so they are left out rather than trained as "none".

`music-game-kid1-20261208-130210.zip` is the first session of a kid, the game of the signs with the theme of the music (`dev/moves/sign_game.py --theme music`, `b278a5f`; 13 frames a second, so the tools resample it to 30, 3,065 frames, 3.9 minutes, songs 1 to 4): 47 signs (hooks 16, uppercuts 15, jabs 16), 43 in time (42 taken by the classifier, 1 by the motion alone), 4 too late (no call), and 4 wrong hands. Its `.skip.csv` leaves out 15 spans in which the classifier saw a punch: 10 pauses (the kid did not wait for the sign) and 5 windows of the breaks; the labeller keeps 38 of the 43 calls.
`music-game-kid1-20261208-130934.zip` is the next session of the same kid, on the other songs and punches (`--round 5`: Jingle Bells with uppercuts, Twinkle, Twinkle with jabs, Ode to Joy with hooks; 13 frames a second again: the laptop was in its power-saving profile, at 800 MHz, and the poses could not keep up with the camera, 2,904 frames, 3.7 minutes): 45 signs (hooks 17, uppercuts 12, jabs 16), 40 in time (37 taken by the classifier, 3 by the motion alone), 5 too late, and 8 wrong hands. Its `.skip.csv` leaves out 7 spans: 5 pauses and 2 windows of the breaks; the labeller keeps 35 of the 40 calls.

`music-game-child1-20261208-165141.zip` is a session of another child, the game of the signs with the theme of the music (`dev/moves/sign_game.py --theme music`, `4c1f360`; 11 frames a second, the laptop still in its power-saving profile, so the tools resample it to 30, 2,445 frames, 3.7 minutes, songs 1 to 4): 47 signs (hooks 14, uppercuts 17, jabs 15, and the last one cut short), 43 in time (42 taken by the classifier, 1 by the motion alone), 3 too late, and 5 wrong hands. Its `.skip.csv` leaves out 16 spans in which the classifier saw a punch: 9 pauses and 7 windows of the breaks; the labeller keeps 36 of the 43 calls.

The tools of `dev/moves/ml/` read the zips as they are, without unzipping them, e.g.:

```
cd dev/moves/ml
../../../venv-ml/bin/python evaluate.py --model ../../../public/models/moves ../../../test_data/*.zip
../../../venv-ml/bin/python cross_session.py ../../../test_data/*.zip
```

A zip of a recording holds `<name>.jsonl` and `<name>.poses.jsonl`, and optionally `<name>.skip.csv` (which may also lie next to the zip).
