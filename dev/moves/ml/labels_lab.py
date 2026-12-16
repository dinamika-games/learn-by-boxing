"""Check the labels of the punches: when after its call the labeller puts each peak, the path of
the wrist around it, and which punches the trees get wrong.

    venv-ml/bin/python dev/moves/ml/labels_lab.py [--paths <rec>] [--errors <rec> ...] <recording> ...

Per recording: how late after the calls the peaks lie (median, a histogram per 0.2 s). If many
pile up at moves_ml.LATEST, the labeller cuts the punches: look further.

--paths <rec>: per called punch of that recording, how far the called wrist is from where it was
at the call (in torsos), every 0.1 s from the call; * marks the labelled peak.

--errors <rec> ...: each of those recordings in turn the test of the trees (as quick.py, trained
on all the other recordings): the punches they get wrong, with how late their peak was labelled.
"""

import argparse
import collections

import numpy as np

import moves_ml as M
import quick


def events(recording, poses):
    t, k, marks, steps = M.load(recording, poses)
    return t, k, M.label_frames(t, k, marks, steps, M.load_skips(recording))[3]


def timing(pairs):
    print(f"{'recording':<40s} {'punches':>7s} {'median':>6s}  per 0.2 s after the call, from 0 to {M.LATEST} s")
    for r, p in pairs:
        _, _, ev = events(r, p)
        d = np.array([e["t"] - e["call"] for e in ev])
        if len(d):
            h = np.histogram(d, bins=np.arange(0, M.LATEST + 0.2, 0.2))[0]
            print(f"{M.pathlib.Path(r).stem:<40s} {len(d):7d} {np.median(d):5.2f}s  " + " ".join(f"{x:2d}" for x in h))


def paths(recording, poses):
    t, k, ev = events(recording, poses)
    sh = (k[:, 5, :2] + k[:, 6, :2]) / 2
    scale = np.median(M.torso(k)[1])
    for e in ev:
        w = 9 if e["class"].endswith("left") else 10
        i0 = np.searchsorted(t, e["call"] + 0.15)
        rest = k[i0, w, :2] - sh[i0]
        row = []
        for dt in np.arange(0, M.LATEST + 0.2, 0.1):
            i = min(np.searchsorted(t, e["call"] + dt), len(t) - 1)
            row.append(f"{np.linalg.norm(k[i, w, :2] - sh[i] - rest) / scale:4.1f}" + ("*" if abs(e["call"] + dt - e["t"]) < 0.05 else " "))
        print(f"{e['call']:7.1f}s {e['class']:15s} +{e['t'] - e['call']:.2f} " + "".join(row))


def errors(pairs, tests):
    recs = [quick.Recording(r, p, "current") for r, p in pairs]
    confused, wrong, total = collections.Counter(), collections.Counter(), collections.Counter()
    for test in recs:
        if not any(x in test.name for x in tests):
            continue
        probs = quick.fit([r for r in recs if r is not test]).predict_proba(test.X)
        for e in test.events:
            near = (test.t >= e["t"] - 0.2) & (test.t <= e["t"] + 0.3)
            m = probs[near].mean(0)
            m[0] = 0
            got = M.CLASSES[m.argmax()]
            total[test.name] += 1
            if got != e["class"]:
                confused[(e["class"], got)] += 1
                wrong[test.name] += 1
                print(f"{test.name:<40s} {e['call']:7.1f}s  peak +{e['t'] - e['call']:.2f}s  {e['class']:15s} -> {got:15s} p={m.max():.2f}")
    print("\n" + "\n".join(f"{a} -> {b}: {n}" for (a, b), n in confused.most_common()))
    print("\n" + "\n".join(f"{name}: {wrong[name]} of {n} wrong" for name, n in total.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", help="a recording: the path of the wrist after each call")
    parser.add_argument("--errors", nargs="+", help="recordings (parts of their names) to test the trees on")
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    pairs = M.sources(args.files)
    timing(pairs)
    if args.paths:
        print()
        paths(*M.sources([args.paths])[0])
    if args.errors:
        print()
        errors(pairs, args.errors)


if __name__ == "__main__":
    main()
