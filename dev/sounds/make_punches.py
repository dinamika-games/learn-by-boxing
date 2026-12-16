"""Make the punches of the game (public/sounds/punches/) from two CC0 packs of OpenGameArt.

    venv-ml/bin/python dev/sounds/make_punches.py <qubodupPunch dir> <hits dir> public/sounds/punches

* "Punch" by qubodup, CC0: https://opengameart.org/content/punch (qubodupPunch.7z, the folder qubodupPunch/);
* "37 hits/punches" by Independent.nu, CC0: https://opengameart.org/content/37-hitspunches (the folder hits/).

A medium blow is one punch as it is; a heavy one lays a sharp crack over a deep thump. Each starts right at the
impact (the silence before it cut away, so that it plays in sync with the blow), fades out within 0.45 s and is
written mono at 44.1 kHz as Ogg Vorbis (ffmpeg on the path).
"""

import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import soundfile

RATE = 44100
LENGTH = 0.45

# (file, gain): the qubodup punches are named qubodupPunchNN.flac, the hits hitNN.mp3.flac.
MEDIUM = [
    [("q01", 1.0)],
    [("q05", 1.0)],
    [("q04", 1.0)],
    [("h10", 1.0), ("q02", 0.5)],
    [("h14", 1.0), ("q03", 0.45)],
]
HEAVY = [
    [("q03", 1.0), ("h12", 0.55)],
    [("q02", 1.0), ("h17", 0.5)],
    [("h28", 1.0), ("h10", 0.5)],
    [("h22", 1.0), ("q01", 0.6)],
    [("h34", 1.0), ("q05", 0.6)],
]


def load(path: pathlib.Path) -> np.ndarray:
    """The sound, mono at RATE, starting at its onset."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = pathlib.Path(tmp) / "x.wav"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", str(RATE), str(wav)], check=True)
        x, _ = soundfile.read(wav)
    window = int(RATE * 0.002)
    envelope = np.convolve(np.abs(x), np.ones(window) / window, "same")
    onset = int(np.argmax(envelope > 0.1 * envelope.max()))
    # NOTE: Keep 2 ms before the onset, so that the attack is not clipped.
    return x[max(0, onset - window) :]


def mix(layers, sources) -> np.ndarray:
    n = int(RATE * LENGTH)
    out = np.zeros(n)
    for name, gain in layers:
        x = sources[name][:n]
        out[: len(x)] += gain * x / np.abs(x).max()
    fade = np.ones(n)
    tail = int(RATE * 0.15)
    fade[-tail:] = np.linspace(1, 0, tail) ** 2
    out *= fade
    return 0.89 * out / np.abs(out).max()


def main():
    punches, hits, out = (pathlib.Path(a) for a in sys.argv[1:4])
    sources = {f"q{i:02d}": load(punches / f"qubodupPunch{i:02d}.flac") for i in range(1, 6)}
    for name in {n for layers in MEDIUM + HEAVY for n, _ in layers if n.startswith("h")}:
        sources[name] = load(hits / f"hit{name[1:]}.mp3.flac")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for kind, sets in [("medium", MEDIUM), ("heavy", HEAVY)]:
            for i, layers in enumerate(sets):
                wav = pathlib.Path(tmp) / f"{kind}_{i}.wav"
                soundfile.write(wav, mix(layers, sources), RATE, subtype="PCM_16")
                target = out / f"{kind}_{i}.ogg"
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), "-c:a", "libvorbis", "-q:a", "6", str(target)], check=True)
                print(target, "+".join(n for n, _ in layers))


if __name__ == "__main__":
    main()
