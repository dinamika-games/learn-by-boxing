"""Sequence models for the move classifier (GRU, LSTM, a 1D CNN), against the trees of the game.

    venv-ml/bin/python dev/moves/ml/seq_lab.py [--models gru,lstm,cnn] [--tests <rec> ...] <recording> ...

Each recording in turn (or each of --tests) is the test; the model is trained on all the others.
The scores are those of quick.py and features_lab.py (classified, uppercuts, false moves a
minute), so the lines compare with theirs.

The input of a frame is the last second of poses, at STEP s apart (the game has only the past):
per pose, the points relative to the middle of the shoulders now, in body scales; their change
since the pose before; the scores of the elbows and the wrists. With --game, the 368 features of
the game join the network after the sequence (a "hybrid"). Augmented while training: mirrored
copies (left for right), and stretches of x and y on their own (a camera higher or lower).

Needs torch (CPU is enough): venv-ml/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
"""

import argparse
import time

import numpy as np
import torch
from torch import nn

import moves_ml as M
import quick

STEP, SPAN = 0.05, 1.0
OFFSETS = np.arange(int(round(SPAN / STEP)) + 1) * STEP
SCORES = [7, 8, 9, 10]
NP = len(M.POINTS)


def sequence(t, k):
    """[N, T, 2 * NP * 2 + 4] float32, oldest first."""
    scale = M.body_scales(t, k)
    w = M.interpolate(t, k, (t[:, None] - OFFSETS[::-1][None, :]).ravel()).reshape(len(t), len(OFFSETS), 17, 3)
    sh = (k[:, 5, :2] + k[:, 6, :2]) / 2
    pos = (w[:, :, M.POINTS, :2] - sh[:, None, None]) / scale[:, None, None, None]  # [N, T, NP, 2]
    vel = np.diff(pos, axis=1, prepend=pos[:, :1])
    return np.concatenate([pos.reshape(len(t), len(OFFSETS), -1), vel.reshape(len(t), len(OFFSETS), -1),
                           w[:, :, SCORES, 2]], axis=-1).astype(np.float32)


class Rec:
    def __init__(self, recording, poses, game):
        self.name = M.pathlib.Path(recording).stem
        self.t, k, marks, steps = M.load(recording, poses)
        self.y, _, _, self.events = M.label_frames(self.t, k, marks, steps, M.load_skips(recording))
        self.fps = len(self.t) / max(self.t[-1] - self.t[0], 1e-6)
        self.S = sequence(self.t, k)
        self.G = M.move_features(self.t, k) if game else np.zeros((len(self.t), 0), np.float32)
        every = np.zeros(len(self.t), bool)
        every[::2] = True
        keep = (self.y >= 0) & every
        km = M.mirror(k)
        Gm = M.move_features(self.t, km) if game else self.G
        self.train_S = np.concatenate([self.S[keep], sequence(self.t, km)[keep]])
        self.train_G = np.concatenate([self.G[keep], Gm[keep]])
        self.train_y = np.concatenate([self.y[keep], quick.mirror_labels(self.y)[keep]])
        self.X, self.train_X = self.G, self.train_G  # for quick.fit, the trees of the game


class Net(nn.Module):
    def __init__(self, kind, d_in, d_game, hidden=64):
        super().__init__()
        self.kind = kind
        if kind == "gru":
            self.rnn = nn.GRU(d_in, hidden, batch_first=True)
        elif kind == "lstm":
            self.rnn = nn.LSTM(d_in, hidden, batch_first=True)
        elif kind == "cnn":
            self.rnn = nn.Sequential(
                nn.Conv1d(d_in, hidden, 5, padding=2), nn.ReLU(),
                nn.Conv1d(hidden, hidden, 5, padding=2, dilation=1), nn.ReLU(),
                nn.Conv1d(hidden, hidden, 5, padding=4, dilation=2), nn.ReLU())
        else:
            raise SystemExit(f"Unknown model: {kind}")
        self.game = nn.Sequential(nn.Linear(d_game, hidden), nn.ReLU()) if d_game else None
        out_in = (2 * hidden if kind == "cnn" else hidden) + (hidden if d_game else 0)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(out_in, hidden), nn.ReLU(), nn.Linear(hidden, len(M.CLASSES)))

    def forward(self, s, g):
        if self.kind == "cnn":
            h = self.rnn(s.transpose(1, 2))
            z = torch.cat([h[:, :, -1], h.max(2).values], 1)
        else:
            out, _ = self.rnn(s)
            z = out[:, -1]
        if self.game is not None:
            z = torch.cat([z, self.game(g)], 1)
        return self.head(z)


def augment(s, rng):
    """Stretch x and y apart (positions and changes alike), and jitter the positions a little."""
    n = len(s)
    sx = torch.from_numpy(rng.uniform(0.85, 1.15, n).astype(np.float32))
    sy = torch.from_numpy(rng.uniform(0.85, 1.15, n).astype(np.float32))
    xy = torch.ones(n, 1, 2 * NP * 2)
    xy[:, 0, 0::2] = sx[:, None]
    xy[:, 0, 1::2] = sy[:, None]
    s = s.clone()
    s[:, :, : 4 * NP] *= xy
    s[:, :, : 2 * NP] += torch.randn(n, s.shape[1], 2 * NP) * 0.01
    return s


def fit(recs, kind, epochs, seed=1):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    S = torch.from_numpy(np.concatenate([r.train_S for r in recs]))
    G = np.concatenate([r.train_G for r in recs])
    y = torch.from_numpy(np.concatenate([r.train_y for r in recs]))
    mu, sd = G.mean(0), G.std(0) + 1e-3
    G = torch.from_numpy(((G - mu) / sd).astype(np.float32))
    counts = np.bincount(y.numpy(), minlength=len(M.CLASSES)).astype(float)
    w = 1.0 / np.maximum(counts, 1)
    w = np.minimum(w / (w[y.numpy()].mean()), 20.0)
    net = Net(kind, S.shape[-1], G.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * ((len(y) + 255) // 256))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(y))
        for i in range(0, len(y), 256):
            b = perm[i : i + 256]
            loss = loss_fn(net(augment(S[b], rng), G[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    net.norm = (mu, sd)
    return net


def predict(net, rec):
    mu, sd = net.norm
    with torch.no_grad():
        S = torch.from_numpy(rec.S)
        G = torch.from_numpy(((rec.G - mu) / sd).astype(np.float32))
        return torch.cat([torch.softmax(net(S[i : i + 2048], G[i : i + 2048]), 1) for i in range(0, len(S), 2048)]).numpy()


def game_score(test, probs, on=0.5, off=0.3, refractory=0.3):
    """As the game decides (moveClassifier.ts, without the groups): a move fires when the most
    probable punch reaches `on`, not within `refractory` of the last, and again only after all fell
    below `off`. Detected: the called punches with a fire within 0.3 s of their peak; false: the
    fires on frames of none; the minutes of none."""
    highest = probs[:, 1:].max(1)
    fires, armed, last = [], True, -1e9
    for i, (t, h) in enumerate(zip(test.t, highest)):
        if armed and h >= on and t - last >= refractory:
            fires.append(i)
            armed, last = False, t
        elif not armed and h < off:
            armed = True
    ft = test.t[fires]
    detected = sum(np.any(np.abs(ft - e["t"]) <= 0.3) for e in test.events)
    false = int(np.sum(test.y[fires] == 0))
    return np.array([detected, false])


def line(name, total, g):
    return (f"{name:<40s} {total[0] / max(total[3], 1):10.0%} {total[1] / max(total[2], 1):9.0%} {total[4] / max(total[5], 1e-6):9.1f}"
            f" {g[0] / max(total[3], 1):9.0%} {g[1] / max(total[5], 1e-6):9.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="gru,lstm,cnn", help="also xgb: the trees of the game, as quick.py (needs --game)")
    parser.add_argument("--game", action="store_true", help="also feed the 368 features of the game")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--tests", nargs="+", default=None, help="only these recordings in turn are the test")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    recs = [Rec(r, p, args.game) for r, p in M.sources(args.files)]
    tests = recs if args.tests is None else [r for r in recs if any(x in r.name for x in args.tests)]
    print(f"{len(recs)} recordings, sequences of {recs[0].S.shape[1]} x {recs[0].S.shape[2]}" + (f" + {recs[0].G.shape[1]} game features" if args.game else ""))
    print(f"{'test':<40s} {'classified':>10s} {'uppercuts':>9s} {'false/min':>9s} {'game: det':>9s} {'false/min':>9s}")
    for kind in args.models.split(","):
        start = time.time()
        total, gtotal = np.zeros(6), np.zeros(2)
        for test in tests:
            others = [r for r in recs if r is not test]
            if kind == "xgb":
                probs = quick.fit(others).predict_proba(test.X)
            else:
                probs = predict(fit(others, kind, args.epochs), test)
            s, g = quick.score(test, probs), game_score(test, probs)
            total += s
            gtotal += g
            print("  " + line(test.name, s, g), flush=True)
        print(line(f"{kind}{'+game' if args.game else ''} (all)", total, gtotal) + f"   ({time.time() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
