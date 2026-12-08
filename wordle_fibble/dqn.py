"""Wordle RL solver (task 4): a DQN written in PyTorch.

The network outputs 5 x 26 = 130 values, one per (position, letter). The
value of a word is the sum of its five (position, letter) outputs, so the
agent can choose among thousands of words with a 130-unit output layer.

Observation vector (see `encode_obs`):
    1      guesses left / 10
    1      lies per line / 5
    26 x 2 per letter: times shown present (yellow or green), times shown gray
    26 x 5 x 2 coloring array: times shown green at this position, times shown
           yellow or gray at this position (letter not here)
Counts are divided by 10, so repeated evidence adds up, which matters when
some of the feedback is lies.

`mask` controls which words the agent may pick:
    "candidates"  only words that still fit the feedback (uses CandidateFilter)
    "unguessed"   any word not guessed yet; the network must learn the rules

`features="letter_stats"` adds the statistics the rule-based solver uses, taken
over the words that still fit (see `candidate_features`):
    1      log(words that still fit) / log(words in the list)
    5 x 26 share of those words with this letter at this position
    26     share of those words containing this letter

`net="shared"` (with letter_stats) computes the 130 values with one small
network shared by every (position, letter), from that letter's own statistics
and evidence (see `SharedLetterNet`).
"""

import time

import numpy as np
import torch
from torch import nn

from .env import FibbleEnv
from .feedback import GRAY, GREEN
from .filter import CandidateFilter
from .solvers import Solver
from .words import ALPHABET, WORD_LEN, encode_many, load_allowed, load_answers

N_LETTERS = len(ALPHABET)
N_OUT = WORD_LEN * N_LETTERS
OBS_DIM = 2 + N_LETTERS * 2 + N_LETTERS * WORD_LEN * 2
STATS_DIM = 1 + WORD_LEN * N_LETTERS + N_LETTERS
COUNT_SCALE = 10.0
MASKS = ("candidates", "unguessed")
FEATURES = ("basic", "letter_stats")
WORD_LISTS = {"answers": load_answers, "allowed": load_allowed}


def obs_dim(features="basic"):
    if features not in FEATURES:
        raise ValueError(f"features must be one of {FEATURES}, got {features!r}")
    return OBS_DIM + (STATS_DIM if features == "letter_stats" else 0)


def encode_obs(obs):
    """Environment observation -> float32 vector of length OBS_DIM."""
    letters, board = obs["letters"], obs["board"]
    rows, cols = np.nonzero(letters >= 0)
    lets, colors = letters[rows, cols].astype(np.int64), board[rows, cols]
    per_letter = np.zeros((N_LETTERS, 2), dtype=np.float32)
    np.add.at(per_letter, (lets, (colors == GRAY).astype(np.int64)), 1)
    per_pos = np.zeros((N_LETTERS, WORD_LEN, 2), dtype=np.float32)
    np.add.at(per_pos, (lets, cols, (colors != GREEN).astype(np.int64)), 1)
    head = np.array([obs["guesses_left"] / COUNT_SCALE, obs["n_lies"] / WORD_LEN], dtype=np.float32)
    return np.concatenate([head, per_letter.ravel() / COUNT_SCALE, per_pos.ravel() / COUNT_SCALE])


def candidate_features(codes, fits):
    """Letter statistics of the words in `codes` (N, 5) where `fits` is True."""
    out = np.zeros(STATS_DIM, dtype=np.float32)
    sub = codes[fits].astype(np.int64)
    n = len(sub)
    if n == 0:
        return out
    out[0] = np.log(n) / np.log(len(codes)) if len(codes) > 1 else 0.0
    pos = np.bincount((sub + np.arange(WORD_LEN) * N_LETTERS).ravel(), minlength=N_OUT)
    present = np.zeros((n, N_LETTERS), dtype=bool)
    present[np.arange(n)[:, None], sub] = True
    out[1:1 + N_OUT] = pos / n
    out[1 + N_OUT:] = present.mean(axis=0)
    return out


class QNet(nn.Module):
    def __init__(self, hidden=256, obs_dim=OBS_DIM):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, N_OUT),
        )

    def forward(self, x):
        """(B, obs_dim) -> (B, 130) letter-position values."""
        return self.body(x)


class SharedLetterNet(nn.Module):
    """One small network, shared by all 130 (position, letter) values.

    For a letter at a position it sees: the share of fitting words with that
    letter there and with that letter anywhere, the four evidence counts for
    that letter, guesses left, lies per line and how many words still fit.
    What it learns for one letter therefore carries over to every other letter.
    Needs features="letter_stats".
    """

    N_IN = 9

    def __init__(self, hidden=32):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(self.N_IN, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        """(B, obs_dim) -> (B, 130) letter-position values."""
        b, shape = x.shape[0], (x.shape[0], WORD_LEN, N_LETTERS)
        per_letter = x[:, 2:2 + 2 * N_LETTERS].view(b, 1, N_LETTERS, 2).expand(*shape, 2)
        per_pos = x[:, 2 + 2 * N_LETTERS:OBS_DIM].view(b, N_LETTERS, WORD_LEN, 2).transpose(1, 2)
        stats = x[:, OBS_DIM:]
        pos_freq = stats[:, 1:1 + N_OUT].reshape(*shape, 1)
        letter_freq = stats[:, 1 + N_OUT:].view(b, 1, N_LETTERS, 1).expand(*shape, 1)
        game = torch.cat([x[:, :2], stats[:, :1]], dim=1).view(b, 1, 1, 3).expand(*shape, 3)
        feats = torch.cat([pos_freq, letter_freq, per_pos, per_letter, game], dim=-1)
        return self.body(feats).view(b, N_OUT)


NETS = ("mlp", "shared")


def make_net(net="mlp", hidden=None, features="basic"):
    """`hidden` defaults to 256 units for "mlp" and 32 for "shared"."""
    if net not in NETS:
        raise ValueError(f"net must be one of {NETS}, got {net!r}")
    if net == "shared":
        if features != "letter_stats":
            raise ValueError('net="shared" needs features="letter_stats"')
        return SharedLetterNet(hidden or 32)
    return QNet(hidden or 256, obs_dim(features))


def word_values(out, flat_codes):
    """(B, 130) outputs and (N, 5) flat indices -> (B, N) word values."""
    return out[:, flat_codes].sum(dim=-1)


class ActionSpace:
    """The words the agent can guess, the masking rule and the observation features."""

    def __init__(self, words, mask="candidates", features="basic"):
        if mask not in MASKS:
            raise ValueError(f"mask must be one of {MASKS}, got {mask!r}")
        self.obs_dim = obs_dim(features)
        self.features = features
        self.words = list(words)
        self.mask_kind = mask
        self.filter = CandidateFilter(self.words)
        self.index = self.filter.index
        codes = encode_many(self.words).astype(np.int64)
        self.flat_codes = torch.from_numpy(codes + np.arange(WORD_LEN) * N_LETTERS)

    def __len__(self):
        return len(self.words)

    def mask(self, obs):
        if self.mask_kind == "candidates":
            m = self.filter.mask(obs["guesses"], obs["feedback"], obs["n_lies"])
            if m.any():
                return m
        m = np.ones(len(self.words), dtype=bool)
        for g in obs["guesses"]:
            if g in self.index:
                m[self.index[g]] = False
        return m

    def encode(self, obs, fits=None):
        """Observation vector; `fits` marks the words that still fit (all False if None)."""
        s = encode_obs(obs)
        if self.features == "basic":
            return s
        if fits is None:
            fits = np.zeros(len(self.words), dtype=bool)
        return np.concatenate([s, candidate_features(self.filter.codes, fits)])

    def observe(self, obs):
        """(observation vector, mask of the words the agent may pick)."""
        m = self.mask(obs)
        fits = m
        if self.features == "letter_stats" and self.mask_kind != "candidates":
            fits = self.filter.mask(obs["guesses"], obs["feedback"], obs["n_lies"])
        return self.encode(obs, fits), m


class ReplayBuffer:
    def __init__(self, capacity, n_actions, rng, obs_dim=OBS_DIM):
        self.capacity, self.n_actions, self.rng = capacity, n_actions, rng
        self.s = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.s2 = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.mask2 = np.zeros((capacity, (n_actions + 7) // 8), dtype=np.uint8)
        self.size = self.pos = 0

    def add(self, s, a, r, s2, done, mask2):
        i = self.pos
        self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i] = s, a, r, s2, done
        self.mask2[i] = np.packbits(mask2)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch):
        i = self.rng.integers(self.size, size=batch)
        mask2 = np.unpackbits(self.mask2[i], axis=1, count=self.n_actions).astype(bool)
        return (torch.from_numpy(self.s[i]), torch.from_numpy(self.a[i]),
                torch.from_numpy(self.r[i]), torch.from_numpy(self.s2[i]),
                torch.from_numpy(self.done[i]), torch.from_numpy(mask2))


def reward(won, done):
    """-1 per guess, +10 for a win, -10 for a loss."""
    return -1.0 + (10.0 if won else -10.0 if done else 0.0)


def greedy(net, space, s, mask):
    with torch.no_grad():
        q = word_values(net(torch.from_numpy(s)[None]), space.flat_codes)[0].numpy()
    q[~mask] = -np.inf
    return int(np.argmax(q))


def train(
    n_lies=0,
    max_guesses=6,
    words="answers",
    secrets=None,
    mask="candidates",
    features="basic",
    net="mlp",
    opener=False,
    episodes=20000,
    hidden=None,
    lr=5e-4,
    gamma=0.99,
    batch=256,
    buffer_size=100_000,
    learn_start=2000,
    target_every=1000,
    eps_start=1.0,
    eps_end=0.05,
    eps_episodes=None,
    seed=0,
    log_every=1000,
    log=print,
):
    """Train a DQN; returns (net, history). `secrets` defaults to all answers.

    `n_lies` may be a list such as [0, 1, 2, 3, 4, 5]; games then cycle through
    it, so one network learns every game. With `opener`, Fibble games start
    with a random guess, as in the paper's setting; Wordle games never do.
    """
    lies = [int(n) for n in np.atleast_1d(n_lies)]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    space = ActionSpace(WORD_LISTS[words](), mask=mask, features=features)
    secrets = list(secrets) if secrets is not None else load_answers()
    env = FibbleEnv(n_lies=lies[0], max_guesses=max_guesses, seed=seed)
    net_kind, hidden = net, hidden or (32 if net == "shared" else 256)
    net, target = make_net(net_kind, hidden, features), make_net(net_kind, hidden, features)
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    buf = ReplayBuffer(buffer_size, len(space), rng, space.obs_dim)
    eps_episodes = eps_episodes or episodes // 2

    steps, history, recent, start = 0, [], [], time.perf_counter()
    for ep in range(episodes):
        env.n_lies = lies[ep % len(lies)]
        env.initial_random_guess = opener and env.n_lies > 0
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / eps_episodes)
        obs = env.reset(secret=secrets[rng.integers(len(secrets))])
        s, m = space.observe(obs)
        while not env.done:
            if rng.random() < eps:
                a = int(rng.choice(np.flatnonzero(m)))
            else:
                a = greedy(net, space, s, m)
            obs, done, info = env.step(space.words[a])
            if done:
                s2, m2 = space.encode(obs), np.zeros(len(space), dtype=bool)
            else:
                s2, m2 = space.observe(obs)
            buf.add(s, a, reward(info["won"], done), s2, float(done), m2)
            s, m = s2, m2
            steps += 1

            if buf.size >= learn_start:
                bs, ba, br, bs2, bd, bm2 = buf.sample(batch)
                q_sa = net(bs).gather(1, space.flat_codes[ba]).sum(dim=1)
                with torch.no_grad():
                    # Double DQN: the online net picks the next word, the target net values it.
                    q_next = word_values(net(bs2), space.flat_codes).masked_fill(~bm2, -1e9)
                    a_next = q_next.argmax(dim=1)
                    v_next = target(bs2).gather(1, space.flat_codes[a_next]).sum(dim=1)
                    y = br + gamma * (1 - bd) * v_next
                loss = nn.functional.smooth_l1_loss(q_sa, y)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
                if steps % target_every == 0:
                    target.load_state_dict(net.state_dict())

        recent.append((env.won, len(env.guesses)))
        if (ep + 1) % log_every == 0:
            win = np.mean([w for w, _ in recent])
            mean_g = np.mean([g for _, g in recent])
            history.append({"episode": ep + 1, "epsilon": round(eps, 3), "win_rate": win,
                            "mean_guesses": mean_g, "steps": steps,
                            "seconds": round(time.perf_counter() - start, 1)})
            log(f"ep {ep + 1:>7}  eps {eps:.2f}  train win {win:6.1%}  mean {mean_g:.2f}  "
                f"{time.perf_counter() - start:6.0f}s")
            recent = []

    net.config = {"hidden": hidden, "words": words, "mask": mask, "features": features,
                  "net": net_kind, "n_lies": lies[0] if len(lies) == 1 else lies, "opener": opener,
                  "max_guesses": max_guesses, "episodes": episodes, "seed": seed}
    return net, history


def save(net, path):
    torch.save({"state_dict": net.state_dict(), "config": net.config}, path)


class DQNSolver(Solver):
    """Plays greedily with a trained network."""

    name = "dqn"

    def __init__(self, net, words="answers", mask="candidates", features="basic"):
        self.net = net.eval()
        self.space = ActionSpace(WORD_LISTS[words](), mask=mask, features=features)

    @classmethod
    def load(cls, path, mask=None, words=None):
        """`words` replaces the word list the model was trained with, e.g. "allowed"."""
        ckpt = torch.load(path, weights_only=False)
        cfg = ckpt["config"]
        features = cfg.get("features", "basic")
        net = make_net(cfg.get("net", "mlp"), cfg["hidden"], features)
        net.load_state_dict(ckpt["state_dict"])
        solver = cls(net, words=words or cfg["words"], mask=mask or cfg["mask"], features=features)
        solver.config = cfg
        return solver

    def act(self, obs):
        s, m = self.space.observe(obs)
        return self.space.words[greedy(self.net, self.space, s, m)]
