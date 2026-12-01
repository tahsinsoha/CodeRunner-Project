"""Targeted Fibble RL solver (paper Section IV), with PPO written in PyTorch.

The paper used Stable-Baselines3; we write PPO ourselves. Pieces:

- `FibbleTask`: the RL environment. Observation = the paper's "board"
  (9 x 5 colors, unplayed rows padded) + "alphabet" (last color of each
  letter), with -1/0/1/2 scaled to 0..1. A fixed 9-row board lets one model
  play with any guess limit up to 9 (6 for Wordle, 9 for Fibble). Action = 5 real numbers mapped to the paper's
  weight ranges. Rewards = the paper's Equations 1-3.
- `ActorCritic` + `train_ppo`: clipped PPO with GAE, SB3-style defaults.
- `PPOSolver`: plays with a trained policy (mean action), usable in evaluate.py.
"""

import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .env import FibbleEnv
from .feedback import GREEN, YELLOW
from .filter import CandidateFilter
from .solvers import Solver
from .word_scorer import Weights, WordScorer

ACT_DIM = 5
BOARD_ROWS = 9  # the paper's 9 x 5 board
OBS_DIM = BOARD_ROWS * 5 + 26
MAX_LOG2_WEIGHT = 4  # color weights range over 2^-4 .. 2^4 = 1/16 .. 16


def obs_vector(obs):
    """Flatten board (padded to 9 rows) + alphabet into floats in [0, 1] (-1 unseen -> 0)."""
    rows = np.asarray(obs["board"])
    if rows.shape[0] > BOARD_ROWS:
        raise ValueError(f"the board has {rows.shape[0]} rows; the models support at most {BOARD_ROWS} guesses")
    board = np.full((BOARD_ROWS, 5), -1, dtype=np.float32)
    board[: rows.shape[0]] = rows
    board = (board.ravel() + 1) / 3
    alphabet = (obs["alphabet"].astype(np.float32) + 1) / 3
    return np.concatenate([board, alphabet])


def action_to_weights(action):
    """Unbounded policy output -> Weights in the paper's ranges.

    Color weights use 16**tanh(a), so 1 is the middle and 1/16..16 is spread
    evenly on a log scale. Gaussian and Dictionary weights use a sigmoid.
    """
    a = np.asarray(action, dtype=np.float64)
    green, yellow, gray = 2.0 ** (MAX_LOG2_WEIGHT * np.tanh(a[:3]))
    gaussian, dictionary = 1 / (1 + np.exp(-a[3:]))
    return Weights(green, yellow, gray, gaussian, dictionary)


def progress_reward(feedback, n_guesses):
    """Equation 1: greens + 0.3 * yellows over the last 3 lines, / min(15, 5 * guesses)."""
    last = np.asarray(feedback[-3:])
    greens = int((last == GREEN).sum())
    yellows = int((last == YELLOW).sum())
    return (greens + 0.3 * yellows) / min(15, 5 * n_guesses)


class FibbleTask:
    """One game = one episode; one step = one guess chosen by the scorer."""

    def __init__(self, n_lies, max_guesses=9, opener=None, scorer=None, seed=None):
        # Paper: Fibble games start with one random guess; Wordle does not.
        opener = n_lies > 0 if opener is None else opener
        self.env = FibbleEnv(n_lies=n_lies, max_guesses=max_guesses,
                             initial_random_guess=opener, seed=seed)
        self.scorer = scorer or WordScorer()
        self.n_lies = n_lies
        self.obs_dim = OBS_DIM

    def reset(self, secret=None):
        self.obs = self.env.reset(secret=secret)
        return obs_vector(self.obs)

    def step(self, action):
        w = action_to_weights(action)
        guess = self.scorer.choose(self.obs["guesses"], self.obs["feedback"], self.n_lies, w)
        self.obs, done, info = self.env.step(guess)
        if done:
            reward = 1.0 + self.env.guesses_left if self.env.won else -1.0  # Eq. 2, Eq. 3
        else:
            reward = progress_reward(self.obs["feedback"], len(self.obs["guesses"]))  # Eq. 1
        info = {**info, "guess": guess, "weights": w}
        return obs_vector(self.obs), reward, done, info


def _mlp(inp, out, hidden):
    layers = nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                           nn.Linear(hidden, out))
    for m in layers:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
            nn.init.zeros_(m.bias)
    return layers


class ActorCritic(nn.Module):
    """Separate 64-64 tanh networks for the policy mean and the value."""

    def __init__(self, obs_dim, act_dim=ACT_DIM, hidden=64):
        super().__init__()
        self.pi = _mlp(obs_dim, act_dim, hidden)
        self.v = _mlp(obs_dim, 1, hidden)
        nn.init.orthogonal_(self.pi[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.v[-1].weight, gain=1.0)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def dist(self, obs):
        return torch.distributions.Normal(self.pi(obs), self.log_std.exp())

    def value(self, obs):
        return self.v(obs).squeeze(-1)


def train_ppo(task, total_steps=100_000, n_steps=2048, batch_size=64, epochs=10, gamma=0.99,
              lam=0.95, clip=0.2, lr=3e-4, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
              seed=0, log_path=None, verbose=True):
    """Clipped PPO (Schulman et al. 2017) on one FibbleTask. Returns the trained model."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ActorCritic(task.obs_dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    obs_buf = np.zeros((n_steps, task.obs_dim), dtype=np.float32)
    act_buf = np.zeros((n_steps, ACT_DIM), dtype=np.float32)
    logp_buf, rew_buf, done_buf, val_buf = (np.zeros(n_steps, dtype=np.float32) for _ in range(4))

    log_rows, start = [], time.perf_counter()
    obs, ep_ret = task.reset(), 0.0
    steps = 0
    while steps < total_steps:
        ep_returns, ep_wins, ep_lens = [], [], []
        for t in range(n_steps):
            with torch.no_grad():
                o = torch.as_tensor(obs).unsqueeze(0)
                d = model.dist(o)
                a = d.sample()
                logp_buf[t] = d.log_prob(a).sum().item()
                val_buf[t] = model.value(o).item()
            obs_buf[t], act_buf[t] = obs, a.squeeze(0).numpy()
            obs, r, done, _ = task.step(act_buf[t])
            rew_buf[t], done_buf[t] = r, done
            ep_ret += r
            if done:
                ep_returns.append(ep_ret)
                ep_wins.append(task.env.won)
                ep_lens.append(len(task.env.guesses))
                obs, ep_ret = task.reset(), 0.0
        steps += n_steps

        # Generalized advantage estimation.
        with torch.no_grad():
            last_val = model.value(torch.as_tensor(obs).unsqueeze(0)).item()
        adv = np.zeros(n_steps, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n_steps)):
            next_val = last_val if t == n_steps - 1 else val_buf[t + 1]
            nonterminal = 1.0 - done_buf[t]
            delta = rew_buf[t] + gamma * next_val * nonterminal - val_buf[t]
            gae = delta + gamma * lam * nonterminal * gae
            adv[t] = gae
        ret = adv + val_buf

        b_obs, b_act = torch.as_tensor(obs_buf), torch.as_tensor(act_buf)
        b_logp, b_adv, b_ret = (torch.as_tensor(x) for x in (logp_buf, adv, ret))
        clip_fracs = []
        for _ in range(epochs):
            for idx in np.array_split(rng.permutation(n_steps), n_steps // batch_size):
                idx = torch.as_tensor(idx)
                d = model.dist(b_obs[idx])
                logp = d.log_prob(b_act[idx]).sum(-1)
                ratio = (logp - b_logp[idx]).exp()
                a_mb = b_adv[idx]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                pi_loss = -torch.min(ratio * a_mb, ratio.clamp(1 - clip, 1 + clip) * a_mb).mean()
                v_loss = ((model.value(b_obs[idx]) - b_ret[idx]) ** 2).mean()
                loss = pi_loss + vf_coef * v_loss - ent_coef * d.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                opt.step()
                clip_fracs.append(((ratio - 1).abs() > clip).float().mean().item())

        row = {
            "steps": steps,
            "episodes": len(ep_returns),
            "mean_return": float(np.mean(ep_returns)) if ep_returns else float("nan"),
            "win_rate": float(np.mean(ep_wins)) if ep_wins else float("nan"),
            "mean_guesses": float(np.mean(ep_lens)) if ep_lens else float("nan"),
            "pi_loss": float(pi_loss.item()),
            "v_loss": float(v_loss.item()),
            "clip_frac": float(np.mean(clip_fracs)),
            "std": float(model.log_std.exp().mean().item()),
            "seconds": round(time.perf_counter() - start, 1),
        }
        log_rows.append(row)
        if verbose:
            print(f"[lies={task.n_lies}] steps {steps:>7}  return {row['mean_return']:6.2f}  "
                  f"win {row['win_rate']:6.1%}  guesses {row['mean_guesses']:.2f}  "
                  f"std {row['std']:.2f}  {row['seconds']}s", flush=True)

    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(log_rows[0]))
            writer.writeheader()
            writer.writerows(log_rows)
    return model


def save_model(model, path, config):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": config}, path)


def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = ActorCritic(ckpt["config"]["obs_dim"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["config"]


def model_path(model_dir, n_lies):
    return Path(model_dir) / f"ppo_lies{n_lies}.pt"


class PPOSolver(Solver):
    """Plays with trained policies: {model_dir}/ppo_lies{N}.pt for each lie count N.

    Uses the policy's mean action (no sampling). Pass the same candidate
    word list the models were trained with.
    """

    name = "ppo"

    def __init__(self, candidate_filter=None, seed=None, model_dir="checkpoints/ppo_seed0"):
        # Mean action, so `seed` is unused; it is accepted to match the other solvers.
        self.filter = candidate_filter or CandidateFilter()
        self.scorer = WordScorer(candidate_filter=self.filter)
        self.model_dir = model_dir
        self.models = {}

    def _model(self, n_lies, obs_dim):
        if n_lies not in self.models:
            model, config = load_model(model_path(self.model_dir, n_lies))
            if config["obs_dim"] != obs_dim:
                raise ValueError(f"model for {n_lies} lies has input size {config['obs_dim']}, "
                                 f"expected {obs_dim}; retrain it with this code")
            if config.get("candidates") and len(self.filter.words) != config["n_candidates"]:
                print(f"warning: model for {n_lies} lies was trained with the "
                      f"'{config['candidates']}' candidate list")
            self.models[n_lies] = model
        return self.models[n_lies]

    def weights(self, obs):
        x = obs_vector(obs)
        model = self._model(obs["n_lies"], x.size)
        with torch.no_grad():
            mean = model.pi(torch.as_tensor(x).unsqueeze(0)).squeeze(0).numpy()
        return action_to_weights(mean)

    def act(self, obs):
        w = self.weights(obs)
        self.last_weights = w
        return self.scorer.choose(obs["guesses"], obs["feedback"], obs["n_lies"], w)
