"""What weights do the trained PPO models actually use?

Plays games with each model and records the five weights it outputs at every
turn. Color weights are averaged on a log scale (geometric mean), since their
range 1/16..16 is centered on 1.

    python ppo_weights.py --ppo checkpoints/ppo_seed0 checkpoints/ppo_seed1 --games 200

Writes results/ppo_weights.csv: one row per model folder and number of lies.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from wordle_fibble.env import FibbleEnv
from wordle_fibble.evaluation import secret_list
from wordle_fibble.fibble_ppo import PPOSolver


def weight_stats(solver, secrets, n_lies, max_guesses, opener, seed=0):
    env = FibbleEnv(n_lies=n_lies, max_guesses=max_guesses, initial_random_guess=opener)
    rows = []
    for game, secret in enumerate(secrets):
        obs = env.reset(secret=secret, seed=seed + game)
        solver.reset()
        while not env.done:
            guess = solver.act(obs)
            rows.append(solver.last_weights.as_tuple())
            obs, _, _ = env.step(guess)
    w = np.array(rows)
    return {
        "turns": len(w),
        "green_geo_mean": float(np.exp(np.log(w[:, 0]).mean())),
        "yellow_geo_mean": float(np.exp(np.log(w[:, 1]).mean())),
        "gray_geo_mean": float(np.exp(np.log(w[:, 2]).mean())),
        "gaussian_mean": float(w[:, 3].mean()),
        "share_turns_filtered": float((w[:, 4] >= 0.5).mean()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ppo", nargs="+", required=True, help="model folders")
    p.add_argument("--lies", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--csv", default="results/ppo_weights.csv")
    args = p.parse_args()

    secrets = secret_list(args.games, seed=args.seed)
    out = []
    for folder in args.ppo:
        solver = PPOSolver(model_dir=folder)
        for n in args.lies:
            # Paper setting: 9 guesses, a random first guess in Fibble only.
            row = {"model": Path(folder).name, "lies": n,
                   **weight_stats(solver, secrets, n, 9, opener=n > 0, seed=args.seed)}
            out.append(row)
            print(", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
