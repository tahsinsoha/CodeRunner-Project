"""Train the targeted Fibble PPO solver, one model per number of lies.

    python train_ppo.py                              # Wordle + Fibble1-5, 100k steps each
    python train_ppo.py --lies 1 --steps 20000       # quick run
    python train_ppo.py --workers 6 --seed 1         # six models in parallel, another seed
    python train_ppo.py --candidates allowed

Writes checkpoints/ppo_seed{S}/ppo_lies{N}.pt and
results/ppo_train/seed{S}_lies{N}.csv (one row per rollout: mean return,
win rate, mean guesses). Defaults follow the paper:
9 guesses, a random first guess in Fibble (not in Wordle), 100,000 time steps.
Then evaluate with:  python evaluate.py --solvers rule_based --ppo checkpoints/ppo_seed0 --guesses 9
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from wordle_fibble.fibble_ppo import FibbleTask, model_path, save_model, train_ppo
from wordle_fibble.filter import CandidateFilter
from wordle_fibble.word_scorer import WordScorer
from wordle_fibble.words import load_allowed


def train_one(n_lies, args):
    torch.set_num_threads(1)
    candidate_filter = CandidateFilter(load_allowed() if args.candidates == "allowed" else None)
    opener = n_lies > 0 and not args.no_opener
    task = FibbleTask(n_lies, max_guesses=args.guesses, opener=opener,
                      scorer=WordScorer(candidate_filter=candidate_filter), seed=args.seed * 100 + n_lies)
    model = train_ppo(task, total_steps=args.steps, seed=args.seed * 100 + n_lies,
                      log_path=Path(args.log_dir) / f"seed{args.seed}_lies{n_lies}.csv")
    config = {"n_lies": n_lies, "max_guesses": args.guesses, "opener": opener,
              "obs_dim": task.obs_dim, "steps": args.steps, "seed": args.seed,
              "candidates": args.candidates, "n_candidates": len(candidate_filter.words)}
    out = args.out or f"checkpoints/ppo_seed{args.seed}"
    path = model_path(out, n_lies)
    save_model(model, path, config)
    return f"saved {path}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lies", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--guesses", type=int, default=9)
    p.add_argument("--no-opener", action="store_true", help="no random first guess in Fibble either")
    p.add_argument("--candidates", choices=["answers", "allowed"], default="answers",
                   help="word list for the DictionaryWeight >= 0.5 filter")
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=1, help="models to train at the same time")
    p.add_argument("--out", default=None, help="model folder (default checkpoints/ppo_seed{seed})")
    p.add_argument("--log-dir", default="results/ppo_train")
    args = p.parse_args()

    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            for msg in pool.map(train_one, args.lies, [args] * len(args.lies)):
                print(msg)
    else:
        for n in args.lies:
            print(train_one(n, args))


if __name__ == "__main__":
    main()
