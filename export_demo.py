"""Export games for the demo website in docs/ (no API calls).

    python export_demo.py        # writes docs/data/games.json and docs/data/words.json

Replays the baselines, the DQN models and PPO on the same 50 secret words and
the same lies as the LLM runs (Wordle 6 guesses, Fibble 9, no random first
guess), and adds the saved LLM games from results/llm_runs/ (where a word was
played twice, the same play summarize_llm.py counts).
"""

import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from summarize_llm import pick_play
from wordle_fibble.dqn import DQNSolver
from wordle_fibble.env import FibbleEnv
from wordle_fibble.evaluation import secret_list
from wordle_fibble.fibble_ppo import PPOSolver
from wordle_fibble.filter import CandidateFilter
from wordle_fibble.solvers import RandomSolver, RuleBasedSolver
from wordle_fibble.words import load_allowed, load_answers

OUT = Path("docs")
N_GAMES = 50
GAMES = [("Wordle", 0, 6)] + [(f"Fibble{n}", n, 9) for n in range(1, 6)]
COLOR = "-YG"

# (id, label, how to make the solver). Each solver is made once per game type and
# plays the 50 games in order, exactly as evaluate.py does.
SOLVERS = [
    ("rule_based", "Rule-based baseline", "baseline", lambda f: RuleBasedSolver(f, seed=0)),
    ("random", "Random fitting word", "baseline", lambda f: RandomSolver(f, seed=0)),
    ("dqn_wordle", "DQN, trained on Wordle", "reinforcement learning",
     lambda f: DQNSolver.load("checkpoints/dqn_wordle.pt")),
    ("dqn_letterstats", "Improved DQN (letter statistics)", "reinforcement learning",
     lambda f: DQNSolver.load("checkpoints/dqn_letterstats_seed0.pt")),
    ("ppo", "Targeted PPO", "reinforcement learning",
     lambda f: PPOSolver(f, model_dir="checkpoints/ppo_seed0")),
]
LLMS = [
    ("deepseek_think", "DeepSeek, thinking", "deepseek-flash-think-r5"),
    ("deepseek_nothink", "DeepSeek, no thinking", "deepseek-flash-nothink-r5"),
    ("qwen", "Qwen 2.5 7B", "qwen2.5-7b-r5"),
]


def line(colors):
    return "".join(COLOR[int(c)] for c in colors)


def play(solver, secrets, n_lies, max_guesses):
    env = FibbleEnv(n_lies=n_lies, max_guesses=max_guesses)
    games = []
    for i, secret in enumerate(secrets):
        env.reset(secret=secret, seed=i)
        solver.reset()
        obs = env.observation()
        while not env.done:
            obs, _, _ = env.step(solver.act(obs))
        games.append({"guesses": env.guesses, "shown": [line(c) for c in env.shown_history],
                      "truth": [line(c) for c in env.true_history], "won": env.won})
    return games


def short(text, limit=220):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."


def llm_games(run, game, max_guesses, secrets):
    path = Path("results/llm_runs") / f"{run}_{game}_g{max_guesses}.jsonl"
    plays = defaultdict(list)
    with open(path) as f:
        for row in map(json.loads, f):
            plays[row["index"]].append(row)
    games = []
    for i, secret in enumerate(secrets):
        row = pick_play(plays[i])
        assert row["secret"] == secret, (path, i)
        notes = []
        for turn in row["turns"]:
            if turn.get("fallback"):
                notes.append("No valid guess after the retries, so the filter picked this word.")
            else:
                notes.append(short(turn["replies"][-1]) if turn.get("replies") else "")
        games.append({"guesses": row["guesses"], "shown": row["shown"], "truth": row["truth"],
                      "won": row["won"], "notes": notes})
    return games


def main():
    secrets = secret_list(N_GAMES, seed=0)
    candidate_filter = CandidateFilter()
    data = {"secrets": secrets, "games": [g for g, _, _ in GAMES],
            "max_guesses": {g: m for g, _, m in GAMES},
            "solvers": [{"id": s, "label": label, "kind": kind, "llm": False} for s, label, kind, _ in SOLVERS]
            + [{"id": s, "label": label, "kind": "LLM (saved game)", "llm": True} for s, label, _ in LLMS],
            "plays": {}}
    for game, n_lies, max_guesses in GAMES:
        plays = {}
        for sid, _, _, make in SOLVERS:
            plays[sid] = play(make(candidate_filter), secrets, n_lies, max_guesses)
        for sid, _, run in LLMS:
            plays[sid] = llm_games(run, game, max_guesses, secrets)
        data["plays"][game] = plays
        wins = "  ".join(f"{sid} {np.mean([g['won'] for g in p]):.0%}" for sid, p in plays.items())
        print(f"{game:<8} {wins}")

    (OUT / "data").mkdir(parents=True, exist_ok=True)
    with open(OUT / "data" / "games.json", "w") as f:
        json.dump(data, f, separators=(",", ":"))
    with open(OUT / "data" / "words.json", "w") as f:
        json.dump({"answers": load_answers(), "allowed": load_allowed()}, f, separators=(",", ":"))
    (OUT / "figures").mkdir(exist_ok=True)
    for png in Path("results/figures").glob("*.png"):
        shutil.copy(png, OUT / "figures" / png.name)
    print(f"wrote {OUT / 'data'} and {OUT / 'figures'}")


if __name__ == "__main__":
    main()
