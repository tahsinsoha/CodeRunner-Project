"""Comparison figures for the report and the slides (task 7).

    python make_figures.py           # writes results/figures/*.png
    python make_figures.py --report  # one-column versions for report/figures/

Reads only the CSV files in results/ and checkpoints/, so it needs no training
and no API calls. A figure whose CSV files are missing is skipped.
"""

import argparse
import csv
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path("results")
OUT = RESULTS / "figures"
GAMES = ["Wordle", "Fibble1", "Fibble2", "Fibble3", "Fibble4", "Fibble5"]

# Chusap et al. (2025), Table IV. Our notes have the paper's DQN only for these games.
PAPER_TARGETED_RL = dict(zip(GAMES, [99.4, 96.9, 84.5, 49.0, 38.6, 61.1]))
PAPER_DQN = {"Wordle": 99.8, "Fibble1": 56.82, "Fibble3": 0.27}

# (label, solver names in the CSV files, color, line style). Several names = training seeds.
OURS = [
    ("Rule-based baseline", ["rule_based"], "black", "-"),
    ("Random fitting word", ["random"], "0.6", "-"),
    ("DQN, trained on Wordle", ["dqn_wordle", "dqn_wordle_seed1", "dqn_wordle_seed2"], "tab:blue", "-"),
    ("DQN + letter statistics", ["dqn_letterstats_seed0", "dqn_letterstats_seed1",
                                 "dqn_letterstats_seed2"], "tab:purple", "-"),
    ("Targeted PPO", ["ppo_seed0", "ppo_seed1", "ppo_seed2"], "tab:orange", "-"),
]
LLMS = [
    ("DeepSeek, thinking (model alone)", ["deepseek-flash-think-r5"], "tab:green", "--"),
    ("DeepSeek, no thinking (model alone)", ["deepseek-flash-nothink-r5"], "yellowgreen", "--"),
    ("Qwen 2.5 7B (model alone)", ["qwen2.5-7b-r5"], "tab:brown", "--"),
]


def read(*names, column="win_rate"):
    """{(solver, game): win %} from the CSV files that exist; the first file wins."""
    table = {}
    for name in names:
        path = RESULTS / name
        if not path.exists():
            continue
        with open(path) as f:
            for row in csv.DictReader(f):
                table.setdefault((row["solver"], row["game"]), 100 * float(row[column]))
    return table


def series(table, members, games):
    """Mean, low and high over the members (training seeds) found for each game."""
    mean, low, high = [], [], []
    for game in games:
        vals = [table[(m, game)] for m in members if (m, game) in table]
        mean.append(np.mean(vals) if vals else np.nan)
        low.append(min(vals) if vals else np.nan)
        high.append(max(vals) if vals else np.nan)
    return np.array(mean), np.array(low), np.array(high)


def plot_solvers(ax, table, solvers, games):
    x = np.arange(len(games))
    for label, members, color, style in solvers:
        mean, low, high = series(table, members, games)
        if np.isnan(mean).all():
            continue
        n_seeds = max(sum((m, g) in table for m in members) for g in games)
        if n_seeds > 1:
            label += f" ({n_seeds} seeds)"
            ax.fill_between(x, low, high, color=color, alpha=0.15, linewidth=0)
        ax.plot(x, mean, style, color=color, marker="o", markersize=4, label=label)
    ax.set_xticks(x, games)
    ax.set_ylim(-2, 102)
    ax.set_ylabel("Win rate (%)")
    ax.grid(axis="y", alpha=0.3)


def plot_paper(ax, games, dqn=True):
    x = np.arange(len(games))
    ax.plot(x, [PAPER_TARGETED_RL[g] for g in games], ":", color="tab:red", marker="s",
            markersize=4, label="Paper: targeted RL (Table IV)")
    if dqn:
        xs = [i for i, g in enumerate(games) if g in PAPER_DQN]
        ax.plot(xs, [PAPER_DQN[games[i]] for i in xs], "x", color="tab:red", markersize=8,
                markeredgewidth=2, label="Paper: DQN (Table IV)")


def legend_below(fig, ax, ncol=2):
    """Legend under the plot, sized for one column of the report."""
    ax.legend(fontsize=6, ncol=ncol, loc="upper center", bbox_to_anchor=(0.5, -0.12),
              frameon=False, handlelength=2.5, columnspacing=1)


def paper_setting(report=False):
    table = read("ppo_paper_setting_wordle.csv", "ppo_paper_setting_fibble.csv",
                 "dqn_paper_setting_wordle.csv", "dqn_paper_setting_fibble.csv")
    if not table:
        return None
    fig, ax = plt.subplots(figsize=(3.4, 2.0) if report else (11, 4.8))
    plot_solvers(ax, table, OURS, GAMES)
    plot_paper(ax, GAMES)
    if report:
        legend_below(fig, ax)
        return fig
    ax.set_title("Paper's setting: 500 games, 9 guesses, random first guess in Fibble")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    return fig


def same50(report=False):
    table = read("same50_baselines_dqn_6guesses.csv", "same50_baselines_dqn_9guesses.csv",
                 "same50_ppo_6guesses.csv", "same50_ppo_9guesses.csv")
    table.update(read("llm_results.csv", column="win_rate_llm_only"))
    if not table:
        return None
    solvers = [s for s in OURS if s[0] != "DQN + letter statistics"]
    fig, ax = plt.subplots(figsize=(3.4, 2.0) if report else (11, 4.8))
    plot_solvers(ax, table, solvers + LLMS, GAMES)
    if report:
        legend_below(fig, ax)
        return fig
    ax.set_title("Same 50 secret words for every solver (Wordle 6 guesses, Fibble 9)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    return fig


def word_list_size(report=False):
    small = read("ppo_paper_setting_fibble.csv", "dqn_paper_setting_fibble.csv")
    large = read("paper_setting_allowed_baselines_dqn.csv", "paper_setting_allowed_ppo.csv")
    if not large:
        return None
    games = GAMES[1:]
    solvers = [s for s in OURS if s[0] != "DQN + letter statistics"]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.85) if report else (11, 4.4), sharey=True)
    for ax, table, title in [(axes[0], small, "2,315 possible secrets (answer list, ours)"),
                             (axes[1], large, "12,972 possible secrets (all allowed words)")]:
        plot_solvers(ax, table, solvers, games)
        plot_paper(ax, games, dqn=False)
        if report:
            ax.set_xticks(range(len(games)), [g.replace("Fibble", "F") for g in games])
            title = title.split(" (")[0]
        ax.set_title(title, fontsize=7 if report else 10)
    axes[1].set_ylabel("")
    if report:
        fig.legend(*axes[0].get_legend_handles_labels(), fontsize=6, ncol=2,
                   loc="lower center", frameon=False, handlelength=2.5, columnspacing=1)
        fig.subplots_adjust(bottom=0.33)
        return fig
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Why our solvers beat the paper's: the list of possible secret words "
                 "(paper's setting, 500 games)", fontsize=11)
    return fig


def dqn_training():
    runs = [("DQN, trained on Wordle (6 guesses)", "dqn_wordle*", "tab:blue"),
            ("DQN + letter statistics (Wordle and Fibble1-5, 9 guesses)", "dqn_letterstats_seed*",
             "tab:purple")]
    panels = []
    for title, pattern, color in runs:
        paths = sorted(Path("checkpoints").glob(f"{pattern}.csv"))
        if paths:
            panels.append((title, paths, color))
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4), squeeze=False)
    for ax, (title, paths, color) in zip(axes[0], panels):
        for i, path in enumerate(paths):
            with open(path) as f:
                rows = list(csv.DictReader(f))
            ep = [int(r["episode"]) for r in rows]
            ax.plot(ep, [100 * float(r["win_rate"]) for r in rows], color=color,
                    alpha=1 - 0.25 * i, label=path.stem)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Training games")
        ax.set_ylabel("Training win rate (%), with exploration")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Exploration picks random words that fit, so training starts at the "
                 "random baseline's win rate", fontsize=10)
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true",
                        help="one-column versions of the report's figures, in report/figures/")
    report = parser.parse_args().report
    out = Path("report/figures") if report else OUT
    out.mkdir(parents=True, exist_ok=True)
    makers = [("paper_setting_win_rates", paper_setting), ("same50_all_solvers", same50),
              ("word_list_size", word_list_size)]
    if not report:
        makers.append(("dqn_training", dqn_training))
    for name, make in makers:
        if report:
            plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                                 "ytick.labelsize": 6})
        fig = make(report) if report else make()
        if fig is None:
            print(f"skipped {name}: no results yet")
            continue
        if not (report and name == "word_list_size"):
            fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=300 if report else 200,
                    bbox_inches="tight" if report else None, pad_inches=0.02)
        plt.close(fig)
        print(f"wrote {out / name}.png")


if __name__ == "__main__":
    main()
