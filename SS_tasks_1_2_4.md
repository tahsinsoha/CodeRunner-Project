# Tasks 1, 2 and 4: Game environment, candidate filter and baselines, Wordle DQN solver (Soha)

This note covers the parts of the proposal I own: the game environment (task 1), the candidate filter and the two baselines (task 2), and the Wordle DQN solver (task 4) with its experiments (the RL side of task 7). It explains how each part works, what the other solvers reuse, the results, and how they compare with the paper. All numbers come from the CSV files in `results/` named under each table.

Short version: the environment, filter and baselines are the base that every solver in the project runs on. The filter turned out to be the most important piece: with it, even a random choice among the words that fit wins 97.4% of Wordle games, and both RL solvers learn only a little on top of it. Over three training seeds the Wordle DQN wins 97.7% of Wordle games (96.0-99.4%; paper: 99.8%). In the paper's Fibble setting it wins about as often as the targeted Fibble PPO solver (within 2 points on Fibble1-4, 3.8 points behind on Fibble5), even though it was only trained on Wordle, and it is far above the paper's DQN (76.7% vs 0.27% on Fibble3). The simple rule-based baseline beats both.

Two additions (section 4.2 and section 5): an **improved DQN** that also sees how common each letter is among the words that still fit, and scores every letter with one small shared network. One model plays all six games and wins 87.2 / 78.6 / 93.9% on Fibble3-5 (3 seeds), 8 to 15 points above both paper-style RL solvers and within 3 to 5 points of the rule-based baseline. And with all 12,972 allowed words as possible secrets, both paper-style RL solvers drop to the paper's numbers or below, so the word list, not better RL, explains why our results are higher than the paper's.

---

## 1. What was built

| File | What it does |
|---|---|
| `wordle_fibble/words.py` | Loads the 2,315 answers and 12,972 allowed guesses, and turns words into letter indices for fast NumPy code. |
| `wordle_fibble/feedback.py` | Wordle colors with the official rule for repeated letters (`score`, and a vectorized `score_many`), and `apply_lies` for Fibble. |
| `wordle_fibble/env.py` | The game (`FibbleEnv`): Wordle and Fibble with 0 to 5 lies per line, any guess limit, and an optional random first guess. |
| `wordle_fibble/filter.py` | The lie-aware candidate filter (`CandidateFilter`, `is_consistent`). |
| `wordle_fibble/solvers.py` | The solver interface and the random and rule-based baselines. |
| `wordle_fibble/evaluation.py` | `secret_list` and `evaluate`: the same secret words and the same lies for every solver. |
| `wordle_fibble/dqn.py` | The DQN solver: network, observation encoding, replay buffer, training loop and `DQNSolver`. |
| `train_dqn.py` | Trains a DQN and saves the model and its training curve. |
| `evaluate.py` | Runs any set of solvers on Wordle and Fibble1-5 and saves a CSV. |
| `make_figures.py` | Draws the comparison charts in `results/figures/` from the CSV files. |
| `play.py` | Play in the terminal, or watch a bot play. |
| `tests/test_env.py`, `tests/test_filter.py`, `tests/test_dqn.py` | 29 tests (59 test cases with their parameters). |
| `checkpoints/dqn_wordle.pt`, `dqn_wordle_seed1.pt`, `dqn_wordle_seed2.pt`, `dqn_fibble1.pt` | The paper-style DQN models (Wordle with 3 seeds, Fibble1 with 1), with their training curves next to them (`.csv`). |
| `checkpoints/dqn_letterstats_seed{0,1,2}.pt`, `dqn_letterstats_mlp_seed0.pt` | The improved DQN (3 seeds) and the same inputs with the plain network, for comparison. |

### What the other solvers reuse

| Used by | What it uses |
|---|---|
| PPO solver (`fibble_ppo.py`, `word_scorer.py`) | The environment, the feedback colors, the filter (when the dictionary weight is 0.5 or more) and the solver interface |
| LLM solver (`llm_solver.py`, `llm_runner.py`) | The environment, the filter for the retry check and for the fallback guess, and the solver interface |
| All results tables | `secret_list`, so every solver plays the same words; `evaluate` for the baselines, the DQN and PPO |

---

## 2. Game environment (task 1)

- **Colors**: gray, yellow and green, with the official rule for repeated letters: greens first, then yellows from left to right, and never more marks than the letter appears in the secret.
- **Lies**: in every line that is not a win, exactly N different tiles are switched to one of the two other colors, picked at random, so a lie is always a wrong color. N = 0 is Wordle, 1 is the original Fibble, and 2-5 are Fibble2-Fibble5.
- A winning line is always shown truthfully, since the game ends there.
- **Guess limit**: any number (the paper uses 6, 8 or 9).
- **Random first guess**: original Fibble starts with one random guess; it can be switched on and uses up one turn.
- **Invalid words** raise an error without using up a turn, so a solver (for example the LLM) can try again.
- **What solvers see**: the guesses, the shown colors, the last color shown for each letter, the guesses left and the number of lies. The true colors and the lie positions are kept separately for analysis; the LLM logs use them to show the truth next to each line.
- **Seeds**: the same seed gives the same game, which is what lets every solver face the same secrets and the same lies.

The tests check that the word lists match the paper's counts, the colors (including repeated letters, for example SPEED against ABIDE), that every line has exactly N lies, that a win ends the game and is shown truthfully, the guess limit, invalid guesses, the random first guess, the observation arrays, and that the same seed gives the same game.

---

## 3. Candidate filter and baselines (task 2)

### The filter

A word could still be the secret if, for every line so far, its true colors differ from the shown colors in exactly N tiles, where N is the number of lies. With N = 0 this is the usual Wordle rule. Words already guessed are ruled out. The filter is vectorized: each line scores all remaining words at once with NumPy, so a 500-game run of a baseline takes about 0.5 to 2 seconds.

By default the possible secrets are the 2,315 answers. `--candidates allowed` uses all 12,972 allowed words instead (section 6 shows why this matters). The filter relies on knowing the exact number of lies per line, which the game's rules tell the player.

### The baselines

- **Random**: guesses a random word that still fits the feedback.
- **Rule-based**: guesses the fitting word made of the most common letters. Each word scores how common each of its letters is at that position among the remaining candidates, plus how many candidates contain each of its letters. Ties go to the alphabetically first word.

The tests check that the secret always survives the filter (0 to 5 lies), that the fast filter agrees with the word-by-word check, that guessed words are removed, that the filter narrows Wordle quickly, that both baselines play valid games and solve Wordle, and that the rule-based baseline always plays the same way.

---

## 4. Wordle DQN solver (task 4)

### 4.1 How it works

Choosing among thousands of words directly would need thousands of outputs. As in the paper, the network instead outputs one value per letter per position: 5 x 26 = 130 values. A word's value is the sum of its five letter values, and the agent plays the highest-valued word it is allowed to pick.

| | Paper | Ours |
|---|---|---|
| Output | 5 x 26 = 130 values, a letter for each position | Same; a word's value is the sum of its five letter values |
| Observation | Guesses left, which letters are known or present, and a 26 x 5 x 2 coloring array | The same three parts plus the number of lies (314 numbers). Each entry counts how often that evidence was seen, so repeated evidence adds up, which matters when some colors are lies |
| Algorithm | DQN from Stable-Baselines3 | Double DQN written in PyTorch |

- **Which words it may pick**: by default only words that fit the feedback, using the filter (`mask="candidates"`). With `mask="unguessed"` it may pick any word not guessed yet, so it has to learn the rules itself.
- **Reward**: -1 per guess, +10 for a win, -10 for a loss.

| Setting | Value |
|---|---|
| Network | Two hidden layers of 256 units (ReLU) |
| Training length | 20,000 games per model |
| Exploration | Epsilon from 1.0 down to 0.05 over the first 10,000 games |
| Replay buffer | 100,000 steps; learning starts after 2,000 |
| Updates | Batch 256, Adam with learning rate 5e-4, gamma 0.99, Huber loss, gradient clipping at 10 |
| Target network | Copied every 1,000 steps; Double DQN targets |

Models trained, each on one laptop CPU core:

- `dqn_wordle.pt` (seed 0), `dqn_wordle_seed1.pt`, `dqn_wordle_seed2.pt`: Wordle with 6 guesses, 13-15 minutes each.
- `dqn_fibble1.pt`: Fibble1 with 9 guesses, 16 minutes.

### 4.2 Improved DQN: letter statistics and a shared letter network

The paper-style DQN only counts the colors each letter has been shown. It never sees which letters are common among the words that still fit, which is exactly what the rule-based baseline uses. The improved model (`--features letter_stats --net shared`) changes two things and keeps everything else (130 letter values, a word's value is the sum of its letters, Double DQN, the same reward and settings):

- **Inputs**: the same 314 numbers plus the rule-based solver's statistics over the words that still fit: the share of those words with each letter at each position (5 x 26), the share containing each letter (26), and how many words still fit (log scale).
- **Network**: instead of one network with 130 outputs, one small network (two layers of 32 units) is applied to every (position, letter). For a letter at a position it sees that letter's two statistics, its four evidence counts, the guesses left, the number of lies and how many words still fit. What it learns for one letter therefore carries over to all the others.
- **Training**: one model for every game. Games cycle through Wordle and Fibble1-5 in the paper's setting (9 guesses, random first guess in Fibble), 20,000 games in total, the same as the Wordle DQN. Three seeds, 45 minutes each.

With the same new inputs but the plain 130-output network (`dqn_letterstats_mlp_seed0.pt`), the DQN barely improves (section 5), so the shared network is what makes the difference.

---

## 5. Results

Every run below plays 500 games on the same secret words (`secret_list(500, seed=0)`) with the same lies for every solver. Mean guesses count a loss as the full guess limit.

### 6 guesses

From `results/baselines_6guesses.csv` and `results/dqn_6guesses.csv`.

| Win % | Wordle | Fibble1 | Fibble2 | Fibble3 | Fibble4 | Fibble5 |
|---|---|---|---|---|---|---|
| Rule-based | 99.8 | 96.6 | 60.8 | 16.6 | 13.4 | 53.4 |
| Random | 97.4 | 86.2 | 50.4 | 13.4 | 12.4 | 36.4 |
| **DQN, trained on Wordle** | **99.4** | 84.6 | 43.0 | 16.2 | 12.6 | 36.0 |
| DQN, trained on Fibble1 | 98.6 | 84.6 | 44.2 | 15.2 | 9.8 | 32.6 |

Mean guesses on Wordle: rule-based 3.63, DQN 4.08, random 4.19.

The DQN rows are seed 0. Over three training seeds the Wordle DQN wins 99.4, 97.6 and 96.0% of Wordle games with 6 guesses (mean 97.7%, mean guesses 4.08, 3.86 and 4.48), from `results/dqn_wordle_seeds_6guesses.csv`. So seed 0 was the best run, and on average the DQN is about level with the random baseline (97.4%).

### 9 guesses

From `results/baselines_9guesses.csv` and `results/dqn_9guesses.csv`.

| Win % | Wordle | Fibble1 | Fibble2 | Fibble3 | Fibble4 | Fibble5 |
|---|---|---|---|---|---|---|
| Rule-based | 100 | 100 | 99.4 | 91.0 | 81.4 | 98.0 |
| Random | 100 | 100 | 99.6 | 81.2 | 74.2 | 84.8 |
| DQN, trained on Wordle | 100 | 99.8 | 96.8 | 77.0 | 66.8 | 83.8 |
| DQN, trained on Fibble1 | 100 | 99.8 | 95.4 | 74.0 | 61.8 | 80.6 |

### The paper's setting, next to PPO and the paper

9 guesses, with a random first guess in Fibble but not in Wordle: the same setting `LP_task_5.md` uses for PPO. From `results/dqn_paper_setting_wordle.csv`, `results/dqn_paper_setting_fibble.csv` and `results/ppo_paper_setting_*.csv`. Three-seed rows show the mean, with the lowest and highest seed in brackets. Chart: `results/figures/paper_setting_win_rates.png`.

| Win % | Wordle | Fibble1 | Fibble2 | Fibble3 | Fibble4 | Fibble5 |
|---|---|---|---|---|---|---|
| **Improved DQN (letter statistics, shared network), 3 seeds** | **100** | **100** | **99.3** (98.8-99.6) | **87.2** (86.8-87.8) | **78.6** (77.8-79.8) | **93.9** (93.6-94.2) |
| Same inputs, plain network (1 seed) | 100 | 100 | 96.0 | 78.0 | 69.2 | 84.8 |
| DQN, trained on Wordle, 3 seeds | 100 | 99.7 (99.2-100) | 96.8 (95.8-97.4) | 76.7 (75.8-77.2) | 63.8 (63.2-64.6) | 82.1 (79.6-85.8) |
| DQN, trained on Fibble1 (1 seed) | 100 | 99.8 | 97.0 | 76.8 | 65.4 | 81.4 |
| PPO, targeted Fibble solver, 3 seeds | 100 | 100 | 96.9 (96.4-97.2) | 76.5 (73.6-80.4) | 65.5 (61.8-68.0) | 85.9 (84.4-88.0) |
| Random baseline | 100 | 100 | 97.8 | 80.6 | 70.4 | 83.8 |
| Rule-based baseline | 100 | 100 | 99.8 | 90.2 | 83.6 | 97.2 |
| Paper, DQN (Table IV) | 99.8 | 56.82 | - | 0.27 | - | - |
| Paper, targeted RL (Table IV) | 99.4 | 96.9 | 84.5 | 49.0 | 38.6 | 61.1 |

Our notes only have the paper's DQN numbers for Wordle, Fibble1 and Fibble3; the rest are in its Table IV.

Mean guesses (losses counted as 9), Wordle and Fibble1-5:

| | Wordle | Fibble1 | Fibble2 | Fibble3 | Fibble4 | Fibble5 |
|---|---|---|---|---|---|---|
| Improved DQN, 3 seeds | 3.73 | 4.84 | 6.32 | 7.79 | 7.90 | 6.60 |
| DQN, trained on Wordle, 3 seeds | 4.07 | 5.20 | 6.61 | 7.98 | 8.11 | 7.17 |
| PPO, 3 seeds | 4.10 | 5.18 | 6.66 | 7.95 | 8.11 | 7.03 |
| Rule-based baseline | 3.63 | 4.73 | 6.19 | 7.76 | 7.91 | 6.47 |

### With all 12,972 allowed words as possible secrets

The paper's setting again, but every solver treats all 12,972 allowed words as possible secrets (`--candidates allowed`), closer to the paper's 5,757-word list. The models are the ones above, trained with the 2,315 answers. From `results/paper_setting_allowed_baselines_dqn.csv` and `results/paper_setting_allowed_ppo.csv`; chart: `results/figures/word_list_size.png`.

| Win % | Fibble1 | Fibble2 | Fibble3 | Fibble4 | Fibble5 |
|---|---|---|---|---|---|
| DQN, trained on Wordle, 3 seeds | 97.1 | 77.5 | 32.9 | 27.1 | 49.7 |
| PPO, 3 seeds | 97.6 | 76.9 | 36.8 | 28.0 | 61.0 |
| Random baseline | 98.6 | 85.0 | 37.2 | 35.8 | 63.2 |
| Rule-based baseline | 99.8 | 96.2 | 51.8 | 39.8 | 77.8 |
| Paper, targeted RL (Table IV) | 96.9 | 84.5 | 49.0 | 38.6 | 61.1 |

### Charts

`python make_figures.py` writes four charts to `results/figures/`: the paper's setting above, the same 50 words with the LLMs (`same50_all_solvers.png`), the word-list comparison, and the DQN training curves (`dqn_training.png`).

The DQN on the same 50 words the LLMs played is in `results/same50_baselines_dqn_*.csv` and in section 5 of `LP_task_6.md`.

---

## 6. What I found

1. **The filter does most of the work.** With the filter, picking a random fitting word already wins 97.4% of Wordle games. The DQN's training curve shows the same thing: it won 98.8% of its training games at the very start, while it was still exploring at random almost all the time (epsilon 0.95), and 98.0% at the end (`checkpoints/dqn_wordle.csv`). Training improves it little or not at all: over three seeds it wins 97.7% of Wordle games with 6 guesses, about level with the random baseline (97.4%) and below the rule-based one (99.8%, 3.63 guesses).
2. **Without the filter, the DQN did not learn.** With `mask="unguessed"` on a small set of secret words, its training win rate stayed between 0% and 0.9% for 19,000 games (`logs/dqn_wordle_nofilter_small.log`), and the run was stopped at 19,000 of the planned 40,000 games. The most likely reason is that a reward of -1 per guess plus a win or loss at the end gives too little signal to learn Wordle's rules from in this many games.
3. **The Wordle DQN plays Fibble about as well as the targeted Fibble PPO.** In the paper's setting, the DQN trained only on Wordle (mean of 3 seeds) wins within 2 points of PPO (mean of 3 seeds) on Fibble1-4, for example 63.8% vs 65.5% on Fibble4; on Fibble5 PPO is 3.8 points ahead (85.9% vs 82.1%). The seeds of each solver differ by up to 6 points, so these gaps are small. `LP_task_5.md` noticed this on the same 50 words; these runs confirm it in the paper's setting. Training the DQN on Fibble1 did not help either. So the paper's main RL result, that a solver built for lies beats a Wordle solver on Fibble, does not show up once both solvers use the lie-aware filter. Both trail the rule-based baseline from Fibble2 on, and even the random fitting word on Fibble2-4.
4. **What the paper-style RL solvers lack is the letter statistics of the words that still fit, and a way to use them.** Adding those statistics and scoring every letter with one shared network (section 4.2) raises the DQN to 87.2 / 78.6 / 93.9% on Fibble3-5 (3 seeds), 8 to 15 points above both paper-style RL solvers and above the random baseline from Fibble2 on. It uses fewer guesses too: 3.73 on Wordle against 4.07 for the Wordle DQN and 4.10 for PPO. The same inputs with the plain 130-output network give only 78.0 / 69.2 / 84.8%. A plain network has to learn the value of each of the 130 letter-position pairs separately; the shared network learns one rule for all of them. The improved DQN is still 3 to 5 points below the rule-based baseline on Fibble3-5, so it learns most, but not all, of what that hand-written rule does.
5. **Our solvers beat the paper's because of the word list, not better RL.** Our DQN is far above the paper's on Fibble (100% vs 56.82% on Fibble1, 76.7% vs 0.27% on Fibble3) while matching it on Wordle. It only picks words that fit the feedback given the number of lies, and our list of possible secrets is smaller (the 2,315 answers; the paper describes a 5,757-word list). With all 12,972 allowed words as possible secrets, both paper-style RL solvers drop to the paper's targeted RL numbers or below (PPO 36.8 / 28.0 / 61.0% on Fibble3-5, the DQN 32.9 / 27.1 / 49.7%, the paper 49.0 / 38.6 / 61.1%). At every number of lies, the paper's result lies between our results with the 2,315-word and the 12,972-word list, as expected for a list size in between.
6. **The guess limit matters as much as the solver.** With 6 guesses, no solver wins more than 16.6% on Fibble3 or Fibble4. With 9 guesses, the same solvers win 62-91%.
7. **Fibble5 is easier than Fibble4 for every solver**, for example 98.0% vs 81.4% for the rule-based baseline with 9 guesses. When all five tiles lie, every color shown is known to be wrong, which tells the player more than one hidden true tile among four lies.

---

## 7. Limits

- The Wordle DQN and the improved DQN have 3 training seeds each, like PPO; the Fibble1 DQN and the plain-network comparison have one.
- 20,000 training games per model and no tuning of the DQN settings.
- The improved DQN is our extension, not part of the paper: it uses the rule-based solver's statistics as inputs.
- Every solver is trained and tested on the same 2,315 answers, as in the rest of the project. The 12,972-word comparison reuses models trained on the 2,315 answers.
- The filter assumes the player knows the exact number of lies per line, as the game's rules say.
- The no-filter run used a small set of secret words and was stopped early. It shows that learning without the filter is hard here, not that it is impossible.
- The paper-style DQN models were trained without the random first guess, but the paper's setting plays Fibble with one. The improved DQN is trained with it.
- DQN training repeats exactly only with the same number of CPU threads; the saved models were trained with one (`OMP_NUM_THREADS=1`).
- Rule-based numbers can shift by up to about 1 point between computers. When two words get the same score, floating-point rounding decides which one is played, and the rounding can differ between NumPy versions. Rerunning `python evaluate.py --guesses 6` today gives 99.6% on Wordle instead of the saved 99.8%. The random baseline and the DQN reproduce exactly. Rounding the scores before picking the best word would make the rule-based baseline reproducible everywhere.

---

## 8. How to reproduce

```bash
python -m pytest -q        # 135 tests for the whole project, 59 of them for these tasks
export OMP_NUM_THREADS=1   # one CPU thread, so training repeats exactly
python play.py             # play Wordle in the terminal

# Baselines
python evaluate.py --guesses 6 --csv results/baselines_6guesses.csv
python evaluate.py --guesses 9 --csv results/baselines_9guesses.csv
python evaluate.py --guesses 9 --candidates allowed --csv results/baselines_9guesses_allowed.csv

# Train the two DQN models
python train_dqn.py --out checkpoints/dqn_wordle.pt
python train_dqn.py --lies 1 --guesses 9 --out checkpoints/dqn_fibble1.pt

# Evaluate them
python evaluate.py --solvers --dqn checkpoints/dqn_wordle.pt checkpoints/dqn_fibble1.pt --guesses 6 --csv results/dqn_6guesses.csv
python evaluate.py --solvers --dqn checkpoints/dqn_wordle.pt checkpoints/dqn_fibble1.pt --guesses 9 --csv results/dqn_9guesses.csv

# Two more seeds of the Wordle DQN, and the improved DQN (3 seeds) with its plain-network comparison
python train_dqn.py --seed 1 --out checkpoints/dqn_wordle_seed1.pt
python train_dqn.py --seed 2 --out checkpoints/dqn_wordle_seed2.pt
for s in 0 1 2; do python train_dqn.py --lies 0 1 2 3 4 5 --guesses 9 --opener --features letter_stats --net shared --seed $s --out checkpoints/dqn_letterstats_seed$s.pt; done
python train_dqn.py --lies 0 1 2 3 4 5 --guesses 9 --opener --features letter_stats --seed 0 --out checkpoints/dqn_letterstats_mlp_seed0.pt
python evaluate.py --solvers --dqn checkpoints/dqn_wordle.pt checkpoints/dqn_wordle_seed1.pt checkpoints/dqn_wordle_seed2.pt --guesses 6 --lies 0 --csv results/dqn_wordle_seeds_6guesses.csv

# The paper's setting, as for PPO in LP_task_5.md (all DQN models)
python evaluate.py --solvers --dqn checkpoints/dqn_wordle.pt checkpoints/dqn_wordle_seed1.pt checkpoints/dqn_wordle_seed2.pt checkpoints/dqn_fibble1.pt checkpoints/dqn_letterstats_seed0.pt checkpoints/dqn_letterstats_seed1.pt checkpoints/dqn_letterstats_seed2.pt checkpoints/dqn_letterstats_mlp_seed0.pt --guesses 9 --lies 0 --csv results/dqn_paper_setting_wordle.csv
python evaluate.py --solvers --dqn checkpoints/dqn_wordle.pt checkpoints/dqn_wordle_seed1.pt checkpoints/dqn_wordle_seed2.pt checkpoints/dqn_fibble1.pt checkpoints/dqn_letterstats_seed0.pt checkpoints/dqn_letterstats_seed1.pt checkpoints/dqn_letterstats_seed2.pt checkpoints/dqn_letterstats_mlp_seed0.pt --guesses 9 --opener --lies 1 2 3 4 5 --csv results/dqn_paper_setting_fibble.csv

# The paper's setting with all 12,972 allowed words as possible secrets
python evaluate.py --solvers random rule_based --dqn checkpoints/dqn_wordle.pt checkpoints/dqn_wordle_seed1.pt checkpoints/dqn_wordle_seed2.pt --guesses 9 --opener --lies 1 2 3 4 5 --candidates allowed --csv results/paper_setting_allowed_baselines_dqn.csv
python evaluate.py --solvers --ppo checkpoints/ppo_seed0 checkpoints/ppo_seed1 checkpoints/ppo_seed2 --guesses 9 --opener --lies 1 2 3 4 5 --candidates allowed --csv results/paper_setting_allowed_ppo.csv

# Charts
python make_figures.py
```

---

## 9. What is left

- The paper's DQN numbers for Fibble2, 4 and 5 from its Table IV (the rows above show "-").
- My report sections: the environment, the filter and baselines, the DQN and the improved DQN, using the charts in `results/figures/`.
- The deployed demo and its video.

---

## 10. Commits for these tasks

| Commit | What |
|---|---|
| `0681bca` | Wordle/Fibble game environment with 0-5 lies |
| `3d62b34` | Candidate filter, random and rule-based baselines, evaluation script and baseline results |
| `6c32b2f` | README |
| `52ffd4f` | Clearer error messages for invalid guesses |
| `5830bd7` | DQN solver, training script, trained models, logs and results |
| (this commit) | Two more Wordle DQN seeds, the improved DQN (letter statistics, shared network), the DQN in the paper's setting, the 12,972-word comparison, the charts (`make_figures.py`) and this summary |
