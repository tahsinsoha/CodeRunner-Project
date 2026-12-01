# Task 5: Targeted Fibble RL solver with PPO (Lakshmi)

This note covers the targeted Fibble RL solver (task 5 in the proposal, the paper's Section IV): how it is built, how it was trained, the results, and how they compare with the paper and with our other solvers. All numbers come from the CSV files in `results/` listed under each table.

Short version: the PPO solver works and learns, but it learns little. On the paper's setting it wins 100 / 100 / 96.9 / 76.5 / 65.5 / 85.9% on Wordle and Fibble1-5 (mean of 3 training seeds). That is well above the paper's 49.0 / 38.6 / 61.1% on Fibble3-5. It is only 1 to 3 points better than the same scorer with fixed, untrained weights, though, and from Fibble2 on it is below our simple rule-based baseline. As with the DQN, the word filter does most of the solving. Most of the gap to the paper comes from the list of possible secrets: with the paper-sized word list, our rule-based baseline drops to about the paper's numbers (Section 4).

---

## 1. What was built

| File | What it does |
|---|---|
| `wordle_fibble/word_scorer.py` | Turns five weights into a guess, as in the paper's Section IV-C to IV-E (details below). The tests reproduce the paper's worked example: Table II weights give Table III's word order and scores. |
| `wordle_fibble/fibble_ppo.py` | The RL environment (`FibbleTask`), PPO written in PyTorch (`train_ppo`), and `PPOSolver`, which plays with trained models. |
| `train_ppo.py` | Trains one model per number of lies (Wordle, Fibble1-5). |
| `evaluate.py --ppo <folder>` | Evaluates trained models next to the other solvers, on the same secret words. |
| `ppo_weights.py` | Records which weights the trained models output while playing. |
| `tests/test_word_scorer.py`, `tests/test_fibble_ppo.py` | 18 tests: the paper's example, reward equations, weight ranges, training, saving and playing. |
| `checkpoints/ppo_seed{0,1,2}/` | The 18 trained models (6 games x 3 seeds). |

### How the solver picks a word

The policy does not choose words. Each turn it outputs five numbers, and `word_scorer.py` turns them into a guess:

1. Start from the 5 x 26 letter-by-position table (task 3, `data/letter_probs.csv`).
2. For every tile shown so far, multiply that letter's value at that position by the green or gray weight. A yellow tile multiplies its own position by the gray weight and the other four positions by the yellow weight.
3. Normalize each position so it sums to 1.
4. If the dictionary weight is 0.5 or more, score only words that fit the feedback with exactly the known number of lies. Otherwise score all 12,972 allowed words.
5. Word score = sum over its letters of a normal density (mean = Gaussian weight, standard deviation 0.1) at that letter's table value.
6. Guess the best-scoring word not guessed yet.

### RL setup (paper Section IV-B to IV-D)

| | Paper | Ours |
|---|---|---|
| Observation | 9 x 5 board colors + 26 letter colors, values -1..2 | Same, scaled to 0..1. Rows not played yet are -1, so one model can play with 6 or 9 guesses. |
| Action | 5 weights: green, yellow, gray in 1/16..16; Gaussian and dictionary in 0..1 | Same ranges. Color weights = 16^tanh(a), so 1 is the middle; the other two use a sigmoid. |
| Reward in play | (greens + 0.3 x yellows in the last 3 lines) / min(15, 5 x guesses) (Eq. 1) | Same |
| Reward at the end | win: 1 + guesses left (Eq. 2); loss: -1 (Eq. 3) | Same |
| Algorithm | PPO, Stable-Baselines3 | PPO written in PyTorch with SB3's default settings: 2048-step rollouts, 10 epochs, batch 64, learning rate 3e-4, clip 0.2, GAE 0.95, gamma 0.99, two 64-unit tanh layers |
| Training length | 100,000 steps per model | 100,000 steps per model (100,352: 49 rollouts) |
| Models | one per number of lies | one per number of lies, trained with 3 seeds (0, 1, 2) |
| Game | 9 guesses; Fibble starts with one random guess | Same; Wordle has no random first guess |
| When playing | not stated | the policy's mean action (no sampling) |

Training took about 6 minutes per seed on CPU (the six models in parallel).

---

## 2. Results

### Paper's setting: 500 games, 9 guesses, random first guess in Fibble

From `results/ppo_paper_setting_wordle.csv` and `results/ppo_paper_setting_fibble.csv`. PPO = mean of the 3 seeds, with the lowest and highest seed in brackets. "Fixed weights" is the same scorer with the untrained middle weights (all color weights 1, Gaussian 0.5, filter on), for reference.

| Win % | Wordle | Fibble1 | Fibble2 | Fibble3 | Fibble4 | Fibble5 |
|---|---|---|---|---|---|---|
| **PPO (ours)** | **100** | **100** | **96.9** (96.4-97.2) | **76.5** (73.6-80.4) | **65.5** (61.8-68.0) | **85.9** (84.4-88.0) |
| Fixed weights (untrained) | 100 | 100 | 95.6 | 74.4 | 62.8 | 85.6 |
| Random baseline | 100 | 100 | 97.8 | 80.6 | 70.4 | 83.8 |
| Rule-based baseline | 100 | 100 | 99.8 | 90.2 | 83.6 | 97.2 |
| Paper, targeted RL (Table IV) | 99.4 | 96.9 | 84.5 | 49.0 | 38.6 | 61.1 |

| Mean guesses | Wordle | Fibble1 | Fibble2 | Fibble3 | Fibble4 | Fibble5 |
|---|---|---|---|---|---|---|
| PPO, losses counted as 9 | 4.10 | 5.18 | 6.66 | 7.95 | 8.11 | 7.03 |
| PPO, won games only | 4.10 | 5.18 | 6.58 | 7.63 | 7.64 | 6.71 |
| Rule-based, won games only | 3.63 | 4.73 | 6.18 | 7.62 | 7.69 | 6.40 |
| Paper, targeted RL | 3.67 | 4.73 | 6.17 | 7.13 | 7.10 | 6.46 |

Our CSV files count a loss as 9 guesses. The paper's means are probably over won games only: on Fibble4 it loses 61% of games, so counting those as 9 would give a mean above 8, not 7.10. Fig. 5 in the paper also puts most Fibble3-4 wins in rounds 7-8.

### Same 50 words as every other solver (no random first guess; Wordle 6 guesses, Fibble 9)

From `results/same50_ppo_6guesses.csv`, `results/same50_ppo_9guesses.csv`, `results/same50_baselines_dqn_*.csv` and `results/llm_results.csv`. The rule-based numbers in the PPO run match the earlier baseline file exactly, which confirms that the words and the lies are the same.

| Win % | Wordle | Fibble1 | Fibble2 | Fibble3 | Fibble4 | Fibble5 |
|---|---|---|---|---|---|---|
| **PPO, mean of 3 seeds** | **96** | **99.3** | **93.3** | **72** | **62.7** | **85.3** |
| Rule-based | 100 | 100 | 100 | 88 | 80 | 96 |
| Random | 96 | 100 | 98 | 82 | 74 | 84 |
| DQN (Wordle-trained) | 96 | 98 | 96 | 78 | 72 | 88 |
| DeepSeek, thinking, LLM-only | 100 | 96 | 80 | 50 | 46 | 70 |

With 50 games, one game is 2 points, so differences of a few points are within noise. The ranking (rule-based > random ≈ DQN ≈ PPO > LLM from Fibble3 on) holds in both settings.

### What weights the models use

From `results/ppo_weights.csv` (200 games per model, paper's setting).

| | Wordle | Fibble1 | Fibble2 | Fibble3 | Fibble4 | Fibble5 |
|---|---|---|---|---|---|---|
| Turns with the filter on (dictionary ≥ 0.5) | 75-76% | 100% | 92-99% | 79-93% | 89-92% | 90-95% |

The color weights stay fairly close to 1 (geometric means between 0.27 and 2.4), and the Gaussian weight stays between 0.40 and 0.56. The seeds don't agree on a pattern, for example whether yellow should count more or less than 1.

---

## 3. What we found

- **PPO learns, but only a little.** The training win rate (with exploration) rises during training, for example on Fibble3 from 46% to 71%. When played with its mean action, the trained model beats the untrained middle weights by 1-3 points on Fibble2-4. Training longer is unlikely to help much: the paper also chose 100k steps because the reward stopped improving.
- **The filter does the solving.** The models keep the filter on for most turns, and the color weights stay near 1. With the filter on and a 2,315-word list of possible secrets, the score mostly breaks ties between words that already fit.
- **Simple beats learned here.** The rule-based baseline (the fitting word with the most common letters) beats PPO on Fibble2-5, by 3 to 18 points; on Wordle and Fibble1 both win every game. On Fibble2-4, PPO is even slightly below the random-fitting-word baseline. One likely reason: when the policy turns the filter off (a quarter of Wordle turns, up to a fifth in Fibble3), it scores all 12,972 words, and the best-scoring one may not fit the feedback, which wastes a guess.
- **Fibble5 is easier than Fibble4**, as in the paper: when all five tiles lie, the true colors are known.
- **The seeds agree to within about 1 to 7 points**, so one training run is enough for the ranking, but not for small differences.

## 4. Comparison with the paper

Our PPO wins much more often than the paper's on Fibble2-5 (for example 65.5% vs 38.6% on Fibble4). The most likely reason is the list of possible secrets. Our filter, like our other solvers, uses the 2,315-word answer list, so when the filter is on there are far fewer words to choose from. The paper describes a 5,757-word list. Soha's baseline run with the full 12,972-word list as possible secrets (`results/baselines_9guesses_allowed.csv`, 500 games) supports this: the rule-based baseline then wins 53.0 / 41.8 / 80.6% on Fibble3-5, close to the paper's PPO (49.0 / 38.6 / 61.1%). We did not retrain PPO with that list; `train_ppo.py --candidates allowed` can do it.

The paper's conclusion that a solver designed for lies beats a Wordle solver used on Fibble holds against the paper's own DQN numbers (0.27% vs 49.0% on Fibble3). It does not hold for our DQN, which uses the same filter and wins about as often as PPO.

## 5. Limits

- One list of possible secrets (the 2,315 answers) for training and playing; the paper's list is larger.
- 100,000 steps per model, as in the paper; no tuning of the PPO settings.
- The paper does not say whether it plays with the mean action or samples; we use the mean action.
- The "fixed weights" reference was computed with the snippet below; it is not in a CSV.

## 6. How to reproduce

```bash
python -m pytest -q tests/test_word_scorer.py tests/test_fibble_ppo.py
for s in 0 1 2; do python train_ppo.py --workers 6 --seed $s; done
M="checkpoints/ppo_seed0 checkpoints/ppo_seed1 checkpoints/ppo_seed2"
# Same 50 words as the other solvers
python evaluate.py --solvers rule_based --ppo $M --games 50 --guesses 6 --lies 0 --csv results/same50_ppo_6guesses.csv
python evaluate.py --solvers rule_based --ppo $M --games 50 --guesses 9 --lies 1 2 3 4 5 --csv results/same50_ppo_9guesses.csv
# Paper's setting
python evaluate.py --solvers random rule_based --ppo $M --games 500 --guesses 9 --lies 0 --csv results/ppo_paper_setting_wordle.csv
python evaluate.py --solvers random rule_based --ppo $M --games 500 --guesses 9 --opener --lies 1 2 3 4 5 --csv results/ppo_paper_setting_fibble.csv
python ppo_weights.py --ppo $M --games 200
```

Fixed-weights reference:

```python
import numpy as np
from wordle_fibble.evaluation import evaluate, secret_list
from wordle_fibble.fibble_ppo import action_to_weights
from wordle_fibble.solvers import Solver
from wordle_fibble.word_scorer import WordScorer

class Fixed(Solver):
    name = "fixed_weights"
    def __init__(self):
        self.scorer, self.w = WordScorer(), action_to_weights(np.zeros(5))
    def act(self, obs):
        return self.scorer.choose(obs["guesses"], obs["feedback"], obs["n_lies"], self.w)

for n in range(6):
    print(evaluate(Fixed(), secret_list(500, seed=0), n, 9, initial_random_guess=n > 0))
```

## 7. What is left

Task 5 is complete. Left for the project: the report, the presentation and a demo. The demo can replay saved games and the trained models, with no API calls.
