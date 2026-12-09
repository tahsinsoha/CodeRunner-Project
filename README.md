# RL and LLM Solvers for Wordle/Fibble

CMPM 244 project reimplementing the paper *RL- and LLM-based AI Solvers for the Game of Wordle/Fibble* (Chusap et al., IEEE CoG 2025).

## Setup

```bash
pip install -r requirements.txt
python -m pytest -q        # checks that everything works
python play.py             # play Wordle in the terminal
```

## What each file does

### `data/`
- **`answers.txt`**: the 2,315 words that can be the secret word.
- **`allowed.txt`**: the 12,972 words the player is allowed to guess. It includes all the answers.

### `wordle_fibble/` (the main code)
- **`words.py`**: reads the word lists from `data/`. It also turns words into numbers (a=0, b=1, ... z=25) so the code can work with them quickly.
- **`feedback.py`**: works out the colors for a guess (green, yellow or gray). It also adds the lies for Fibble by switching some tiles to a wrong color.
- **`env.py`**: the game itself. It picks a secret word, takes guesses, shows the colors (with lies if it's Fibble), and tracks how many guesses are left and whether you won.
- **`filter.py`**: finds the words that could still be the secret, based on the guesses and colors so far and the number of lies.
- **`solvers.py`**: two simple players to compare our AI against. One guesses a random word that still fits the colors. The other guesses the fitting word that uses the most common letters.
- **`letter_probs.py`**: builds the 5 x 26 table of how often each letter appears at each position (the paper's Table I), from the 12,972 allowed words. Saved in `data/letter_probs.csv`.
- **`llm_client.py`**: connects to LLMs through an OpenAI-compatible API: the hosted DeepSeek API (`deepseek-flash`, `deepseek-v4-pro`), an Ollama server for an open-weight model such as `qwen2.5:7b` (address in `OLLAMA_BASE_URL`), or any other compatible server. Can switch reasoning on or off, and retries when the service is busy.
- **`dqn.py`**: the Wordle RL solver (task 4), a DQN written in PyTorch. The network outputs 5 x 26 = 130 values (one per position and letter), and a word's value is the sum of its five letter values. It sees the guesses left, which letters were shown present or gray, and a 26 x 5 x 2 coloring array. Reward is -1 per guess, +10 for a win and -10 for a loss. By default it only picks words that still fit the feedback (`mask="candidates"`); `mask="unguessed"` lets it pick any word, so it has to learn the rules itself. An improved version (`features="letter_stats"`, `net="shared"`) also sees how common each letter is among the words that still fit, and scores every letter with one small shared network; one such model plays Wordle and Fibble1-5.
- **`word_scorer.py`**: turns five weights (green, yellow, gray, Gaussian, dictionary) into a guess, following the paper's Section IV: it rescales the letter table with the colors seen so far, scores each word with a Gaussian curve, and guesses the best word not tried yet. It reproduces the paper's worked example (Tables II and III).
- **`fibble_ppo.py`**: the targeted Fibble RL solver (task 5). The policy sees the paper's 9 x 5 board and 26-letter alphabet colors and outputs the five weights each turn; `word_scorer.py` picks the word. Rewards are the paper's Equations 1-3. PPO is written in PyTorch, one model per number of lies. `PPOSolver` plays with trained models.
- **`llm_solver.py`**: the LLM solver (task 6). Sends the model the paper's prompts (rules, earlier guesses with feedback, tries left, number of lies), reads the guess from the reply, and asks again (up to 5 times, with hints like the paper's) when the guess is not a valid word or does not fit the feedback. `retries=0` plays the guess as it is, like the paper's first phase.
- **`llm_runner.py`**: plays many LLM games at the same time and saves each game as soon as it ends, so an interrupted run can continue.
- **`evaluation.py`**: plays many games with a player and reports how often it wins and how many guesses it needs on average.
- **`__init__.py`**: lets you import everything with `from wordle_fibble import ...`.

### Scripts
- **`play.py`**: play the game yourself in the terminal, or watch a random bot play.
- **`check_llm.py`**: checks the LLM setup: the key works, the model is served, and one Wordle-style reply from each model.
- **`run_llm.py`**: runs the LLM solver on Wordle and Fibble1–5, e.g. `python run_llm.py --provider deepseek --model deepseek-flash --games 50`. Writes one line per game to `results/llm/` and summary rows to `results/llm_results.csv` (same columns as `evaluate.py`, plus LLM calls, retries and tokens).
- **`summarize_llm.py`**: checks every saved LLM game (right secret, right number of lies per line, no repeated guesses) and builds `results/llm_results.csv`, including the win rate the model got without any help from the fallback.
- **`evaluate.py`**: runs the two simple players on Wordle and Fibble1–5 and prints their win rates. It can also save the results to a CSV file. Add `--dqn checkpoints/dqn_wordle.pt` to include a trained DQN, or `--ppo checkpoints/ppo_seed0` for the trained PPO models.
- **`train_ppo.py`**: trains the six PPO models (Wordle, Fibble1-5), 100,000 steps each as in the paper, e.g. `python train_ppo.py --workers 6 --seed 0`. Saves them to `checkpoints/ppo_seed0/` and the training curves to `results/ppo_train/`.
- **`ppo_weights.py`**: shows which weights the trained PPO models use (for example, how often they turn the word filter on).
- **`train_dqn.py`**: trains the DQN, e.g. `python train_dqn.py --episodes 20000`. Saves the network to `checkpoints/` and the training curve next to it as a CSV. `--lies 0 1 2 3 4 5 --guesses 9 --opener --features letter_stats --net shared` trains the improved model on every game in the paper's setting.
- **`make_figures.py`**: draws the comparison charts for the report and slides from the CSV files in `results/` (no training or API calls). Saves them to `results/figures/`.
- **`export_demo.py`**: builds the data for the demo website: replays the baselines, DQN and PPO on the 50 words the LLMs played, adds the saved LLM games, and copies the charts into `docs/`.

### Demo website (`docs/`)
A static page, served by GitHub Pages from the `docs/` folder: play Wordle/Fibble in the browser (with the list of words that still fit and the lies revealed at the end), watch every solver play the same word side by side, and see the result charts. It needs no server or API key. To try it locally: `python export_demo.py`, then `cd docs && python -m http.server 8000` and open http://localhost:8000. Adding `#watch` or `#results` to the address opens that tab directly.

### Other
- **`tests/`**: automatic checks that the game, colors, lies and filter work correctly. Run them with `python -m pytest -q`.
- **`results/`**: saved win rates of every solver (one CSV per experiment) and the charts in `results/figures/`.
- **`requirements.txt`**: the Python packages needed.
- **`.env`** (not in git): API keys, e.g. `DEEPSEEK_API_KEY=sk-...`. A file elsewhere can be used by setting `LLM_ENV_FILE`.
