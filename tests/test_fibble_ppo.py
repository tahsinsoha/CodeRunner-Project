import numpy as np
import pytest

torch = pytest.importorskip("torch")

from wordle_fibble.evaluation import evaluate, secret_list  # noqa: E402
from wordle_fibble.fibble_ppo import (  # noqa: E402
    FibbleTask,
    PPOSolver,
    action_to_weights,
    model_path,
    obs_vector,
    progress_reward,
    save_model,
    train_ppo,
)


def test_action_ranges():
    lo = action_to_weights([-50] * 5)
    hi = action_to_weights([50] * 5)
    mid = action_to_weights([0] * 5)
    assert lo.green == pytest.approx(1 / 16) and hi.green == pytest.approx(16)
    assert mid.green == pytest.approx(1) and mid.gaussian == pytest.approx(0.5)
    assert 0 <= lo.dictionary < 0.5 <= hi.dictionary <= 1


def test_progress_reward_matches_equation_1():
    one = [np.array([2, 2, 1, 0, 0])]
    assert progress_reward(one, 1) == pytest.approx((2 + 0.3) / 5)
    four = [np.array([2, 0, 0, 0, 0])] * 3 + [np.array([2, 2, 2, 1, 1])]
    # Only the last 3 lines count; denominator caps at 15.
    assert progress_reward(four, 4) == pytest.approx((5 + 0.6) / 15)


def test_episode_rewards():
    task = FibbleTask(n_lies=0, max_guesses=6, opener=False, seed=0)
    obs = task.reset(secret="early")
    assert obs.shape == (task.obs_dim,) and obs.min() >= 0 and obs.max() <= 1
    total_steps, done = 0, False
    while not done:
        obs, r, done, info = task.step(np.zeros(5))
        total_steps += 1
        if not done:
            assert 0 <= r <= 1
    if task.env.won:
        assert r == 1 + task.env.guesses_left
    else:
        assert r == -1


def test_opener_counts_as_a_guess():
    task = FibbleTask(n_lies=1, max_guesses=9, opener=True, seed=1)
    task.reset()
    assert len(task.obs["guesses"]) == 1 and task.obs["guesses_left"] == 8


def test_train_save_and_play(tmp_path):
    task = FibbleTask(n_lies=1, max_guesses=9, opener=True, seed=0)
    model = train_ppo(task, total_steps=256, n_steps=128, batch_size=32, epochs=2,
                      log_path=tmp_path / "log.csv", verbose=False)
    save_model(model, model_path(tmp_path, 1),
               {"obs_dim": task.obs_dim, "max_guesses": 9, "n_lies": 1})
    assert (tmp_path / "log.csv").read_text().startswith("steps,")
    r = evaluate(PPOSolver(model_dir=tmp_path), secret_list(10, seed=0), 1, 9,
                 initial_random_guess=True)
    assert r["games"] == 10 and r["solver"] == "ppo"


def test_one_model_plays_any_limit_up_to_9(tmp_path):
    task = FibbleTask(n_lies=0, max_guesses=9, seed=0)
    assert not task.env.initial_random_guess  # Wordle: no random opener by default
    model = train_ppo(task, total_steps=64, n_steps=64, batch_size=32, epochs=1, verbose=False)
    save_model(model, model_path(tmp_path, 0), {"obs_dim": task.obs_dim, "max_guesses": 9})
    r = evaluate(PPOSolver(model_dir=tmp_path), secret_list(3), 0, 6)
    assert r["games"] == 3 and r["max_guesses"] == 6
    with pytest.raises(ValueError):
        evaluate(PPOSolver(model_dir=tmp_path), secret_list(1), 0, 10)


def test_fibble_task_uses_opener_by_default():
    assert FibbleTask(n_lies=2, seed=0).env.initial_random_guess


def test_obs_vector_scaling():
    obs = {"board": np.array([[-1, 0, 1, 2, 2]]), "alphabet": np.full(26, -1)}
    v = obs_vector(obs)
    assert v.size == 9 * 5 + 26
    assert v[:5].tolist() == pytest.approx([0, 1 / 3, 2 / 3, 1, 1])
    assert (v[5:] == 0).all()


def test_weight_stats(tmp_path):
    from ppo_weights import weight_stats

    task = FibbleTask(n_lies=2, seed=0)
    model = train_ppo(task, total_steps=64, n_steps=64, batch_size=32, epochs=1, verbose=False)
    save_model(model, model_path(tmp_path, 2), {"obs_dim": task.obs_dim, "max_guesses": 9})
    s = weight_stats(PPOSolver(model_dir=tmp_path), secret_list(3), 2, 9, opener=True)
    assert s["turns"] >= 3 and 0 <= s["share_turns_filtered"] <= 1
    assert 1 / 16 <= s["green_geo_mean"] <= 16 and 0 < s["gaussian_mean"] < 1
