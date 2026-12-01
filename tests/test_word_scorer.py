import numpy as np
import pytest

from wordle_fibble import FibbleEnv, score
from wordle_fibble.word_scorer import PAPER_EXAMPLE_WEIGHTS, Weights, WordScorer
from wordle_fibble.words import encode_many

# The paper's Table I, rows A-Z, columns positions 1-5.
PAPER_TABLE_I = np.array([
    [.0514, .1615, .1051, .0589, .0309], [.0750, .0056, .0222, .0172, .0042],
    [.0764, .0142, .0320, .0365, .0083], [.0540, .0075, .0309, .0379, .0749],
    [.0224, .1146, .0690, .2133, .1034], [.0552, .0021, .0151, .0174, .0076],
    [.0485, .0042, .0241, .0306, .0106], [.0415, .0471, .0068, .0127, .0334],
    [.0129, .1169, .0896, .0493, .0078], [.0127, .0007, .0014, .0007, .0000],
    [.0158, .0050, .0156, .0422, .0248], [.0471, .0625, .0674, .0634, .0351],
    [.0518, .0123, .0363, .0327, .0134], [.0205, .0292, .0712, .0670, .0353],
    [.0188, .1582, .0841, .0455, .0261], [.0670, .0196, .0294, .0340, .0158],
    [.0068, .0017, .0007, .0000, .0000], [.0466, .0792, .0825, .0538, .0697],
    [.1258, .0069, .0431, .0446, .3064], [.0653, .0212, .0486, .0776, .0625],
    [.0130, .0928, .0544, .0268, .0023], [.0189, .0047, .0210, .0106, .0000],
    [.0396, .0141, .0170, .0122, .0049], [.0007, .0057, .0116, .0009, .0052],
    [.0082, .0113, .0118, .0071, .1155], [.0042, .0010, .0090, .0071, .0021],
]).T

# The paper's Table III (scores x 1e-7) for its worked example.
PAPER_TABLE_III = {
    "early": 34.2050, "feral": 6.5231, "belay": 4.0990, "delay": 4.0989,
    "relay": 4.0989, "velar": 4.0959, "relax": 4.0958,
}
# Board colors from the paper's Fig. 4 for guesses CORAL, SLATE. (These are
# not the true colors for EARLY, but they are what the paper's numbers use.)
FIG4_FEEDBACK = [[0, 0, 2, 2, 1], [0, 1, 1, 2, 1]]


@pytest.fixture(scope="module")
def scorer():
    return WordScorer()


def test_reproduces_paper_worked_example():
    words = list(PAPER_TABLE_III)
    s = WordScorer(probs=PAPER_TABLE_I, guess_words=words)
    table = s.letter_weights(["coral", "slate"], FIG4_FEEDBACK, PAPER_EXAMPLE_WEIGHTS)
    assert table[0, ord("e") - 97] == pytest.approx(0.0402, abs=5e-5)  # quoted in the text
    scores = s.scores(table, encode_many(words), PAPER_EXAMPLE_WEIGHTS) * 1e7
    for word, sc in zip(words, scores):
        assert sc == pytest.approx(PAPER_TABLE_III[word], rel=0.01), word
    assert words[int(np.argmax(scores))] == "early"


def test_columns_normalized(scorer):
    table = scorer.letter_weights(["crane"], [score("crane", "early")], Weights(16, 1 / 16, 1 / 16, 0.5, 1))
    assert np.allclose(table.sum(axis=1), 1.0)


def test_color_rules(scorer):
    # "xxxlx" with colors gray, gray, gray, YELLOW, gray.
    w = Weights(green=3, yellow=2, gray=0.5, gaussian=0.5, dictionary=1)
    table = scorer.letter_weights(["xxxlx"], [[0, 0, 0, 1, 0]], w)
    x, l = ord("x") - 97, ord("l") - 97
    expected = scorer.probs.copy()
    expected[[0, 1, 2, 4], x] *= 0.5      # gray: only at its own position
    expected[3, l] *= 0.5                 # yellow: own position x gray
    expected[[0, 1, 2, 4], l] *= 2        # yellow: other positions x yellow
    expected /= expected.sum(axis=1, keepdims=True)
    assert np.allclose(table, expected)
    # Green: own position x green only.
    table = scorer.letter_weights(["xxxlx"], [[0, 0, 0, 2, 0]], w)
    expected = scorer.probs.copy()
    expected[[0, 1, 2, 4], x] *= 0.5
    expected[3, l] *= 3
    expected /= expected.sum(axis=1, keepdims=True)
    assert np.allclose(table, expected)


def test_dictionary_weight_switches_word_list(scorer):
    obs_g, obs_f = ["slate"], [score("slate", "early")]
    fits, _ = scorer.word_list(obs_g, obs_f, 0, Weights(1, 1, 1, 0.5, 0.7))
    every, _ = scorer.word_list(obs_g, obs_f, 0, Weights(1, 1, 1, 0.5, 0.3))
    assert "early" in fits and len(fits) < 200
    assert len(every) == 12972


def test_never_repeats_a_guess(scorer):
    w = Weights(1, 1, 1, 0.8, 0.0)
    first = scorer.choose([], [], 0, w)
    second = scorer.choose([first], [score(first, "early")], 0, w)
    assert first != second


@pytest.mark.parametrize("n_lies", [0, 1, 2, 5])
def test_plays_full_games(scorer, n_lies):
    env = FibbleEnv(n_lies=n_lies, max_guesses=9, initial_random_guess=n_lies > 0, seed=n_lies)
    wins = 0
    for _ in range(10):
        obs = env.reset()
        while not env.done:
            obs, _, _ = env.step(scorer.choose(obs["guesses"], obs["feedback"], n_lies, PAPER_EXAMPLE_WEIGHTS))
        wins += env.won
    if n_lies == 0:
        assert wins >= 9
