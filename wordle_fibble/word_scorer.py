"""Word scoring for the targeted Fibble solver (paper Section IV-C to IV-E).

The PPO policy does not pick words. It outputs five weights, and this module
turns them into a guess:

1. Start from the letter-by-position probability table (5 x 26).
2. For every shown tile so far, rescale the table:
   gray   -> that letter at that position  x GrayWeight
   green  -> that letter at that position  x GreenWeight
   yellow -> that letter at that position  x GrayWeight,
             that letter at other positions x YellowWeight
3. Normalize each position so it sums to 1.
4. Word list: if DictionaryWeight >= 0.5, only words that fit the feedback
   (with the known number of lies); otherwise every allowed guess.
5. Word score = sum over its letters of the normal density, with mean
   GaussianWeight and std 0.1, evaluated at that letter's table value.
6. Guess the best-scoring word not guessed yet.
"""

import numpy as np

from .feedback import GRAY, GREEN, YELLOW
from .filter import CandidateFilter
from .letter_probs import letter_position_probs
from .words import WORD_LEN, encode, encode_many, load_allowed

GAUSS_STD = 0.1


class Weights:
    """The five action values, already mapped to the paper's ranges."""

    def __init__(self, green, yellow, gray, gaussian, dictionary):
        self.green, self.yellow, self.gray = float(green), float(yellow), float(gray)
        self.gaussian, self.dictionary = float(gaussian), float(dictionary)

    def as_tuple(self):
        return (self.green, self.yellow, self.gray, self.gaussian, self.dictionary)

    def __repr__(self):
        return "Weights(green=%.3g, yellow=%.3g, gray=%.3g, gaussian=%.3g, dictionary=%.3g)" % self.as_tuple()


# Values used in the paper's worked example (Table II).
PAPER_EXAMPLE_WEIGHTS = Weights(4, 2, 0.5, 0.8, 0.6)


class WordScorer:
    """Turns (observation, Weights) into the next guess.

    `guess_words`: words that may be guessed when DictionaryWeight < 0.5.
    `candidate_filter`: words that may be the secret, used when >= 0.5.
    """

    def __init__(self, probs=None, guess_words=None, candidate_filter=None):
        self.probs = probs if probs is not None else letter_position_probs()
        self.guess_words = list(guess_words) if guess_words is not None else load_allowed()
        self.guess_codes = encode_many(self.guess_words)
        self.filter = candidate_filter or CandidateFilter()

    def letter_weights(self, guesses, feedback, w):
        """Step 2-3: the rescaled, column-normalized (5, 26) table."""
        table = self.probs.copy()
        for guess, colors in zip(guesses, feedback):
            for pos, (letter, color) in enumerate(zip(encode(guess), colors)):
                if color == GREEN:
                    table[pos, letter] *= w.green
                elif color == GRAY:
                    table[pos, letter] *= w.gray
                elif color == YELLOW:
                    table[pos, letter] *= w.gray
                    others = [p for p in range(WORD_LEN) if p != pos]
                    table[others, letter] *= w.yellow
        return table / table.sum(axis=1, keepdims=True)

    def word_list(self, guesses, feedback, n_lies, w):
        """Step 4: (words, codes) to score."""
        if w.dictionary >= 0.5:
            idx = np.flatnonzero(self.filter.mask(guesses, feedback, n_lies))
            if idx.size:
                return [self.filter.words[i] for i in idx], self.filter.codes[idx]
            # Nothing fits (the secret is outside the filter list): fall back.
        return self.guess_words, self.guess_codes

    def scores(self, table, codes, w):
        """Step 5: Gaussian score of each word."""
        vals = table[np.arange(WORD_LEN), codes]          # (N, 5)
        dens = np.exp(-0.5 * ((vals - w.gaussian) / GAUSS_STD) ** 2) / (GAUSS_STD * np.sqrt(2 * np.pi))
        return dens.sum(axis=1)

    def rank(self, guesses, feedback, n_lies, w):
        """All scored words, best first, as [(word, score), ...]."""
        table = self.letter_weights(guesses, feedback, w)
        words, codes = self.word_list(guesses, feedback, n_lies, w)
        s = self.scores(table, codes, w)
        order = np.argsort(-s, kind="stable")
        return [(words[i], float(s[i])) for i in order]

    def choose(self, guesses, feedback, n_lies, w):
        """Step 6: best word not guessed yet."""
        table = self.letter_weights(guesses, feedback, w)
        words, codes = self.word_list(guesses, feedback, n_lies, w)
        s = self.scores(table, codes, w)
        guessed = set(guesses)
        for i in np.argsort(-s, kind="stable"):
            if words[i] not in guessed:
                return words[i]
        # Every listed word was guessed already; use the full guess list.
        s = self.scores(table, self.guess_codes, w)
        for i in np.argsort(-s, kind="stable"):
            if self.guess_words[i] not in guessed:
                return self.guess_words[i]
        raise RuntimeError("no unguessed word left")
