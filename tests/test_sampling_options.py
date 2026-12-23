from __future__ import annotations

import math
import unittest

from neural_runtime.bridge import _checked_sampling_options


class SamplingOptionsTests(unittest.TestCase):
    def test_defaults_are_greedy(self) -> None:
        self.assertEqual(_checked_sampling_options(), (0.0, 0, 1.0, None))

    def test_valid_sampling_parameters_are_normalised(self) -> None:
        self.assertEqual(
            _checked_sampling_options(temperature=0.7, top_k=40, top_p=0.9, seed=42),
            (0.7, 40, 0.9, 42),
        )
        # Integer spellings of the floats are accepted.
        self.assertEqual(_checked_sampling_options(temperature=1, top_p=1), (1.0, 0, 1.0, None))

    def test_invalid_values_are_rejected(self) -> None:
        for kwargs in (
            {"temperature": -0.1},
            {"temperature": math.inf},
            {"temperature": math.nan},
            {"temperature": True},
            {"top_k": -1},
            {"top_k": 1.5},
            {"top_p": 0.0},
            {"top_p": 1.5},
            {"top_p": math.nan},
            {"seed": -1},
            {"seed": "42"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises((TypeError, ValueError)):
                _checked_sampling_options(**kwargs)


if __name__ == "__main__":
    unittest.main()
