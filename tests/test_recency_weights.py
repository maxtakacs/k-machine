from __future__ import annotations

import unittest

import pandas as pd

from k_machine.features.baseline import recency_sample_weights


class RecencyWeightTests(unittest.TestCase):
    def test_prior_season_discount_penalizes_previous_season_rows(self) -> None:
        dates = pd.Series(
            [
                pd.Timestamp("2025-09-20"),
                pd.Timestamp("2026-03-20"),
            ]
        )
        cutoff_date = pd.Timestamp("2026-04-07")

        baseline_weights = recency_sample_weights(
            dates=dates,
            cutoff_date=cutoff_date,
            decay_constant_days=120.0,
        )
        discounted_weights = recency_sample_weights(
            dates=dates,
            cutoff_date=cutoff_date,
            decay_constant_days=120.0,
            prior_season_discount=0.25,
        )

        self.assertAlmostEqual(discounted_weights[0], baseline_weights[0] * 0.25)
        self.assertAlmostEqual(discounted_weights[1], baseline_weights[1])


if __name__ == "__main__":
    unittest.main()
