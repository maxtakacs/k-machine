from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from k_machine.automation.line_pull import run_daily_line_pull


class AutomationLinePullTests(unittest.TestCase):
    def test_run_daily_line_pull_defaults_to_today(self) -> None:
        expected_date = pd.Timestamp.today().normalize().strftime("%Y-%m-%d")

        with patch("k_machine.automation.line_pull.effective_odds_api_key_present", return_value=False):
            result = run_daily_line_pull()

        self.assertEqual(result.date, expected_date)
        self.assertFalse(result.success)


if __name__ == "__main__":
    unittest.main()
