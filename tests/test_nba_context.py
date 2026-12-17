import unittest

import numpy as np
import pandas as pd

from nba_context import (
    add_boxscore_context_features,
    attach_player_rotation_context,
    add_advanced_rolling_features,
)


class NBAContextTests(unittest.TestCase):
    def test_boxscore_opportunity_and_efficiency_proxies(self):
        rows = pd.DataFrame([{
            "REG_FGA": 90, "REG_FGM": 40, "REG_FG3M": 10,
            "REG_FTA": 20, "REG_FTM": 15, "REG_OREB": 10,
            "REG_DREB": 30, "REG_AST": 20, "REG_TOV": 12,
            "REG_PTS": 105, "OPP_REG_FGA": 88, "OPP_REG_FGM": 39,
            "TEAM_POSS_REG": 100,
        }])
        result = add_boxscore_context_features(rows).iloc[0]
        self.assertEqual(result["MISS_FGA"], 50)
        self.assertEqual(result["OPP_MISS_FGA"], 49)
        self.assertEqual(result["REB_CHANCE_PROXY"], 99)
        self.assertAlmostEqual(result["AST_RATE"], 0.5)
        self.assertAlmostEqual(result["OREB_RATE"], 0.2)
        self.assertAlmostEqual(result["DREB_RATE"], 30 / 49)
        self.assertAlmostEqual(result["TOV_RATE"], 0.12)
        self.assertAlmostEqual(result["EFG_PCT"], 0.5)

    def test_rotation_features_require_consistent_player_boxscore_coverage(self):
        team = pd.DataFrame([{
            "GAME_ID": "0000000001", "TEAM_ABBREVIATION": "BOS",
            "MIN_NUM": 240.0, "PTS": 100.0,
        }])
        minutes = [36, 34, 32, 30, 28, 26, 24, 30]
        points = [25, 20, 15, 12, 10, 8, 5, 5]
        players = pd.DataFrame({
            "GAME_ID": ["0000000001"] * 8,
            "PLAYER_ID": [str(i) for i in range(8)],
            "TEAM_ABBREVIATION": ["BOS"] * 8,
            "MIN_NUM": minutes, "PTS": points,
            "AST": [8, 6, 4, 3, 2, 1, 1, 1],
            "REB": [8, 7, 6, 5, 4, 3, 2, 2],
        })
        result = attach_player_rotation_context(team, players).iloc[0]
        self.assertEqual(result["ROTATION_SIZE_10"], 8)
        self.assertAlmostEqual(result["TOP3_PTS_SHARE"], 0.60)
        self.assertAlmostEqual(result["TOP5_MIN_SHARE"], 162 / 240)
        self.assertTrue(np.isfinite(result["MIN_CONCENTRATION_HHI"]))

        incomplete = players.iloc[:-2].copy()
        rejected = attach_player_rotation_context(team, incomplete).iloc[0]
        self.assertTrue(np.isnan(rejected["ROTATION_SIZE_10"]))

    def test_advanced_rolling_features_use_only_previous_games(self):
        rows = pd.DataFrame({
            "GAME_ID": ["1", "2", "3", "4"],
            "GAME_DATE": pd.to_datetime([
                "2026-10-01", "2026-10-03", "2026-10-06", "2026-10-08"
            ]),
            "TEAM_ABBREVIATION": ["BOS"] * 4,
            "REG_PTS": [100.0, 110.0, 120.0, 130.0],
            "REG_REB": [40.0] * 4, "REG_AST": [20.0] * 4,
            "REG_FG3M": [10.0] * 4, "REG_TOV": [12.0] * 4,
            "PACE": [98.0, 100.0, 102.0, 104.0],
            "AST_RATE": [0.4, 0.5, 0.6, 0.7],
            "OREB_RATE": [0.2] * 4, "DREB_RATE": [0.6] * 4,
            "TOV_RATE": [0.1] * 4, "EFG_PCT": [0.5] * 4,
            "TS_PCT_PROXY": [0.55] * 4, "FT_RATE": [0.2] * 4,
            "REB_CHANCE_PROXY": [90.0] * 4,
        })
        result = add_advanced_rolling_features(rows, windows=(2,))
        self.assertTrue(np.isnan(result.loc[0, "OWN_AST_RATE_L2"]))
        self.assertAlmostEqual(result.loc[1, "OWN_AST_RATE_L2"], 0.4)
        self.assertAlmostEqual(result.loc[2, "OWN_AST_RATE_L2"], 0.45)
        self.assertEqual(result.loc[3, "GAMES_LAST_7"], 2)
        self.assertTrue(np.isnan(result.loc[0, "OWN_PTS_SD_L2"]))


if __name__ == "__main__":
    unittest.main()
