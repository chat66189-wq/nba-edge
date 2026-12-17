import unittest

import numpy as np
import pandas as pd

from nba_context import (
    add_boxscore_context_features,
    attach_player_rotation_context,
    add_advanced_rolling_features,
    add_venue_rolling_features,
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


    def test_venue_features_use_only_prior_games_at_same_venue(self):
        rows = pd.DataFrame({
            "GAME_ID": ["1", "2", "3", "4", "5", "6"],
            "GAME_DATE": pd.to_datetime([
                "2026-10-01", "2026-10-03", "2026-10-06", "2026-10-08", "2026-10-10", "2026-10-12"
            ]),
            "TEAM_ABBREVIATION": ["BOS"] * 6,
            "IS_HOME": [1, 0, 1, 0, 1, 0],
            "REG_PTS": [100.0, 90.0, 110.0, 95.0, 120.0, 100.0],
            "OPP_REG_PTS": [98.0, 105.0, 100.0, 108.0, 103.0, 110.0],
            "REG_REB": [40.0, 35.0, 44.0, 37.0, 46.0, 39.0],
            "OPP_REG_REB": [38.0, 42.0, 39.0, 45.0, 41.0, 48.0],
            "REG_AST": [20.0, 18.0, 22.0, 17.0, 24.0, 19.0],
            "OPP_REG_AST": [19.0, 25.0, 20.0, 26.0, 21.0, 27.0],
            "REG_FG3M": [10.0, 9.0, 11.0, 8.0, 12.0, 10.0],
            "OPP_REG_FG3M": [9.0, 12.0, 10.0, 13.0, 11.0, 14.0],
            "REG_TOV": [12.0, 14.0, 11.0, 15.0, 10.0, 13.0],
            "OPP_REG_TOV": [13.0, 11.0, 12.0, 10.0, 14.0, 11.0],
            "REG_FGA": [85.0, 80.0, 88.0, 82.0, 90.0, 84.0],
            "OPP_REG_FGA": [83.0, 86.0, 84.0, 88.0, 85.0, 89.0],
            "REG_FTA": [20.0, 18.0, 22.0, 17.0, 23.0, 19.0],
            "OPP_REG_FTA": [19.0, 21.0, 20.0, 22.0, 20.0, 23.0],
            "PACE": [98.0, 96.0, 100.0, 97.0, 101.0, 99.0],
        })
        result = add_venue_rolling_features(rows, windows=(2,))
        self.assertIn("OWN_PTS_VENUE_L2", result.columns)
        self.assertNotIn("OWN_PTS_VENUE_L", result.columns)
        # Third game is the team's second home game; only game 1 is available,
        # so a two-game venue trend is deliberately withheld.
        self.assertTrue(np.isnan(result.loc[2, "OWN_PTS_VENUE_L2"]))
        # Fifth game is the third home game; prior home games 1 and 3 average 105.
        self.assertAlmostEqual(result.loc[4, "OWN_PTS_VENUE_L2"], 105.0)
        self.assertAlmostEqual(result.loc[4, "ALLOW_REB_VENUE_L2"], 38.5)
        # Sixth game is the third away game; prior away games 2 and 4 average 92.5.
        self.assertAlmostEqual(result.loc[5, "OWN_PTS_VENUE_L2"], 92.5)
        self.assertAlmostEqual(result.loc[5, "ALLOW_REB_VENUE_L2"], 43.5)



if __name__ == "__main__":
    unittest.main()
