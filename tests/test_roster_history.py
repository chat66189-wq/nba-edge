import unittest
from datetime import date

import pandas as pd

from nba_roster import current_team_player_history


class RosterHistoryTests(unittest.TestCase):
    def test_older_cache_uses_its_own_latest_date_as_lookback_anchor(self):
        rows = pd.DataFrame([
            {"PLAYER_ID": "1", "PLAYER_NAME": "Laker One", "TEAM_ABBREVIATION": "LAL",
             "GAME_DATE": "2026-04-10", "MIN": 30},
            {"PLAYER_ID": "1", "PLAYER_NAME": "Laker One", "TEAM_ABBREVIATION": "LAL",
             "GAME_DATE": "2026-04-12", "MIN": 32},
            {"PLAYER_ID": "2", "PLAYER_NAME": "Pelican One", "TEAM_ABBREVIATION": "NOP",
             "GAME_DATE": "2026-04-11", "MIN": 28},
        ])
        eligible, active_ids, team_rows = current_team_player_history(rows, "LAL", date(2026, 12, 14))
        self.assertEqual(active_ids, {"1"})
        self.assertEqual(len(team_rows), 2)
        self.assertEqual(team_rows["TEAM_ABBREVIATION"].unique().tolist(), ["LAL"])
        self.assertEqual(eligible["PLAYER_ID"].nunique(), 2)

    def test_latest_team_assignment_excludes_player_after_trade(self):
        rows = pd.DataFrame([
            {"PLAYER_ID": "1", "PLAYER_NAME": "Traded Player", "TEAM_ABBREVIATION": "LAL",
             "GAME_DATE": "2026-03-01", "MIN": 25},
            {"PLAYER_ID": "1", "PLAYER_NAME": "Traded Player", "TEAM_ABBREVIATION": "NOP",
             "GAME_DATE": "2026-04-01", "MIN": 25},
        ])
        _, lal_ids, lal_rows = current_team_player_history(rows, "LAL", date(2026, 12, 14))
        _, nop_ids, nop_rows = current_team_player_history(rows, "NOP", date(2026, 12, 14))
        self.assertEqual(lal_ids, set())
        self.assertTrue(lal_rows.empty)
        self.assertEqual(nop_ids, {"1"})
        self.assertEqual(nop_rows["TEAM_ABBREVIATION"].unique().tolist(), ["NOP"])


    def test_does_not_fallback_to_old_team_when_latest_assignment_is_elsewhere(self):
        rows = pd.DataFrame([
            {"PLAYER_ID": "7", "PLAYER_NAME": "Former Laker", "TEAM_ABBREVIATION": "LAL",
             "GAME_DATE": "2026-03-01", "MIN": 28},
            {"PLAYER_ID": "7", "PLAYER_NAME": "Former Laker", "TEAM_ABBREVIATION": "NOP",
             "GAME_DATE": "2026-04-01", "MIN": 28},
        ])
        _, ids, team_rows = current_team_player_history(rows, "LAL", date(2026, 12, 14))
        self.assertEqual(ids, set())
        self.assertTrue(team_rows.empty)

    def test_ambiguous_latest_team_on_same_date_is_excluded(self):
        rows = pd.DataFrame([
            {"PLAYER_ID": "8", "PLAYER_NAME": "Ambiguous Player", "TEAM_ABBREVIATION": "LAL",
             "GAME_DATE": "2026-04-01", "GAME_ID": "001", "MIN": 20},
            {"PLAYER_ID": "8", "PLAYER_NAME": "Ambiguous Player", "TEAM_ABBREVIATION": "NOP",
             "GAME_DATE": "2026-04-01", "GAME_ID": "002", "MIN": 20},
        ])
        _, ids, team_rows = current_team_player_history(rows, "LAL", date(2026, 12, 14))
        self.assertEqual(ids, set())
        self.assertTrue(team_rows.empty)


    def test_normalizes_espn_team_alias_before_assigning_roster(self):
        rows = pd.DataFrame([
            {"PLAYER_ID": "9", "PLAYER_NAME": "Pelican", "TEAM_ABBREVIATION": "NO",
             "GAME_DATE": "2026-11-20", "MIN": 27},
        ])
        _, ids, team_rows = current_team_player_history(rows, "NOP", date(2026, 12, 14))
        self.assertEqual(ids, {"9"})
        self.assertEqual(team_rows["TEAM_ABBREVIATION"].unique().tolist(), ["NOP"])


if __name__ == "__main__":
    unittest.main()
