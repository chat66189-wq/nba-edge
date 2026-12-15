import unittest

from nba_data_provider import _event_is_completed, _boxscore_team_assignment, _parse_roster_player_ids, _filter_player_rows_to_current_rosters


class ESPNEventStatusTests(unittest.TestCase):
    def test_nested_competition_final_status_is_completed(self):
        event = {
            "id": "test-final",
            "competitions": [{
                "status": {
                    "type": {
                        "name": "STATUS_FINAL",
                        "state": "post",
                        "completed": True,
                    }
                }
            }],
        }
        self.assertTrue(_event_is_completed(event))

    def test_event_level_final_status_is_completed(self):
        event = {
            "status": {
                "type": {
                    "name": "STATUS_FINAL",
                    "state": "post",
                    "completed": True,
                }
            }
        }
        self.assertTrue(_event_is_completed(event))

    def test_scheduled_event_is_not_completed(self):
        event = {
            "competitions": [{
                "status": {
                    "type": {
                        "name": "STATUS_SCHEDULED",
                        "state": "pre",
                        "completed": False,
                    }
                }
            }]
        }
        self.assertFalse(_event_is_completed(event))

    def test_espn_season_uses_ending_year(self):
        from nba_data_provider import espn_season_year
        self.assertEqual(espn_season_year("2025-26"), 2026)
        self.assertEqual(espn_season_year("2026-27"), 2027)

    def test_invalid_espn_season_is_rejected(self):
        from nba_data_provider import espn_season_year
        with self.assertRaises(ValueError):
            espn_season_year("2025-27")


    def test_player_block_with_empty_team_metadata_is_rejected(self):
        self.assertIsNone(_boxscore_team_assignment({}, "LAL", "13", "NOP", "3"))
        self.assertIsNone(_boxscore_team_assignment({"id": "", "abbreviation": ""}, "LAL", "13", "NOP", "3"))

    def test_player_block_requires_consistent_team_id_and_abbreviation(self):
        self.assertEqual(
            _boxscore_team_assignment({"id": "13", "abbreviation": "LAL"}, "LAL", "13", "NOP", "3"),
            ("LAL", "13"),
        )
        self.assertEqual(
            _boxscore_team_assignment({"id": "3", "abbreviation": "NO"}, "LAL", "13", "NOP", "3"),
            ("NOP", "3"),
        )
        self.assertIsNone(
            _boxscore_team_assignment({"id": "13", "abbreviation": "NOP"}, "LAL", "13", "NOP", "3")
        )
        self.assertIsNone(
            _boxscore_team_assignment({"id": "999", "abbreviation": "LAL"}, "LAL", "13", "NOP", "3")
        )

    def test_explicit_abbreviation_can_be_used_without_numeric_id(self):
        self.assertEqual(
            _boxscore_team_assignment({"abbreviation": "LAL"}, "LAL", "13", "NOP", "3"),
            ("LAL", "13"),
        )
        self.assertIsNone(
            _boxscore_team_assignment({"abbreviation": ""}, "LAL", "13", "NOP", "3")
        )


    def test_current_roster_parser_handles_flat_and_grouped_athletes(self):
        payload = {
            "athletes": [
                {"id": "100", "displayName": "Current Player"},
                {"position": "Guard", "items": [{"id": "101"}, {"id": "102"}]},
                {"displayName": "Missing ID"},
            ]
        }
        self.assertEqual(_parse_roster_player_ids(payload), {"100", "101", "102"})

    def test_current_roster_parser_returns_empty_for_missing_roster(self):
        self.assertEqual(_parse_roster_player_ids({}), set())

    def test_player_rows_are_filtered_by_team_specific_current_roster(self):
        import pandas as pd
        teams = [{"id": "13", "abbreviation": "LAL"}, {"id": "3", "abbreviation": "NOP"}, {"id": "21", "abbreviation": "PHX"}]
        rosters = {"LAL": {"100"}, "NOP": {"200"}, "PHX": {"300"}}
        rows = pd.DataFrame([
            {"TEAM_ID": "13", "TEAM_ABBREVIATION": "LAL", "PLAYER_ID": "100", "PLAYER_NAME": "Laker"},
            {"TEAM_ID": "13", "TEAM_ABBREVIATION": "LAL", "PLAYER_ID": "300", "PLAYER_NAME": "Wrongly tagged Sun"},
            {"TEAM_ID": "3", "TEAM_ABBREVIATION": "NOP", "PLAYER_ID": "200", "PLAYER_NAME": "Pelican"},
            {"TEAM_ID": "21", "TEAM_ABBREVIATION": "PHX", "PLAYER_ID": "100", "PLAYER_NAME": "Wrongly tagged Laker"},
        ])
        filtered = _filter_player_rows_to_current_rosters(rows, teams, rosters)
        self.assertEqual(set(filtered["PLAYER_NAME"]), {"Laker", "Pelican"})
        self.assertEqual(len(filtered), 2)


if __name__ == "__main__":
    unittest.main()
