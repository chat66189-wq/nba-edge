import unittest

from nba_data_provider import _event_is_completed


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


if __name__ == "__main__":
    unittest.main()
