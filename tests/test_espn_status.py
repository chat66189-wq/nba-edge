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


if __name__ == "__main__":
    unittest.main()
