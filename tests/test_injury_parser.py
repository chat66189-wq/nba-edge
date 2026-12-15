import unittest

from nba_injury_parser import parse_injury_report_text


ALIASES = [
    ("Philadelphia 76ers", "PHI"),
    ("Orlando Magic", "ORL"),
    ("Los Angeles Lakers", "LAL"),
]


class InjuryReportParserTests(unittest.TestCase):
    def test_current_tabular_row_layout(self):
        text = """
        Game Date Game Time Matchup Team Player Name Current Status Reason
        12/14/2026 07:00 (ET) PHI@ORL Philadelphia 76ers Brown, Jaylen Out Injury/Illness - Left Hamstring
        12/14/2026 07:00 (ET) PHI@ORL Orlando Magic Banchero, Paolo Out Injury/Illness - Ankle
        12/14/2026 07:00 (ET) PHI@ORL Orlando Magic Isaac, Jonathan Questionable Injury/Illness - Knee
        """
        rows = parse_injury_report_text(text, ALIASES)
        by_name = {r["PLAYER_NAME"]: r for r in rows}
        self.assertEqual(by_name["Brown, Jaylen"]["TEAM_ABBREVIATION"], "PHI")
        self.assertEqual(by_name["Brown, Jaylen"]["Status"], "OUT")
        self.assertEqual(by_name["Banchero, Paolo"]["Status"], "OUT")
        self.assertEqual(by_name["Isaac, Jonathan"]["Status"], "GTD")

    def test_split_team_player_and_status_cells(self):
        text = """
        Los Angeles Lakers
        Doncic, Luka
        Out
        Reaves, Austin
        Probable
        """
        rows = parse_injury_report_text(text, ALIASES)
        self.assertEqual([(r["PLAYER_NAME"], r["Status"]) for r in rows],
                         [("Doncic, Luka", "OUT"), ("Reaves, Austin", "Activo")])

    def test_not_yet_submitted_rows_are_ignored(self):
        text = "Brooklyn Nets NOT YET SUBMITTED"
        self.assertEqual(parse_injury_report_text(text, ALIASES), [])


if __name__ == "__main__":
    unittest.main()
