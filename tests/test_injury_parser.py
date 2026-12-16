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

    def test_suspension_rest_injury_management_and_g_league_are_absences(self):
        text = """
        Philadelphia 76ers
        Player One | Out | Injury/Illness - Hamstring
        Player Two | Suspended
        Player Three | Injury Management
        Player Four | G League - On Assignment
        Player Five | Rest
        """
        rows = parse_injury_report_text(text, ALIASES)
        by_name = {row["PLAYER_NAME"]: row for row in rows}
        self.assertEqual(set(by_name), {"Player One", "Player Two", "Player Three", "Player Four", "Player Five"})
        self.assertTrue(all(row["Status"] == "OUT" for row in rows))
        self.assertIn("Hamstring", by_name["Player One"]["Motivo"])

    def test_accents_comma_order_and_suffixes_deduplicate_to_one_player(self):
        text = """
        Los Angeles Lakers
        García, José Jr. | Out | Injury/Illness - Knee
        Jose Garcia | Questionable | Injury/Illness - Knee
        """
        rows = parse_injury_report_text(text, ALIASES)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["Status"], "OUT")

    def test_split_cells_keep_reason_after_status(self):
        text = """
        Los Angeles Lakers
        James, LeBron III
        Out
        Injury Management
        """
        rows = parse_injury_report_text(text, ALIASES)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["Status"], "OUT")
        self.assertIn("Injury Management", rows[0]["Motivo"])

    def test_not_yet_submitted_rows_are_ignored(self):
        text = "Brooklyn Nets NOT YET SUBMITTED"
        self.assertEqual(parse_injury_report_text(text, ALIASES), [])


if __name__ == "__main__":
    unittest.main()
