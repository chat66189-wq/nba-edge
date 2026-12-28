import unittest
from datetime import date

import numpy as np

import pandas as pd

from nba_roster import (current_team_player_history, filter_injury_rows_for_team,
                        points_from_boxscore_means, build_matchup_status_rows,
                        displayed_total_from_sides, apply_report_statuses_to_roster,
                        has_valid_visible_player_stats, half_point_line, format_signed_half_line,
                        format_matchup_handicap_lines, normalize_player_name, absence_impact_profile,
                        append_report_only_absences, format_recommended_total_line,
                        build_player_prop_lines, _calibrate_player_probability,
                        _project_player_minutes, _adjusted_player_rates)


class RosterHistoryTests(unittest.TestCase):
    def test_unvalidated_player_probability_is_shrunk_toward_fifty(self):
        import numpy as np

        adjusted, label, adjustment_weight = _calibrate_player_probability(0.80, "PTS", {}, 6.0)
        self.assertGreater(adjusted, 0.50)
        self.assertLess(adjusted, 0.80)
        self.assertIn("Conservadora", label)
        self.assertGreater(adjustment_weight, 0.0)
        self.assertLess(adjustment_weight, 100.0)

    def test_validated_player_calibration_is_damped_by_player_evidence(self):
        class _FixedProbabilityModel:
            def predict_proba(self, frame):
                return np.tile(np.array([[0.20, 0.80]]), (len(frame), 1))

        calibrators = {"PTS": _FixedProbabilityModel()}
        diagnostics = {"PTS": {"Muestras": 1000, "Mejora Brier": 0.01}}
        high = _calibrate_player_probability(
            0.60, "PTS", calibrators, 12.0, diagnostics, role_shift=False
        )
        low = _calibrate_player_probability(
            0.60, "PTS", calibrators, 3.0, diagnostics, role_shift=True
        )
        self.assertGreater(high[0], 0.60)
        self.assertLess(high[0], 0.80)
        self.assertGreater(high[2], low[2])
        self.assertGreater(high[0], low[0])
        self.assertIn("ponderado", high[1])

    def test_player_prop_uses_stat_specific_effective_sample_size(self):
        from datetime import timedelta

        rows = []
        start = date(2026, 11, 1)
        for i in range(10):
            rows.append({
                "GAME_ID": f"00{i:08d}",
                "PLAYER_ID": "202",
                "PLAYER_NAME": "Sample Player",
                "TEAM_ABBREVIATION": "BOS",
                "GAME_DATE": (start + timedelta(days=i * 2)).isoformat(),
                "MIN_NUM": 30.0 + float(i % 3),
                "PTS": 15.0 + float(i % 5),
                "AST": np.nan if i < 4 else 4.0 + float(i % 3),
                "REB": 5.0 + float(i % 4),
                "BLK": float(i % 2),
                "STL": 1.0 + float(i % 2),
                "FG3M": 2.0 + float(i % 3),
                "FGM": 7.0 + float(i % 4),
                "FTM": 2.0 + float(i % 3),
                "TOV": 2.0 + float(i % 2),
                "OREB": 1.0 + float(i % 2),
                "DREB": 4.0 + float(i % 3),
            })
        lines, _, _ = build_player_prop_lines(
            pd.DataFrame(rows), "BOS", date(2026, 12, 1), n_simulations=2000, seed=17
        )
        points = lines.loc[lines["Estadística"].eq("Puntos")]
        assists = lines.loc[lines["Estadística"].eq("Asistencias")]
        pra = lines.loc[lines["Estadística"].eq("Puntos + Rebotes + Asistencias")]
        self.assertFalse(points.empty)
        self.assertFalse(assists.empty)
        self.assertFalse(pra.empty)
        points_n = float(points.iloc[0]["Muestra efectiva"])
        assists_n = float(assists.iloc[0]["Muestra efectiva"])
        self.assertGreater(points_n, assists_n)
        self.assertEqual(int(assists.iloc[0]["Muestra (PJ)"]), 6)
        self.assertEqual(int(pra.iloc[0]["Muestra (PJ)"]), 6)
        self.assertGreaterEqual(float(assists.iloc[0]["Peso del ajuste (%)"]), 0.0)
        self.assertLessEqual(float(assists.iloc[0]["Peso del ajuste (%)"]), 100.0)

    def test_player_prop_percentages_are_complementary_and_show_effective_sample(self):
        from datetime import timedelta

        rows = []
        start = date(2026, 11, 1)
        for i, (minutes, points) in enumerate([
            (30, 18), (32, 22), (28, 15), (34, 25), (31, 20), (29, 17), (33, 23)
        ]):
            rows.append({
                "GAME_ID": f"00{i:08d}",
                "PLAYER_ID": "101",
                "PLAYER_NAME": "Test Player",
                "TEAM_ABBREVIATION": "LAL",
                "GAME_DATE": (start + timedelta(days=i * 2)).isoformat(),
                "MIN_NUM": float(minutes),
                "PTS": float(points),
                "AST": float(4 + (i % 3)),
                "REB": float(5 + (i % 4)),
                "BLK": float(i % 2),
                "STL": float(1 + (i % 2)),
                "FG3M": float(2 + (i % 3)),
                "FGM": float(7 + (i % 4)),
                "FTM": float(2 + (i % 3)),
                "TOV": float(2 + (i % 2)),
                "OREB": float(1 + (i % 2)),
                "DREB": float(4 + (i % 3)),
            })
        lines, excluded, missing = build_player_prop_lines(
            pd.DataFrame(rows), "LAL", date(2026, 12, 20), n_simulations=2000, seed=7
        )
        self.assertFalse(lines.empty)
        points = lines.loc[lines["Estadística"] == "Puntos"]
        self.assertFalse(points.empty)
        sums = points["Más (%)"] + points["Menos (%)"]
        self.assertTrue(np.allclose(sums.to_numpy(float), 100.0, atol=1e-6))
        self.assertTrue(points["Muestra efectiva"].gt(0).all())
        self.assertTrue(points["Calibración"].notna().all())

    def test_player_minutes_projection_detects_recent_role_change(self):
        import numpy as np

        minutes = np.array([18, 19, 20, 18, 19, 20, 18, 19, 20, 19, 30, 31, 32, 31, 33], dtype=float)
        weights = np.power(0.5, np.arange(len(minutes) - 1, -1, -1) / 6.0)
        base, projected, dispersion, role_shift, trend = _project_player_minutes(minutes, weights)
        self.assertTrue(role_shift)
        self.assertEqual(trend, "Alza reciente")
        self.assertGreater(projected, base)
        self.assertGreaterEqual(dispersion, 1.0)

    def test_player_rate_shrinkage_uses_earlier_season_without_overwriting_data(self):
        import numpy as np

        baseline = pd.DataFrame({
            "MIN_NUM": [30, 30, 30, 30, 30, 30],
            "PTS": [12, 13, 12, 13, 12, 13],
        })
        observed = np.array([30, 28, 27], dtype=float)
        minutes = np.array([30, 30, 30], dtype=float)
        adjusted = _adjusted_player_rates(observed, minutes, baseline, "PTS", False)
        self.assertTrue(np.all(adjusted < observed / minutes))
        self.assertTrue(np.all(adjusted > 12.0 / 30.0))
        self.assertTrue(np.isfinite(adjusted).all())

    def test_older_cache_uses_its_own_latest_date_as_lookback_anchor(self):
        rows = pd.DataFrame([
            {"PLAYER_ID": "1", "PLAYER_NAME": "Laker One", "TEAM_ABBREVIATION": "LAL",
             "GAME_DATE": "2026-11-10", "MIN": 30},
            {"PLAYER_ID": "1", "PLAYER_NAME": "Laker One", "TEAM_ABBREVIATION": "LAL",
             "GAME_DATE": "2026-11-12", "MIN": 32},
            {"PLAYER_ID": "2", "PLAYER_NAME": "Pelican One", "TEAM_ABBREVIATION": "NOP",
             "GAME_DATE": "2026-11-11", "MIN": 28},
        ])
        eligible, active_ids, team_rows = current_team_player_history(rows, "LAL", date(2026, 12, 14))
        self.assertEqual(active_ids, {"1"})
        self.assertEqual(len(team_rows), 2)
        self.assertEqual(team_rows["TEAM_ABBREVIATION"].unique().tolist(), ["LAL"])
        self.assertEqual(eligible["PLAYER_ID"].nunique(), 2)

    def test_latest_team_assignment_excludes_player_after_trade(self):
        rows = pd.DataFrame([
            {"PLAYER_ID": "1", "PLAYER_NAME": "Traded Player", "TEAM_ABBREVIATION": "LAL",
             "GAME_DATE": "2026-11-01", "MIN": 25},
            {"PLAYER_ID": "1", "PLAYER_NAME": "Traded Player", "TEAM_ABBREVIATION": "NOP",
             "GAME_DATE": "2026-11-20", "MIN": 25},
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
             "GAME_DATE": "2026-11-01", "MIN": 28},
            {"PLAYER_ID": "7", "PLAYER_NAME": "Former Laker", "TEAM_ABBREVIATION": "NOP",
             "GAME_DATE": "2026-11-20", "MIN": 28},
        ])
        _, ids, team_rows = current_team_player_history(rows, "LAL", date(2026, 12, 14))
        self.assertEqual(ids, set())
        self.assertTrue(team_rows.empty)

    def test_ambiguous_latest_team_on_same_date_is_excluded(self):
        rows = pd.DataFrame([
            {"PLAYER_ID": "8", "PLAYER_NAME": "Ambiguous Player", "TEAM_ABBREVIATION": "LAL",
             "GAME_DATE": "2026-11-20", "GAME_ID": "001", "MIN": 20},
            {"PLAYER_ID": "8", "PLAYER_NAME": "Ambiguous Player", "TEAM_ABBREVIATION": "NOP",
             "GAME_DATE": "2026-11-20", "GAME_ID": "002", "MIN": 20},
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


    def test_injury_rows_are_strictly_scoped_to_requested_matchup_team(self):
        rows = pd.DataFrame([
            {"PLAYER_NAME": "Laker", "TEAM_ABBREVIATION": "LAL", "Status": "OUT"},
            {"PLAYER_NAME": "Pelican", "TEAM_ABBREVIATION": "NOP", "Status": "GTD"},
            {"PLAYER_NAME": "Bull", "TEAM_ABBREVIATION": "CHI", "Status": "OUT"},
            {"PLAYER_NAME": "Grizzly", "TEAM_ABBREVIATION": "MEM", "Status": "OUT"},
            {"PLAYER_NAME": "Sun", "TEAM_ABBREVIATION": "PHX", "Status": "OUT"},
            {"PLAYER_NAME": "Jazz", "TEAM_ABBREVIATION": "UTA", "Status": "OUT"},
        ])
        home = filter_injury_rows_for_team(rows, "LAL")
        away = filter_injury_rows_for_team(rows, "NOP")
        self.assertEqual(home["PLAYER_NAME"].tolist(), ["Laker"])
        self.assertEqual(away["PLAYER_NAME"].tolist(), ["Pelican"])
        self.assertTrue(home["TEAM_ABBREVIATION"].eq("LAL").all())
        self.assertTrue(away["TEAM_ABBREVIATION"].eq("NOP").all())

    def test_boxscore_points_match_displayed_two_three_and_free_throws(self):
        home = points_from_boxscore_means(21.7, 11.9, 16.4)
        away = points_from_boxscore_means(27.8, 13.4, 19.9)
        self.assertAlmostEqual(home, 95.5, places=7)
        self.assertAlmostEqual(away, 115.7, places=7)
        self.assertAlmostEqual(home + away, 211.2, places=7)

    def test_team_history_excludes_other_franchises_for_both_sides(self):
        rows = pd.DataFrame([
            {"PLAYER_ID": "1", "PLAYER_NAME": "Laker", "TEAM_ABBREVIATION": "LAL",
             "GAME_DATE": "2026-11-20", "MIN": 30},
            {"PLAYER_ID": "2", "PLAYER_NAME": "Pelican", "TEAM_ABBREVIATION": "NOP",
             "GAME_DATE": "2026-11-20", "MIN": 30},
            {"PLAYER_ID": "3", "PLAYER_NAME": "Bull", "TEAM_ABBREVIATION": "CHI",
             "GAME_DATE": "2026-11-20", "MIN": 30},
            {"PLAYER_ID": "4", "PLAYER_NAME": "Grizzly", "TEAM_ABBREVIATION": "MEM",
             "GAME_DATE": "2026-11-20", "MIN": 30},
        ])
        _, lal_ids, lal_rows = current_team_player_history(rows, "LAL", date(2026, 12, 14))
        _, nop_ids, nop_rows = current_team_player_history(rows, "NOP", date(2026, 12, 14))
        self.assertEqual(lal_ids, {"1"})
        self.assertEqual(nop_ids, {"2"})
        self.assertEqual(set(lal_rows["TEAM_ABBREVIATION"]), {"LAL"})
        self.assertEqual(set(nop_rows["TEAM_ABBREVIATION"]), {"NOP"})


    def test_current_roster_and_averages_exclude_previous_season_rows(self):
        rows = pd.DataFrame([
            {"PLAYER_ID": "1", "PLAYER_NAME": "Old Laker", "TEAM_ABBREVIATION": "LAL", "GAME_DATE": "2026-04-10", "GAME_ID": "old1", "MIN": 38, "PTS": 30},
            {"PLAYER_ID": "2", "PLAYER_NAME": "Traded Player", "TEAM_ABBREVIATION": "LAL", "GAME_DATE": "2026-11-11", "GAME_ID": "old2", "MIN": 35, "PTS": 25},
            {"PLAYER_ID": "2", "PLAYER_NAME": "Traded Player", "TEAM_ABBREVIATION": "NOP", "GAME_DATE": "2026-11-20", "GAME_ID": "new1", "MIN": 30, "PTS": 18},
            {"PLAYER_ID": "3", "PLAYER_NAME": "Current Laker", "TEAM_ABBREVIATION": "LAL", "GAME_DATE": "2026-11-21", "GAME_ID": "new2", "MIN": 32, "PTS": 22},
        ])
        _, lal_ids, lal_rows = current_team_player_history(rows, "LAL", date(2026, 12, 14))
        _, nop_ids, nop_rows = current_team_player_history(rows, "NOP", date(2026, 12, 14))
        self.assertEqual(lal_ids, {"3"})
        self.assertEqual(nop_ids, {"2"})
        self.assertEqual(set(lal_rows["PLAYER_NAME"]), {"Current Laker"})
        self.assertEqual(set(nop_rows["PLAYER_NAME"]), {"Traded Player"})
        self.assertTrue((lal_rows["GAME_DATE"] >= pd.Timestamp("2026-07-01")).all())
        self.assertTrue((nop_rows["GAME_DATE"] >= pd.Timestamp("2026-07-01")).all())

    def test_out_gtd_summary_contains_only_selected_matchup(self):
        matchups = [
            ("Los Angeles Lakers", "New Orleans Pelicans"),
            ("Memphis Grizzlies", "Golden State Warriors"),
            ("Phoenix Suns", "Atlanta Hawks"),
            ("Utah Jazz", "Minnesota Timberwolves"),
        ]
        edited = {
            "0_H": pd.DataFrame([
                {"PLAYER_NAME": "Laker OUT", "TEAM_ABBREVIATION": "LAL", "Status": "OUT", "MIN": 30},
                {"PLAYER_NAME": "Foreign Bull", "TEAM_ABBREVIATION": "CHI", "Status": "OUT", "MIN": 20},
            ]),
            "0_A": pd.DataFrame([
                {"PLAYER_NAME": "Pelican GTD", "TEAM_ABBREVIATION": "NOP", "Status": "GTD", "MIN": 25},
            ]),
            "1_H": pd.DataFrame([
                {"PLAYER_NAME": "Grizzly OUT", "TEAM_ABBREVIATION": "MEM", "Status": "OUT", "MIN": 28},
            ]),
            "2_H": pd.DataFrame([
                {"PLAYER_NAME": "Sun OUT", "TEAM_ABBREVIATION": "PHX", "Status": "OUT", "MIN": 26},
            ]),
            "3_H": pd.DataFrame([
                {"PLAYER_NAME": "Jazz OUT", "TEAM_ABBREVIATION": "UTA", "Status": "OUT", "MIN": 24},
            ]),
        }
        result = build_matchup_status_rows(edited, matchups, 0)
        self.assertEqual(set(result["Equipo"]), {"LAL", "NOP"})
        self.assertEqual(set(result["Jugador"]), {"Laker OUT", "Pelican GTD"})
        self.assertEqual(set(result["Partido"]), {"Los Angeles Lakers vs New Orleans Pelicans"})
        self.assertFalse({"MEM", "GSW", "PHX", "ATL", "UTA", "MIN", "CHI"} & set(result["Equipo"]))


    def test_report_partial_names_do_not_create_or_match_roster_rows(self):
        roster = pd.DataFrame([
            {"PLAYER_NAME": "Luka Doncic", "TEAM_ABBREVIATION": "LAL", "PTS": 28.4, "Status": "Activo"},
            {"PLAYER_NAME": "LeBron James", "TEAM_ABBREVIATION": "LAL", "PTS": 24.1, "Status": "Activo"},
        ])
        report = pd.DataFrame([
            {"PLAYER_NAME": "Luka", "TEAM_ABBREVIATION": "LAL", "Status": "OUT"},
            {"PLAYER_NAME": "James, LeBron", "TEAM_ABBREVIATION": "LAL", "Status": "GTD"},
            {"PLAYER_NAME": "Quentin Grimes", "TEAM_ABBREVIATION": "PHI", "Status": "OUT"},
        ])
        result = apply_report_statuses_to_roster(roster, report, "LAL")
        self.assertEqual(len(result), 2)
        self.assertEqual(result["PLAYER_NAME"].tolist(), ["Luka Doncic", "LeBron James"])
        self.assertEqual(result["Status"].tolist(), ["Activo", "GTD"])
        self.assertEqual(result["PTS"].tolist(), [28.4, 24.1])

    def test_displayed_total_equals_sum_of_displayed_team_values(self):
        self.assertEqual(displayed_total_from_sides(11.94, 13.36), 25.3)
        self.assertEqual(displayed_total_from_sides(42.24, 43.46), 85.7)
        self.assertEqual(displayed_total_from_sides(1.26, 2.24), 3.5)


    def test_player_rows_with_all_visible_stats_zero_are_rejected(self):
        self.assertFalse(has_valid_visible_player_stats({"MIN": 18, "PTS": 0, "REB": 0, "AST": 0, "FG3M": 0}))
        self.assertFalse(has_valid_visible_player_stats({"MIN": 0, "PTS": 10, "REB": 2, "AST": 1, "FG3M": 1}))
        self.assertFalse(has_valid_visible_player_stats({"MIN": 20, "PTS": None, "REB": None, "AST": None, "FG3M": None}))
        self.assertTrue(has_valid_visible_player_stats({"MIN": 18, "PTS": 0, "REB": 3, "AST": 0, "FG3M": 0}))
        self.assertTrue(has_valid_visible_player_stats({"MIN": 22, "PTS": 12, "REB": 2, "AST": 4, "FG3M": 1}))

    def test_comparison_total_is_exact_sum_of_displayed_one_decimal_values(self):
        cases = [
            (11.9, 13.4, 25.3),
            (42.2, 43.5, 85.7),
            (0.1, 0.2, 0.3),
            (2.6, 0.4, 3.0),
        ]
        for local, away, expected in cases:
            total = displayed_total_from_sides(local, away, 1)
            self.assertEqual(total, expected)
            self.assertEqual(f"{total:.1f}", f"{(local + away):.1f}")


    def test_half_point_betting_lines_for_positive_and_negative_values(self):
        cases = [(225.0, 225.5), (225.9, 225.5), (211.2, 211.5),
                 (-20.0, -19.5), (-20.8, -20.5), (1.2, 1.5)]
        for projected, expected in cases:
            self.assertEqual(half_point_line(projected), expected)
            self.assertTrue(f"{half_point_line(projected):.1f}".endswith(".5"))

    def test_signed_half_point_handicap_format(self):
        self.assertEqual(format_signed_half_line(-20.0), "-19.5")
        self.assertEqual(format_signed_half_line(1.2), "+1.5")
        self.assertEqual(format_signed_half_line(0.0), "+0.5")

    def test_half_point_line_rejects_non_finite_projection(self):
        with self.assertRaises(ValueError):
            half_point_line(float("nan"))


    def test_handicap_lines_assign_positive_to_home_underdog(self):
        # Cleveland 103.2 vs San Antonio 111.0: home margin = -7.8.
        home_line, away_line = format_matchup_handicap_lines(103.2 - 111.0)
        self.assertEqual(home_line, "+7.5")
        self.assertEqual(away_line, "-7.5")

    def test_handicap_lines_assign_negative_to_home_favorite(self):
        home_line, away_line = format_matchup_handicap_lines(118.4 - 110.1)
        self.assertEqual(home_line, "-8.5")
        self.assertEqual(away_line, "+8.5")

    def test_equal_projection_has_no_favorite_label(self):
        self.assertEqual(format_matchup_handicap_lines(0.0), ("-0.5", "-0.5"))

    def test_handicap_lines_reject_non_finite_margin(self):
        with self.assertRaises(ValueError):
            format_matchup_handicap_lines(float("inf"))

    def test_player_name_normalizer_handles_accents_order_and_suffixes(self):
        self.assertEqual(normalize_player_name("García, José Jr."), "josegarcia")
        self.assertEqual(normalize_player_name("Jose Garcia"), "josegarcia")
        self.assertEqual(normalize_player_name("James, LeBron III"), "lebronjames")

    def test_probable_status_remains_available_not_gtd(self):
        from nba_roster import classify_injury_status
        self.assertEqual(classify_injury_status("Probable"), "Activo")
        self.assertEqual(classify_injury_status("Questionable"), "GTD")
        self.assertEqual(classify_injury_status("Suspended"), "OUT")

    def test_report_only_absences_are_retained_without_cross_team_or_partial_matches(self):
        roster = pd.DataFrame([
            {"PLAYER_NAME": "LeBron James", "TEAM_ABBREVIATION": "LAL", "Status": "Activo",
             "MIN": 35, "PTS": 25, "REB": 7, "AST": 8, "USAGE_PROXY": 27, "HAS_HISTORY": True},
        ])
        report = pd.DataFrame([
            {"PLAYER_NAME": "García, José Jr.", "TEAM_ABBREVIATION": "LAL", "Status": "OUT",
             "Motivo": "Suspension"},
            {"PLAYER_NAME": "Luka", "TEAM_ABBREVIATION": "LAL", "Status": "OUT"},
            {"PLAYER_NAME": "Foreign Player", "TEAM_ABBREVIATION": "PHI", "Status": "OUT"},
        ])
        result = append_report_only_absences(roster, report, "LAL")
        self.assertEqual(set(result["PLAYER_NAME"]), {"LeBron James", "García, José Jr."})
        missing_history = result.loc[result["PLAYER_NAME"] == "García, José Jr."].iloc[0]
        self.assertFalse(bool(missing_history["HAS_HISTORY"]))
        self.assertEqual(missing_history["Status"], "OUT")
        self.assertEqual(absence_impact_profile(missing_history)["weight"], 0.0)

    def test_star_and_marginal_absence_have_proportionate_impact_weights(self):
        star = absence_impact_profile({
            "MIN": 34, "PTS": 27, "REB": 8, "AST": 7, "USAGE_PROXY": 28, "HAS_HISTORY": True
        })
        reserve = absence_impact_profile({
            "MIN": 8, "PTS": 2, "REB": 1, "AST": 0.5, "USAGE_PROXY": 8, "HAS_HISTORY": True
        })
        self.assertEqual(star["tier"], "Estrella/titular clave")
        self.assertEqual(star["weight"], 1.0)
        self.assertIn("Marginal", reserve["tier"])
        self.assertLess(reserve["weight"], 0.1)

    def test_recommended_total_pick_is_always_a_one_decimal_half_line(self):
        self.assertEqual(format_recommended_total_line(214.2), "214.5")
        self.assertEqual(format_recommended_total_line(223.5), "223.5")
        self.assertEqual(format_recommended_total_line(224.8), "224.5")


    def test_player_props_generate_all_four_markets_consecutive_half_lines(self):
        rows = []
        for index in range(12):
            game_date = (pd.Timestamp("2026-11-01") + pd.Timedelta(days=index * 3)).date().isoformat()
            rows.append({
                "GAME_ID": f"0026{index:06d}", "PLAYER_ID": "101",
                "PLAYER_NAME": "Test Player", "TEAM_ABBREVIATION": "LAL",
                "GAME_DATE": game_date, "MIN_NUM": 28 + (index % 4),
                "PTS": 18 + (index % 7), "AST": 4 + (index % 3),
                "REB": 5 + (index % 4), "BLK": index % 3, "STL": index % 2,
                "FGM": 7 + (index % 4), "FG3M": 2 + (index % 2), "FTM": 3 + (index % 3),
                "TOV": 1 + (index % 3), "OREB": 1 + (index % 2), "DREB": 4 + (index % 3),
            })
        status = pd.DataFrame([{
            "PLAYER_ID": "101", "PLAYER_NAME": "Test Player",
            "TEAM_ABBREVIATION": "LAL", "Status": "GTD",
        }])
        lines, excluded, missing = build_player_prop_lines(
            pd.DataFrame(rows), "LAL", date(2026, 12, 26),
            status_rows=status, n_simulations=2500, seed=123,
        )
        self.assertFalse(lines.empty)
        self.assertTrue({"Puntos", "Asistencias", "Rebotes", "Tapones", "Dobles anotados", "Triples anotados", "Puntos + Rebotes + Asistencias"}.issubset(set(lines["Estadística"])))
        self.assertTrue(lines["Línea"].map(lambda value: round(float(value) % 1, 1) == 0.5).all())
        self.assertTrue((lines["Más (%)"] + lines["Menos (%)"]).between(99.9, 100.1).all())
        self.assertTrue(lines["Estado"].eq("GTD · condicionada a jugar").all())
        self.assertTrue(lines["Muestra (PJ)"].eq(12).all())
        self.assertTrue(excluded.empty)
        self.assertTrue(missing.empty)

    def test_player_props_exclude_out_players(self):
        rows = []
        for index in range(8):
            game_date = (pd.Timestamp("2026-11-01") + pd.Timedelta(days=index * 3)).date().isoformat()
            rows.append({
                "GAME_ID": f"0027{index:06d}", "PLAYER_ID": "202",
                "PLAYER_NAME": "Out Player", "TEAM_ABBREVIATION": "BOS",
                "GAME_DATE": game_date, "MIN_NUM": 25,
                "PTS": 12, "AST": 3, "REB": 4, "BLK": 1, "STL": 1,
                "FGM": 5, "FG3M": 1, "FTM": 1, "TOV": 2, "OREB": 1, "DREB": 3,
            })
        status = pd.DataFrame([{
            "PLAYER_ID": "202", "PLAYER_NAME": "Out Player",
            "TEAM_ABBREVIATION": "BOS", "Status": "OUT",
        }])
        lines, excluded, missing = build_player_prop_lines(
            pd.DataFrame(rows), "BOS", date(2026, 12, 26),
            status_rows=status, n_simulations=2500, seed=456,
        )
        self.assertTrue(lines.empty)
        self.assertEqual(excluded["Jugador"].tolist(), ["Out Player"])
        self.assertTrue(missing.empty)

if __name__ == "__main__":
    unittest.main()
