import unittest

import numpy as np
import pandas as pd

from nba_advanced import (
    WeightedEnsemble,
    learn_ensemble_weights,
    fit_market_calibrators,
    calibrate_probability,
    calibrate_settlement_probabilities,
    sample_joint_residuals,
    simulation_summary,
    best_over_under_pick,
    fit_regulation_result_calibrator,
    calibrate_regulation_outcomes,
)


class _ConstantModel:
    def __init__(self, value):
        self.value = float(value)

    def predict(self, frame):
        return np.full(len(frame), self.value, dtype=float)


class AdvancedModelingTests(unittest.TestCase):
    def test_ensemble_weights_favor_lower_calibration_error_and_sum_to_one(self):
        actual = np.linspace(80.0, 120.0, 60)
        predictions = {
            "preciso": actual + np.sin(np.arange(60)) * 0.2,
            "medio": actual + np.sin(np.arange(60)) * 4.0,
            "ruidoso": actual + np.sin(np.arange(60)) * 12.0,
        }
        names, weights = learn_ensemble_weights(predictions, actual)
        self.assertEqual(names, ["preciso", "medio", "ruidoso"])
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=8)
        self.assertGreater(weights[0], weights[1])
        self.assertGreater(weights[1], weights[2])
        self.assertTrue((weights > 0).all())

    def test_weighted_ensemble_predicts_weighted_mean(self):
        model = WeightedEnsemble(
            estimators=[_ConstantModel(100), _ConstantModel(110), _ConstantModel(90)],
            weights=np.array([0.5, 0.3, 0.2]),
            names=["gradient", "extra_trees", "ridge"],
        )
        result = model.predict(pd.DataFrame({"x": [1, 2, 3]}))
        np.testing.assert_allclose(result, np.array([101.0, 101.0, 101.0]))

    def test_calibrators_are_fitted_for_distinct_market_families(self):
        rng = np.random.default_rng(22)
        n = 90
        pred_home = rng.normal(113, 7, n)
        pred_away = rng.normal(111, 7, n)
        data = {
            "PRED_PTS_HOME": pred_home,
            "PRED_PTS_AWAY": pred_away,
            "PTS_HOME": pred_home + rng.normal(0.8, 10, n),
            "PTS_AWAY": pred_away + rng.normal(-0.5, 10, n),
        }
        for stat, center, spread in [
            ("REB", 43, 5), ("OREB", 10, 2), ("DREB", 33, 4),
            ("AST", 25, 4), ("FG3M", 12, 3), ("TOV", 13, 3),
            ("BLK", 5, 2), ("FTM", 17, 4), ("FGM", 40, 5), ("PF", 19, 4),
        ]:
            ph = rng.normal(center, spread, n)
            pa = rng.normal(center, spread, n)
            data[f"PRED_{stat}_HOME"] = ph
            data[f"PRED_{stat}_AWAY"] = pa
            data[f"{stat}_HOME"] = ph + rng.normal(0, spread, n)
            data[f"{stat}_AWAY"] = pa + rng.normal(0, spread, n)
        calibrators = fit_market_calibrators(pd.DataFrame(data))
        self.assertIn("margin", calibrators)
        self.assertIn("total_pts", calibrators)
        self.assertIn("team_pts", calibrators)
        self.assertIn("stat_total_REB", calibrators)
        self.assertIn("stat_team_AST", calibrators)
        low = calibrate_probability(calibrators, "margin", 0.25)
        high = calibrate_probability(calibrators, "margin", 0.75)
        self.assertTrue(0.0 < low < high < 1.0)

    def test_settlement_calibration_preserves_probability_mass_and_push(self):
        rng = np.random.default_rng(9)
        n = 90
        pred = rng.normal(0, 8, n)
        actual = pred + rng.normal(0, 9, n)
        rows = pd.DataFrame({
            "PRED_PTS_HOME": 112 + pred / 2,
            "PRED_PTS_AWAY": 112 - pred / 2,
            "PTS_HOME": 112 + actual / 2,
            "PTS_AWAY": 112 - actual / 2,
        })
        models = fit_market_calibrators(rows)
        win, push, loss = calibrate_settlement_probabilities(
            models, "margin", 0.52, 0.08, 0.40, higher_is_win=True
        )
        self.assertAlmostEqual(win + push + loss, 1.0, places=8)
        self.assertAlmostEqual(push, 0.08, places=8)

    def test_uncalibrated_probabilities_shrink_using_historical_sample_size(self):
        raw_win, raw_push, raw_loss = 0.80, 0.0, 0.20
        win, push, loss = calibrate_settlement_probabilities(
            {}, "new_market", raw_win, raw_push, raw_loss,
            higher_is_win=True, effective_sample_size=40,
        )
        self.assertLess(win, raw_win)
        self.assertGreater(win, 0.50)
        self.assertAlmostEqual(win + push + loss, 1.0, places=8)

    def test_uncalibrated_under_probability_shrinks_symmetrically(self):
        under, push, over = calibrate_settlement_probabilities(
            {}, "new_market", 0.80, 0.0, 0.20,
            higher_is_win=False, effective_sample_size=40,
        )
        self.assertLess(under, 0.80)
        self.assertGreater(under, 0.50)
        self.assertAlmostEqual(under + push + over, 1.0, places=8)

    def test_joint_residual_sampling_keeps_each_game_row_together(self):
        independent = np.array([[1, 10], [2, 20], [3, 30], [4, 40]], dtype=float)
        pace = np.array([0.1, 0.2, 0.3, 0.4])
        beta = np.array([2.0, 3.0])
        seed = 321
        expected_rng = np.random.default_rng(seed)
        indices = expected_rng.integers(0, len(independent), size=20)
        expected = independent[indices] + np.outer(pace[indices], beta)
        actual = sample_joint_residuals(
            independent, pace, beta, 20, np.random.default_rng(seed)
        )
        np.testing.assert_allclose(actual, expected)

    def test_best_points_pick_selects_more_likely_over_side(self):
        values = np.array([101.0] * 70 + [98.0] * 30)
        pick = best_over_under_pick(values, float(values.mean()), {}, "total_pts")
        self.assertEqual(pick["side"], "over")
        self.assertEqual(pick["label"], "MÁS")
        self.assertEqual(pick["line"], 100.5)
        self.assertAlmostEqual(pick["p_win"], 0.70, places=8)

    def test_best_points_pick_selects_more_likely_under_side(self):
        values = np.array([99.0] * 70 + [102.0] * 30)
        pick = best_over_under_pick(values, float(values.mean()), {}, "team_pts")
        self.assertEqual(pick["side"], "under")
        self.assertEqual(pick["label"], "MENOS")
        self.assertEqual(pick["line"], 99.5)
        self.assertAlmostEqual(pick["p_win"], 0.70, places=8)

    def test_ensemble_keeps_validation_mae_for_ui_diagnostics(self):
        model = WeightedEnsemble(
            estimators=[_ConstantModel(1), _ConstantModel(2)],
            weights=np.array([0.6, 0.4]),
            names=["best", "alternate"],
            validation_mae={"best": 0.5, "alternate": 1.5},
        )
        self.assertEqual(model.validation_mae["best"], 0.5)
        self.assertEqual(model.validation_mae["alternate"], 1.5)

    def test_regulation_outcome_calibrator_uses_overtime_as_regulation_draw(self):
        rng = np.random.default_rng(2026)
        n = 150
        predicted_margin = rng.normal(0.0, 11.0, n)
        overtime = np.zeros(n, dtype=bool)
        overtime[rng.choice(n, size=12, replace=False)] = True
        actual_margin = predicted_margin + rng.normal(0.0, 12.0, n)
        actual_margin[overtime] = 0.0
        minutes = np.where(overtime, 265.0, 240.0)
        frame = pd.DataFrame({
            "PRED_PTS_HOME": 112.0 + predicted_margin / 2.0,
            "PRED_PTS_AWAY": 112.0 - predicted_margin / 2.0,
            "REG_PTS_HOME": 112.0 + actual_margin / 2.0,
            "REG_PTS_AWAY": 112.0 - actual_margin / 2.0,
            "MIN_NUM_HOME": minutes,
            "MIN_NUM_AWAY": minutes,
        })
        calibrator = fit_regulation_result_calibrator(frame)
        self.assertIn("home_model", calibrator)
        self.assertEqual(calibrator["draw_count"], 12)
        home, draw, away = calibrate_regulation_outcomes(
            calibrator, 0.62, 0.04, 0.34, predicted_margin=8.0
        )
        self.assertAlmostEqual(home + draw + away, 1.0, places=8)
        self.assertGreater(draw, 0.0)
        self.assertGreater(home, away)

    def test_regulation_outcome_calibrator_requires_observed_overtime_games(self):
        n = 100
        predicted_margin = np.linspace(-15.0, 15.0, n)
        frame = pd.DataFrame({
            "PRED_PTS_HOME": 110.0 + predicted_margin / 2.0,
            "PRED_PTS_AWAY": 110.0 - predicted_margin / 2.0,
            "REG_PTS_HOME": 110.0 + predicted_margin / 2.0,
            "REG_PTS_AWAY": 110.0 - predicted_margin / 2.0,
            "MIN_NUM_HOME": np.full(n, 240.0),
            "MIN_NUM_AWAY": np.full(n, 240.0),
        })
        self.assertEqual(fit_regulation_result_calibrator(frame), {})

    def test_simulation_summary_reports_ordered_prediction_intervals(self):
        margin = np.linspace(-20, 20, 101)
        total = 224 + np.sin(np.linspace(0, 8 * np.pi, len(margin))) * 10
        home = np.maximum(0, (total + margin) / 2)
        away = np.maximum(0, (total - margin) / 2)
        summary = simulation_summary({
            "margin": margin,
            "total_points": home + away,
            "home": {"PTS": home},
            "away": {"PTS": away},
        })
        self.assertLess(summary["margin_p10"], summary["margin_p50"])
        self.assertLess(summary["margin_p50"], summary["margin_p90"])
        self.assertLess(summary["total_p10"], summary["total_p90"])
        self.assertGreater(summary["home_win_mcse"], 0)
        self.assertGreaterEqual(summary["close_game_5"], 0.0)
        self.assertGreaterEqual(summary["home_blowout_15"], 0.0)
        self.assertGreaterEqual(summary["away_blowout_15"], 0.0)


if __name__ == "__main__":
    unittest.main()
