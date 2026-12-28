"""Herramientas gratuitas de ensemble, calibración y simulación para NBA EDGE.

No realiza llamadas de red. Todas las funciones trabajan con los historiales locales
y con estimaciones producidas por el motor principal.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import floor
from statistics import NormalDist
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression


@dataclass
class WeightedEnsemble:
    """Promedio ponderado de regresores heterogéneos."""

    estimators: list[Any]
    weights: np.ndarray
    names: list[str]
    validation_mae: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.weights = np.asarray(self.weights, dtype=float).reshape(-1)
        if not self.estimators or len(self.estimators) != len(self.weights):
            raise ValueError("El ensemble necesita un peso por cada estimador.")
        if len(self.names) != len(self.estimators):
            raise ValueError("El ensemble necesita un nombre por cada estimador.")
        if not np.isfinite(self.weights).all() or (self.weights < 0).any() or self.weights.sum() <= 0:
            raise ValueError("Los pesos del ensemble deben ser finitos, no negativos y sumar más que cero.")
        self.weights = self.weights / self.weights.sum()

    def predict(self, frame: Any) -> np.ndarray:
        predictions = np.vstack([
            np.asarray(model.predict(frame), dtype=float).reshape(-1)
            for model in self.estimators
        ])
        if not np.isfinite(predictions).all():
            raise ValueError("Uno de los modelos del ensemble produjo una predicción no finita.")
        return np.average(predictions, axis=0, weights=self.weights)


def learn_ensemble_weights(
    predictions: Mapping[str, Sequence[float]],
    actual: Sequence[float],
    equal_shrinkage: float = 0.30,
) -> tuple[list[str], np.ndarray]:
    """Pondera por error de calibración, contrayendo hacia pesos iguales para evitar sobreajuste."""
    names = list(predictions)
    y = np.asarray(actual, dtype=float).reshape(-1)
    if len(names) < 2 or len(y) < 20:
        raise ValueError("Se requieren al menos dos modelos y 20 observaciones para ponderar el ensemble.")
    maes = []
    for name in names:
        pred = np.asarray(predictions[name], dtype=float).reshape(-1)
        if len(pred) != len(y) or not np.isfinite(pred).all():
            raise ValueError(f"Predicciones inválidas o de longitud distinta para {name}.")
        maes.append(float(np.mean(np.abs(y - pred))))
    if not np.isfinite(maes).all():
        raise ValueError("No se pudieron calcular errores finitos para los modelos.")
    inverse = 1.0 / np.maximum(np.asarray(maes), 0.25)
    inverse = inverse / inverse.sum()
    equal = np.full(len(names), 1.0 / len(names), dtype=float)
    shrink = float(np.clip(equal_shrinkage, 0.0, 1.0))
    weights = shrink * equal + (1.0 - shrink) * inverse
    weights = np.clip(weights, 0.10, 0.75)
    weights = weights / weights.sum()
    return names, weights


def _logit(probability: np.ndarray | float) -> np.ndarray:
    p = np.clip(np.asarray(probability, dtype=float), 0.002, 0.998)
    return np.log(p / (1.0 - p))


def fit_market_calibrators(cal_pairs: Any) -> dict[str, LogisticRegression]:
    """Ajusta Platt scaling por mercado usando solo el bloque temporal de calibración.

    Para cada observación se generan umbrales alrededor de la predicción con una
    escala de error calculada en el mismo bloque. El último bloque de backtest queda
    totalmente separado y solo evalúa los calibradores ya ajustados.
    """
    if cal_pairs is None or len(cal_pairs) < 35:
        return {}

    samples: dict[str, list[float]] = {}
    labels: dict[str, list[int]] = {}
    z_grid = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)

    def add_family(key: str, predicted: Sequence[float], observed: Sequence[float]) -> None:
        pred = np.asarray(predicted, dtype=float).reshape(-1)
        actual = np.asarray(observed, dtype=float).reshape(-1)
        valid = np.isfinite(pred) & np.isfinite(actual)
        pred, actual = pred[valid], actual[valid]
        if len(pred) < 35:
            return
        errors = actual - pred
        scale = max(float(np.sqrt(np.mean(np.square(errors)))), 0.75)
        family_x = samples.setdefault(key, [])
        family_y = labels.setdefault(key, [])
        for z in z_grid:
            raw_over_probability = float(NormalDist().cdf(-z))
            threshold = pred + z * scale
            family_x.extend([raw_over_probability] * len(pred))
            family_y.extend((actual > threshold).astype(int).tolist())

    required = {
        "PRED_PTS_HOME", "PRED_PTS_AWAY", "PTS_HOME", "PTS_AWAY",
    }
    if not required.issubset(set(cal_pairs.columns)):
        return {}

    add_family(
        "margin",
        cal_pairs["PRED_PTS_HOME"].to_numpy(float) - cal_pairs["PRED_PTS_AWAY"].to_numpy(float),
        cal_pairs["PTS_HOME"].to_numpy(float) - cal_pairs["PTS_AWAY"].to_numpy(float),
    )
    add_family(
        "total_pts",
        cal_pairs["PRED_PTS_HOME"].to_numpy(float) + cal_pairs["PRED_PTS_AWAY"].to_numpy(float),
        cal_pairs["PTS_HOME"].to_numpy(float) + cal_pairs["PTS_AWAY"].to_numpy(float),
    )
    add_family(
        "team_pts",
        np.concatenate([cal_pairs["PRED_PTS_HOME"].to_numpy(float), cal_pairs["PRED_PTS_AWAY"].to_numpy(float)]),
        np.concatenate([cal_pairs["PTS_HOME"].to_numpy(float), cal_pairs["PTS_AWAY"].to_numpy(float)]),
    )

    for stat in ("REB", "OREB", "DREB", "AST", "FG3M", "TOV", "BLK", "FTM", "FGM", "PF"):
        pred_home, pred_away = f"PRED_{stat}_HOME", f"PRED_{stat}_AWAY"
        actual_home, actual_away = f"{stat}_HOME", f"{stat}_AWAY"
        if not {pred_home, pred_away, actual_home, actual_away}.issubset(set(cal_pairs.columns)):
            continue
        add_family(
            f"stat_total_{stat}",
            cal_pairs[pred_home].to_numpy(float) + cal_pairs[pred_away].to_numpy(float),
            cal_pairs[actual_home].to_numpy(float) + cal_pairs[actual_away].to_numpy(float),
        )
        add_family(
            f"stat_team_{stat}",
            np.concatenate([cal_pairs[pred_home].to_numpy(float), cal_pairs[pred_away].to_numpy(float)]),
            np.concatenate([cal_pairs[actual_home].to_numpy(float), cal_pairs[actual_away].to_numpy(float)]),
        )

    fitted: dict[str, LogisticRegression] = {}
    for key, raw_values in samples.items():
        y = np.asarray(labels[key], dtype=int)
        if len(y) < 100 or len(np.unique(y)) < 2:
            continue
        x = _logit(np.asarray(raw_values, dtype=float)).reshape(-1, 1)
        model = LogisticRegression(C=0.35, solver="lbfgs", max_iter=1000)
        model.fit(x, y)
        # Una calibración invertida suele indicar una muestra inestable; en ese
        # mercado se conserva la probabilidad original en lugar de invertirla.
        if float(model.coef_[0, 0]) > 0:
            fitted[key] = model
    return fitted


def calibrate_probability(
    calibrators: Mapping[str, LogisticRegression] | None,
    market_key: str,
    raw_probability: float,
) -> float:
    raw = float(np.clip(raw_probability, 0.001, 0.999))
    model = (calibrators or {}).get(market_key)
    if model is None:
        return raw
    calibrated = float(model.predict_proba(_logit(raw).reshape(1, -1))[0, 1])
    return float(np.clip(calibrated, 0.001, 0.999))


def calibrate_settlement_probabilities(
    calibrators: Mapping[str, LogisticRegression] | None,
    market_key: str,
    p_win: float,
    p_push: float,
    p_loss: float,
    higher_is_win: bool = True,
    effective_sample_size: float | None = None,
) -> tuple[float, float, float]:
    """Calibrate settlement odds; shrink uncalibrated probabilities when sample size is known."""
    win = max(0.0, float(p_win))
    push = max(0.0, float(p_push))
    loss = max(0.0, float(p_loss))
    decisive = win + loss
    if decisive <= 0:
        return 0.0, 1.0, 0.0
    raw_higher = win / decisive if higher_is_win else loss / decisive
    model = (calibrators or {}).get(market_key)
    if model is not None:
        calibrated_higher = calibrate_probability(calibrators, market_key, raw_higher)
    elif effective_sample_size is not None and np.isfinite(float(effective_sample_size)):
        # Monte Carlo draw count is not independent evidence. Use the historical
        # residual-pool size and a neutral prior to temper unsupported tail probabilities.
        evidence = float(np.clip(effective_sample_size, 1.0, 200.0))
        prior_strength = 15.0
        calibrated_higher = (
            raw_higher * evidence + 0.5 * prior_strength
        ) / (evidence + prior_strength)
    else:
        calibrated_higher = raw_higher
    calibrated_win = decisive * (calibrated_higher if higher_is_win else 1.0 - calibrated_higher)
    calibrated_loss = decisive - calibrated_win
    total = calibrated_win + push + calibrated_loss
    if total <= 0:
        return 0.0, 1.0, 0.0
    return calibrated_win / total, push / total, calibrated_loss / total



def fit_regulation_result_calibrator(cal_pairs: Any) -> dict[str, Any]:
    """Fits a separate 3-way regulation result model from chronological calibration games.

    Team game logs expose total team minutes. Games above 240 minutes reached overtime,
    which is a direct label for a tie after 48 minutes. Non-overtime games provide the
    home/away regulation winner labels. No overtime score is misclassified as a regulation
    winner.
    """
    required = {
        "PRED_PTS_HOME", "PRED_PTS_AWAY", "REG_PTS_HOME", "REG_PTS_AWAY",
        "MIN_NUM_HOME", "MIN_NUM_AWAY",
    }
    if cal_pairs is None or len(cal_pairs) < 50 or not required.issubset(set(cal_pairs.columns)):
        return {}

    pred_margin = (
        np.asarray(cal_pairs["PRED_PTS_HOME"], dtype=float)
        - np.asarray(cal_pairs["PRED_PTS_AWAY"], dtype=float)
    )
    actual_margin = (
        np.asarray(cal_pairs["REG_PTS_HOME"], dtype=float)
        - np.asarray(cal_pairs["REG_PTS_AWAY"], dtype=float)
    )
    home_minutes = np.asarray(cal_pairs["MIN_NUM_HOME"], dtype=float)
    away_minutes = np.asarray(cal_pairs["MIN_NUM_AWAY"], dtype=float)
    valid = (
        np.isfinite(pred_margin) & np.isfinite(actual_margin)
        & np.isfinite(home_minutes) & np.isfinite(away_minutes)
    )
    pred_margin = np.asarray(pred_margin[valid], dtype=float)
    actual_margin = np.asarray(actual_margin[valid], dtype=float)
    home_minutes = np.asarray(home_minutes[valid], dtype=float)
    away_minutes = np.asarray(away_minutes[valid], dtype=float)
    overtime = (home_minutes > 240.5) | (away_minutes > 240.5)
    sample_size = int(len(overtime))
    draw_count = int(overtime.sum())
    non_overtime = ~overtime
    home_win = (actual_margin[non_overtime] > 0).astype(int)
    if (
        sample_size < 50 or draw_count < 2 or int(non_overtime.sum()) < 35
        or len(np.unique(home_win)) < 2
        or min(int((home_win == 0).sum()), int((home_win == 1).sum())) < 10
    ):
        return {}

    model = LogisticRegression(C=0.15, solver="lbfgs", max_iter=1000)
    model.fit(pred_margin[non_overtime].reshape(-1, 1), home_win)
    # Beta prior with a 5% mean prevents a tiny calibration block from producing
    # an implausible regulation-draw frequency.
    draw_rate = float((draw_count + 2.0) / (sample_size + 40.0))
    return {
        "home_model": model,
        "draw_rate": draw_rate,
        "sample_size": sample_size,
        "draw_count": draw_count,
    }


def calibrate_regulation_outcomes(
    calibrator: Mapping[str, Any] | None,
    p_home: float,
    p_draw: float,
    p_away: float,
    predicted_margin: float,
) -> tuple[float, float, float]:
    """Return calibrated home/draw/away probabilities, preserving total probability mass."""
    raw = np.asarray([p_home, p_draw, p_away], dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("Las probabilidades de Resultado deben ser finitas.")
    raw = np.clip(raw, 0.0, None)
    if raw.sum() <= 0:
        raw = np.asarray([1.0 / 3.0] * 3, dtype=float)
    else:
        raw = raw / raw.sum()

    config = calibrator or {}
    model = config.get("home_model")
    if model is None:
        return float(raw[0]), float(raw[1]), float(raw[2])

    margin = float(predicted_margin)
    if not np.isfinite(margin):
        return float(raw[0]), float(raw[1]), float(raw[2])
    classes = list(getattr(model, "classes_", []))
    if 1 not in classes:
        return float(raw[0]), float(raw[1]), float(raw[2])
    home_conditional = float(model.predict_proba(np.asarray([[margin]], dtype=float))[0, classes.index(1)])
    evidence = float(np.clip(config.get("sample_size", 0), 0.0, 500.0))
    draw_rate = float(np.clip(config.get("draw_rate", 0.05), 0.005, 0.20))
    # The simulated tie rate is blended with a smoothed historical base rate.
    draw_weight = evidence / (evidence + 40.0) if evidence > 0 else 0.0
    calibrated_draw = draw_weight * draw_rate + (1.0 - draw_weight) * float(raw[1])
    remaining = max(0.0, 1.0 - calibrated_draw)
    calibrated_home = remaining * float(np.clip(home_conditional, 0.001, 0.999))
    calibrated_away = remaining - calibrated_home
    total = calibrated_home + calibrated_draw + calibrated_away
    if total <= 0:
        return float(raw[0]), float(raw[1]), float(raw[2])
    return (
        float(calibrated_home / total),
        float(calibrated_draw / total),
        float(calibrated_away / total),
    )


def best_over_under_pick(
    values: Sequence[float],
    projected_mean: float,
    calibrators: Mapping[str, LogisticRegression] | None,
    market_key: str,
    effective_sample_size: float | None = None,
) -> dict[str, float | str]:
    """Elige Más/Menos con mayor probabilidad en la línea de medio punto del modelo.

    La línea es una referencia derivada de la proyección, no una cuota/línea de una casa.
    """
    samples = np.asarray(values, dtype=float).reshape(-1)
    samples = samples[np.isfinite(samples)]
    if len(samples) < 100:
        raise ValueError("Se necesitan al menos 100 simulaciones válidas para recomendar Más/Menos.")
    if not np.isfinite(float(projected_mean)):
        raise ValueError("La proyección media debe ser finita.")
    model_line = float(floor(float(projected_mean)) + 0.5)
    over_wins = samples > model_line
    under_wins = samples < model_line
    pushes = np.isclose(samples, model_line)
    p_over = float(np.mean(over_wins))
    p_under = float(np.mean(under_wins))
    p_push = float(np.mean(pushes))
    p_over, p_push, p_under = calibrate_settlement_probabilities(
        calibrators, market_key, p_over, p_push, p_under,
        higher_is_win=True, effective_sample_size=effective_sample_size,
    )
    choose_over = p_over >= p_under
    chosen_probability = p_over if choose_over else p_under
    return {
        "line": model_line,
        "side": "over" if choose_over else "under",
        "label": "MÁS" if choose_over else "MENOS",
        "p_win": float(chosen_probability),
        "p_over": float(p_over),
        "p_under": float(p_under),
        "p_push": float(p_push),
        "raw_best_probability": float(max(float(np.mean(over_wins)), float(np.mean(under_wins)))),
    }


def sample_joint_residuals(
    independent: np.ndarray,
    pace_shock: np.ndarray,
    beta: np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Remuestrea el mismo partido completo y conserva sus correlaciones entre equipos."""
    matrix = np.asarray(independent, dtype=float)
    pace = np.asarray(pace_shock, dtype=float).reshape(-1)
    coefficients = np.asarray(beta, dtype=float).reshape(-1)
    if matrix.ndim != 2 or len(matrix) == 0 or len(pace) != len(matrix):
        raise ValueError("El conjunto de residuos conjuntos está vacío o tiene dimensiones incompatibles.")
    if matrix.shape[1] != len(coefficients):
        raise ValueError("La dimensión del vector beta no coincide con los residuos.")
    indices = rng.integers(0, len(matrix), size=max(1, int(n)))
    return matrix[indices] + np.outer(pace[indices], coefficients)


def simulation_summary(simulation: Mapping[str, Any]) -> dict[str, float]:
    """Resumen de incertidumbre de las distribuciones simuladas."""
    margin = np.asarray(simulation["margin"], dtype=float)
    total = np.asarray(simulation["total_points"], dtype=float)
    home = np.asarray(simulation["home"]["PTS"], dtype=float)
    away = np.asarray(simulation["away"]["PTS"], dtype=float)
    if not len(margin) or len(total) != len(margin):
        raise ValueError("La simulación no contiene muestras suficientes para resumir.")
    p_home = float(np.mean(margin > 0))
    n = len(margin)
    return {
        "n": float(n),
        "home_win_raw": p_home,
        "home_win_mcse": float(np.sqrt(max(p_home * (1.0 - p_home), 0.0) / n)),
        "margin_p10": float(np.quantile(margin, 0.10)),
        "margin_p50": float(np.quantile(margin, 0.50)),
        "margin_p90": float(np.quantile(margin, 0.90)),
        "total_p10": float(np.quantile(total, 0.10)),
        "total_p50": float(np.quantile(total, 0.50)),
        "total_p90": float(np.quantile(total, 0.90)),
        "home_pts_p10": float(np.quantile(home, 0.10)),
        "home_pts_p50": float(np.quantile(home, 0.50)),
        "home_pts_p90": float(np.quantile(home, 0.90)),
        "away_pts_p10": float(np.quantile(away, 0.10)),
        "away_pts_p50": float(np.quantile(away, 0.50)),
        "away_pts_p90": float(np.quantile(away, 0.90)),
        "close_game_5": float(np.mean(np.abs(margin) <= 5.0)),
        "home_blowout_15": float(np.mean(margin >= 15.0)),
        "away_blowout_15": float(np.mean(margin <= -15.0)),
    }
