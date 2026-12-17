"""Contexto avanzado de equipo: oportunidades, eficiencia y estructura de rotación.

Solo deriva variables de boxscores verificables. No simula datos de tracking inexistentes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DERIVED_CONTEXT_STATS = [
    "AST_RATE", "OREB_RATE", "DREB_RATE", "TOV_RATE",
    "EFG_PCT", "TS_PCT_PROXY", "FT_RATE", "REB_CHANCE_PROXY",
]
PLAYER_CONTEXT_STATS = [
    "ROTATION_SIZE_10", "TOP5_MIN_SHARE", "TOP3_PTS_SHARE",
    "TOP2_AST_SHARE", "TOP2_REB_SHARE", "MIN_CONCENTRATION_HHI",
    "SCORING_DEPTH_8",
]
VARIABILITY_STATS = ["PTS", "REB", "AST", "FG3M", "TOV", "PACE"]
TREND_STATS = ["PTS", "REB", "AST", "FG3M", "TOV"]
VENUE_STATS = ["PTS", "REB", "AST", "FG3M", "TOV", "FGA", "FTA", "PACE"]


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    den = pd.to_numeric(denominator, errors="coerce").replace(0, np.nan)
    num = pd.to_numeric(numerator, errors="coerce")
    return num / den


def add_boxscore_context_features(rows: pd.DataFrame) -> pd.DataFrame:
    """Create opportunity/efficiency proxies from official team boxscore fields."""
    out = rows.copy()
    required = [
        "REG_FGA", "REG_FGM", "REG_FG3M", "REG_FTA", "REG_FTM",
        "REG_OREB", "REG_DREB", "REG_AST", "REG_TOV", "REG_PTS",
        "OPP_REG_FGA", "OPP_REG_FGM", "TEAM_POSS_REG",
    ]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"Faltan columnas para el contexto del boxscore: {missing}")

    own_misses = (out["REG_FGA"] - out["REG_FGM"]).clip(lower=0)
    opponent_misses = (out["OPP_REG_FGA"] - out["OPP_REG_FGM"]).clip(lower=0)
    out["MISS_FGA"] = own_misses
    out["OPP_MISS_FGA"] = opponent_misses
    # Proxy de oportunidades de rebote: tiros de campo fallados por ambos equipos.
    out["REB_CHANCE_PROXY"] = own_misses + opponent_misses
    out["AST_RATE"] = _safe_divide(out["REG_AST"], out["REG_FGM"])
    out["OREB_RATE"] = _safe_divide(out["REG_OREB"], own_misses)
    out["DREB_RATE"] = _safe_divide(out["REG_DREB"], opponent_misses)
    out["TOV_RATE"] = _safe_divide(out["REG_TOV"], out["TEAM_POSS_REG"])
    out["EFG_PCT"] = _safe_divide(
        out["REG_FGM"] + 0.5 * out["REG_FG3M"], out["REG_FGA"]
    )
    out["TS_PCT_PROXY"] = _safe_divide(
        out["REG_PTS"], 2.0 * (out["REG_FGA"] + 0.44 * out["REG_FTA"])
    )
    out["FT_RATE"] = _safe_divide(out["REG_FTA"], out["REG_FGA"])
    return out


def attach_player_rotation_context(
    team_rows: pd.DataFrame,
    player_rows: pd.DataFrame | None,
) -> pd.DataFrame:
    """Attach validated rotation-composition metrics to each historical team-game.

    Metrics are accepted only when player-minute and player-point totals are within
    a broad 80–120% band of the team boxscore; otherwise they remain missing.
    """
    out = team_rows.copy()
    if player_rows is None or player_rows.empty:
        for column in PLAYER_CONTEXT_STATS:
            out[column] = np.nan
        return out

    required = {"GAME_ID", "PLAYER_ID", "TEAM_ABBREVIATION", "MIN_NUM"}
    if not required.issubset(player_rows.columns):
        return out

    p = player_rows.copy()
    p["GAME_ID"] = p["GAME_ID"].astype(str).str.zfill(10)
    p["TEAM_ABBREVIATION"] = p["TEAM_ABBREVIATION"].astype(str).str.upper().str.strip()
    for col in ["MIN_NUM", "PTS", "REB", "AST"]:
        if col not in p.columns:
            p[col] = 0.0
        p[col] = pd.to_numeric(p[col], errors="coerce").fillna(0.0).clip(lower=0)

    records = []
    for (game_id, team), group in p.groupby(
        ["GAME_ID", "TEAM_ABBREVIATION"], sort=False
    ):
        minutes = group["MIN_NUM"].to_numpy(float)
        points = group["PTS"].to_numpy(float)
        assists = group["AST"].to_numpy(float)
        rebounds = group["REB"].to_numpy(float)
        total_minutes = float(minutes.sum())
        total_points = float(points.sum())
        if total_minutes <= 0:
            continue

        def top_share(values: np.ndarray, count: int) -> float:
            total = float(values.sum())
            if total <= 0:
                return np.nan
            return float(np.sort(values)[-count:].sum() / total)

        minute_shares = minutes / total_minutes
        records.append({
            "GAME_ID": game_id,
            "TEAM_ABBREVIATION": team,
            "PLAYER_MIN_SUM": total_minutes,
            "PLAYER_PTS_SUM": total_points,
            "ROTATION_SIZE_10": float(np.sum(minutes >= 10.0)),
            "TOP5_MIN_SHARE": top_share(minutes, 5),
            "TOP3_PTS_SHARE": top_share(points, 3),
            "TOP2_AST_SHARE": top_share(assists, 2),
            "TOP2_REB_SHARE": top_share(rebounds, 2),
            "MIN_CONCENTRATION_HHI": float(np.sum(np.square(minute_shares))),
            "SCORING_DEPTH_8": float(np.sum(points >= 8.0)),
        })

    if not records:
        for column in PLAYER_CONTEXT_STATS:
            out[column] = np.nan
        return out
    context = pd.DataFrame(records)
    out["GAME_ID"] = out["GAME_ID"].astype(str).str.zfill(10)
    out = out.merge(
        context, on=["GAME_ID", "TEAM_ABBREVIATION"], how="left",
        validate="one_to_one",
    )
    expected_minutes = pd.to_numeric(out["MIN_NUM"], errors="coerce")
    expected_minutes = expected_minutes.where(expected_minutes > 60, expected_minutes * 5.0)
    minute_coverage = _safe_divide(out["PLAYER_MIN_SUM"], expected_minutes)
    points_coverage = _safe_divide(out["PLAYER_PTS_SUM"], out["PTS"])
    valid = (
        minute_coverage.between(0.80, 1.20)
        & points_coverage.between(0.80, 1.20)
    )
    for column in PLAYER_CONTEXT_STATS:
        out[column] = out[column].where(valid, np.nan)
    out["PLAYER_BOX_COVERAGE"] = pd.concat(
        [minute_coverage, points_coverage], axis=1
    ).min(axis=1, skipna=False)
    return out


def add_advanced_rolling_features(
    rows: pd.DataFrame,
    windows: tuple[int, ...] = (5, 10, 15),
) -> pd.DataFrame:
    """Add strictly lagged means, variability, trends and recent schedule load."""
    out = rows.copy().sort_values(
        ["TEAM_ABBREVIATION", "GAME_DATE", "GAME_ID"]
    ).reset_index(drop=True)
    groups = out.groupby("TEAM_ABBREVIATION", sort=False)

    for stat in DERIVED_CONTEXT_STATS + PLAYER_CONTEXT_STATS:
        if stat not in out.columns:
            out[stat] = np.nan
        for window in windows:
            out[f"OWN_{stat}_L{window}"] = groups[stat].transform(
                lambda series, w=window: series.shift(1).rolling(w, min_periods=1).mean()
            )

    for stat in VARIABILITY_STATS:
        source = f"REG_{stat}" if stat != "PACE" else "PACE"
        for window in windows:
            out[f"OWN_{stat}_SD_L{window}"] = groups[source].transform(
                lambda series, w=window: series.shift(1).rolling(
                    w, min_periods=min(3, w)
                ).std(ddof=0)
            )

    for stat in TREND_STATS:
        source = f"REG_{stat}"
        shifted = groups[source].transform(lambda series: series.shift(1))
        grouped_shifted = shifted.groupby(out["TEAM_ABBREVIATION"], sort=False)
        short = grouped_shifted.transform(
            lambda series: series.rolling(5, min_periods=3).mean()
        )
        long = grouped_shifted.transform(
            lambda series: series.rolling(15, min_periods=5).mean()
        )
        out[f"OWN_{stat}_TREND_5_15"] = short - long

    for days in (7, 14):
        column = f"GAMES_LAST_{days}"
        out[column] = 0.0
        for _, indexes in out.groupby("TEAM_ABBREVIATION", sort=False).groups.items():
            dates = pd.to_datetime(out.loc[indexes, "GAME_DATE"]).to_numpy(dtype="datetime64[ns]")
            counts = np.zeros(len(dates), dtype=float)
            for index, current_date in enumerate(dates):
                boundary = current_date - np.timedelta64(days, "D")
                start = int(np.searchsorted(dates, boundary, side="right"))
                counts[index] = max(0, index - start)
            out.loc[indexes, column] = counts
    return out


def add_venue_rolling_features(
    rows: pd.DataFrame,
    windows: tuple[int, ...] = (5, 10, 15),
) -> pd.DataFrame:
    """Add lagged home-only or away-only features for each row's actual venue."""
    required = {"GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "IS_HOME"}
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"Faltan columnas para el contexto local/visitante: {sorted(missing)}")

    out = rows.copy()
    out["GAME_ID"] = out["GAME_ID"].astype(str).str.zfill(10)
    generated = []
    for stat in VENUE_STATS:
        for window in windows:
            generated.append(f"OWN_{stat}_VENUE_L{window}")
            if stat != "PACE":
                generated.append(f"ALLOW_{stat}_VENUE_L{window}")
    for column in generated:
        out[column] = np.nan

    # Compute each venue series separately, then write it back only on rows
    # where that venue applies. Every row uses strictly earlier games at
    # the same venue; the current game's boxscore is shifted out.
    for is_home in (1, 0):
        venue_rows = out.loc[out["IS_HOME"].eq(is_home)].copy()
        venue_rows = venue_rows.sort_values(["TEAM_ABBREVIATION", "GAME_DATE", "GAME_ID"])
        for stat in VENUE_STATS:
            source = "PACE" if stat == "PACE" else f"REG_{stat}"
            grouped = venue_rows.groupby("TEAM_ABBREVIATION", sort=False)[source]
            for window in windows:
                col = f"OWN_{stat}_VENUE_L{window}"
                values = grouped.transform(
                    lambda series, w=window: series.shift(1).rolling(w, min_periods=2).mean()
                )
                out.loc[venue_rows.index, col] = values
                if stat != "PACE":
                    allowed_source = f"OPP_REG_{stat}"
                    allowed_grouped = venue_rows.groupby("TEAM_ABBREVIATION", sort=False)[allowed_source]
                    allow_col = f"ALLOW_{stat}_VENUE_L{window}"
                    allowed_values = allowed_grouped.transform(
                        lambda series, w=window: series.shift(1).rolling(w, min_periods=2).mean()
                    )
                    out.loc[venue_rows.index, allow_col] = allowed_values
    return out
