"""Helpers for building team player rotations from cached NBA player game logs."""
from __future__ import annotations

import re
import unicodedata
from datetime import date
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


TEAM_CODE_ALIASES = {
    "GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "WSH": "WAS",
    "PHO": "PHX", "UTAH": "UTA", "BRK": "BKN",
}
TEAM_NAME_ALIASES = {
    "ATLANTA HAWKS": "ATL", "BOSTON CELTICS": "BOS", "BROOKLYN NETS": "BKN",
    "CHARLOTTE HORNETS": "CHA", "CHICAGO BULLS": "CHI", "CLEVELAND CAVALIERS": "CLE",
    "DALLAS MAVERICKS": "DAL", "DENVER NUGGETS": "DEN", "DETROIT PISTONS": "DET",
    "GOLDEN STATE WARRIORS": "GSW", "HOUSTON ROCKETS": "HOU", "INDIANA PACERS": "IND",
    "LA CLIPPERS": "LAC", "LOS ANGELES CLIPPERS": "LAC", "LOS ANGELES LAKERS": "LAL",
    "MEMPHIS GRIZZLIES": "MEM", "MIAMI HEAT": "MIA", "MILWAUKEE BUCKS": "MIL",
    "MINNESOTA TIMBERWOLVES": "MIN", "NEW ORLEANS PELICANS": "NOP",
    "NEW YORK KNICKS": "NYK", "OKLAHOMA CITY THUNDER": "OKC", "ORLANDO MAGIC": "ORL",
    "PHILADELPHIA 76ERS": "PHI", "PHOENIX SUNS": "PHX", "PORTLAND TRAIL BLAZERS": "POR",
    "SACRAMENTO KINGS": "SAC", "SAN ANTONIO SPURS": "SAS", "TORONTO RAPTORS": "TOR",
    "UTAH JAZZ": "UTA", "WASHINGTON WIZARDS": "WAS",
}



def normalize_player_name(value: object) -> str:
    """Canonical player key: accents, punctuation, suffixes and 'Surname, Given'."""
    raw = str(value or "").strip()
    if "," in raw:
        surname, given = [part.strip() for part in raw.split(",", 1)]
        raw = f"{given} {surname}"
    raw = re.sub(r"(?<!\w)(?:jr|sr|ii|iii|iv)\.?(?!\w)", " ", raw, flags=re.I)
    raw = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]", "", raw.casefold())


def classify_injury_status(value: object) -> str | None:
    """Map report wording/reasons to the app's conservative OUT/GTD/Activo states."""
    text = str(value or "").strip().casefold()
    if not text:
        return None
    if re.search(
        r"\b(not\s+available|unavailable|out|suspended|suspension|inactive|ineligible|"
        r"not\s+with\s+team|away\s+from\s+team|personal\s+reasons|"
        r"injury\s+management|rest|g[\s-]*league|on\s+assignment)\b",
        text,
    ):
        return "OUT"
    if re.search(r"\b(questionable|doubtful|day[- ]to[- ]day|game[- ]time\s+decision)\b", text):
        return "GTD"
    if re.search(r"\b(available|active|probable)\b", text):
        return "Activo"
    return None


def absence_impact_profile(player: object) -> dict:
    """Estimate absence tier from workload and boxscore load; transparent heuristic, not RAPM."""
    row = player if isinstance(player, dict) or hasattr(player, "get") else {}
    def number(key: str) -> float:
        try:
            value = float(row.get(key, 0) or 0)
            return value if pd.notna(value) and value >= 0 else 0.0
        except (TypeError, ValueError):
            return 0.0

    has_history = row.get("HAS_HISTORY", True)
    if isinstance(has_history, str):
        has_history = has_history.strip().casefold() not in {"false", "0", "no", "sin historial"}
    if pd.isna(has_history):
        has_history = True
    minutes = number("MIN")
    points = number("PTS")
    rebounds = number("REB")
    assists = number("AST")
    usage = number("USAGE_PROXY")
    score = (
        0.28 * min(minutes / 32.0, 1.0)
        + 0.28 * min(points / 24.0, 1.0)
        + 0.16 * min(assists / 8.0, 1.0)
        + 0.10 * min(rebounds / 12.0, 1.0)
        + 0.18 * min(usage / 28.0, 1.0)
    )
    if not has_history:
        tier, weight = "Sin historial verificable", 0.0
    elif minutes < 10.0:
        tier, weight = "Marginal (<10 min)", 0.05
    elif minutes >= 26.0 and (
        points >= 18.0 or assists >= 6.0 or usage >= 23.0 or score >= 0.72
    ):
        tier, weight = "Estrella/titular clave", 1.0
    elif minutes >= 12.0 and score >= 0.25:
        tier, weight = "Rotación media", 0.55
    else:
        tier, weight = "Marginal (<12 min)", 0.08
    return {"tier": tier, "weight": float(weight), "score": float(score)}


def append_report_only_absences(
    roster: pd.DataFrame, report: pd.DataFrame, team_abbr: str
) -> pd.DataFrame:
    """Retain fully named official OUT/GTD rows even when no recent player log exists."""
    table = roster.copy() if roster is not None else pd.DataFrame()
    required = {"TEAM_ABBREVIATION", "PLAYER_NAME", "Status"}
    if report is None or report.empty or not required.issubset(report.columns):
        return table
    team = normalize_team_abbreviation(team_abbr)
    report_team = report.loc[
        report["TEAM_ABBREVIATION"].map(normalize_team_abbreviation).eq(team)
    ]
    known = {
        normalize_player_name(name)
        for name in table.get("PLAYER_NAME", pd.Series(dtype=str)).dropna().tolist()
    }
    additions = []
    numeric_columns = [
        "MIN", "PTS", "REB", "AST", "FG3M", "TOV", "BLK", "USAGE_PROXY",
        "FGM", "FGA", "FTA", "OREB", "DREB", "FTM",
    ]
    for _, item in report_team.iterrows():
        status = classify_injury_status(item.get("Status"))
        if status not in {"OUT", "GTD"}:
            continue
        name = str(item.get("PLAYER_NAME", "") or "").strip()
        normalized = normalize_player_name(name)
        # Reject partial cells such as a lone first/last name; never create a
        # synthetic roster identity from an ambiguous fragment.
        name_parts = [part for part in re.split(r"[\s,]+", name) if part]
        if not normalized or len(name_parts) < 2 or len(normalized) < 6 or normalized in known:
            continue
        row = {
            "PLAYER_ID": f"report-only-{team}-{normalized}",
            "PLAYER_NAME": name,
            "TEAM_ABBREVIATION": team,
            "Status": status,
            "Motivo": str(item.get("Motivo", item.get("Reason", "")) or ""),
            "HAS_HISTORY": False,
        }
        row.update({column: 0.0 for column in numeric_columns})
        additions.append(row)
        known.add(normalized)
    if not additions:
        return table
    return pd.concat([table, pd.DataFrame(additions)], ignore_index=True, sort=False)


def format_recommended_total_line(projected_total: float) -> str:
    """Render a recommended totals line as a sports-betting half point, without changing projection."""
    return f"{half_point_line(projected_total):.1f}"


def normalize_team_abbreviation(value: object) -> str:
    raw = str(value or "").strip().upper()
    if raw in TEAM_CODE_ALIASES:
        return TEAM_CODE_ALIASES[raw]
    name_key = re.sub(r"[^A-Z0-9 ]", "", unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode())
    return TEAM_NAME_ALIASES.get(name_key, raw)



def filter_injury_rows_for_team(rows: pd.DataFrame, team_abbr: str) -> pd.DataFrame:
    """Keep only injury/editor rows explicitly assigned to the requested team."""
    if rows is None or rows.empty or "TEAM_ABBREVIATION" not in rows.columns:
        return pd.DataFrame(columns=list(rows.columns) if rows is not None else [])
    team = normalize_team_abbreviation(team_abbr)
    codes = rows["TEAM_ABBREVIATION"].map(normalize_team_abbreviation)
    return rows.loc[codes == team].copy().reset_index(drop=True)




def apply_report_statuses_to_roster(roster: pd.DataFrame, report: pd.DataFrame, team_abbr: str) -> pd.DataFrame:
    """Apply full-name official statuses to existing rows, with strict team scoping."""
    table = roster.copy()
    if table.empty or report is None or report.empty:
        return table
    required = {"TEAM_ABBREVIATION", "PLAYER_NAME", "Status"}
    if not required.issubset(report.columns) or "PLAYER_NAME" not in table.columns:
        return table
    team = normalize_team_abbreviation(team_abbr)
    report_team = report.loc[
        report["TEAM_ABBREVIATION"].map(normalize_team_abbreviation).eq(team)
    ]
    status_map = {}
    reason_map = {}
    for _, row in report_team.iterrows():
        key = normalize_player_name(row["PLAYER_NAME"])
        if not key:
            continue
        status_map[key] = classify_injury_status(row.get("Status")) or str(row.get("Status", "Activo"))
        reason_map[key] = str(row.get("Motivo", row.get("Reason", "")) or "")
    keys = table["PLAYER_NAME"].map(normalize_player_name)
    table["Status"] = keys.map(status_map).fillna(table.get("Status", "Activo"))
    if "Motivo" not in table.columns:
        table["Motivo"] = ""
    table["Motivo"] = keys.map(reason_map).fillna(table["Motivo"])
    return table

def build_matchup_status_rows(
    edited_injuries: dict,
    matchups: list[tuple[str, str]],
    selected_matchup_index: int,
) -> pd.DataFrame:
    """Build OUT/GTD summary for one selected matchup only."""
    columns = ["Partido", "Equipo", "Jugador", "Estado", "Motivo", "Datos", "Minutos recientes", "PTS", "REB", "AST", "3PM"]
    if selected_matchup_index < 0 or selected_matchup_index >= len(matchups):
        return pd.DataFrame(columns=columns)
    home_name, away_name = matchups[selected_matchup_index]
    rows = []
    for side_code, team_name in (("H", home_name), ("A", away_name)):
        team_code = normalize_team_abbreviation(team_name)
        table = edited_injuries.get(f"{selected_matchup_index}_{side_code}")
        if table is None or table.empty or "TEAM_ABBREVIATION" not in table.columns:
            continue
        team_rows = table.loc[table["TEAM_ABBREVIATION"].map(normalize_team_abbreviation) == team_code]
        for _, row in team_rows.iterrows():
            status = str(row.get("Status", "Activo")).upper()
            if status not in {"OUT", "GTD"}:
                continue
            rows.append({
                "Partido": f"{home_name} vs {away_name}", "Equipo": team_code,
                "Jugador": row.get("PLAYER_NAME", ""), "Estado": status,
                "Motivo": row.get("Motivo", "") or "No informado",
                "Datos": "Historial disponible" if bool(row.get("HAS_HISTORY", True)) else "Sin historial verificable",
                "Minutos recientes": row.get("MIN", 0), "PTS": row.get("PTS", 0),
                "REB": row.get("REB", 0), "AST": row.get("AST", 0),
                "3PM": row.get("FG3M", 0),
            })
    return pd.DataFrame(rows, columns=columns)


def has_valid_visible_player_stats(row: pd.Series | dict) -> bool:
    """Reject empty/incomplete player rows that would display 0 in every key stat."""
    try:
        minutes = float(row.get("MIN", 0) or 0)
        visible = [float(row.get(key, 0) or 0) for key in ("PTS", "REB", "AST", "FG3M")]
    except (TypeError, ValueError):
        return False
    return minutes >= 3.0 and all(pd.notna(value) and value >= 0 for value in visible) and sum(visible) > 0


def displayed_total_from_sides(local_value: float, away_value: float, decimals: int = 1) -> float:
    """Total consistent with the rounded local and away values shown in the UI."""
    local_display = round(float(local_value), decimals)
    away_display = round(float(away_value), decimals)
    return round(local_display + away_display, decimals)


def half_point_line(value: float) -> float:
    """Convert a projected value to a sportsbook half-point line for display only."""
    import math
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("La proyección debe ser un número finito.")
    return float(math.floor(number) + 0.5)



_PLAYER_PROP_CALIBRATION_CACHE: dict[tuple, tuple[dict, dict]] = {}
_PLAYER_PROP_CALIBRATION_BASE_STATS = (
    "PTS", "AST", "REB", "BLK", "STL", "FG3M", "FGM", "FTM",
    "TOV", "OREB", "DREB",
)
_PLAYER_PROP_CALIBRATION_COMBOS = {
    "PRA": ("PTS", "REB", "AST"),
    "PR": ("PTS", "REB"),
    "PA": ("PTS", "AST"),
    "RA": ("REB", "AST"),
    "SB": ("STL", "BLK"),
}


def _player_prop_logit(probability: float) -> float:
    p = float(np.clip(probability, 0.002, 0.998))
    return float(np.log(p / (1.0 - p)))


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[valid], weights[valid]
    if not len(values):
        return float("nan")
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights) / np.sum(weights)
    return float(np.interp(float(np.clip(quantile, 0.0, 1.0)), cumulative, values))


def _project_player_minutes(
    minutes: np.ndarray, weights: np.ndarray,
) -> tuple[float, float, float, bool, str]:
    """Project minutes with a damped recent-role signal and preserve uncertainty."""
    values = np.asarray(minutes, dtype=float).reshape(-1)
    probability_weights = np.asarray(weights, dtype=float).reshape(-1)
    valid = np.isfinite(values) & np.isfinite(probability_weights) & (values > 0) & (probability_weights > 0)
    values, probability_weights = values[valid], probability_weights[valid]
    if not len(values):
        return 0.0, 0.0, 0.90, False, "Sin muestra"
    probability_weights = probability_weights / probability_weights.sum()
    baseline = float(np.dot(probability_weights, values))
    recent_count = min(5, len(values))
    recent_values = values[-recent_count:]
    recent_age = np.arange(recent_count - 1, -1, -1, dtype=float)
    recent_weights = np.power(0.5, recent_age / 2.5)
    recent_weights = recent_weights / recent_weights.sum()
    recent_mean = float(np.dot(recent_weights, recent_values))

    prior_values = values[:-recent_count]
    prior_weights = probability_weights[:-recent_count]
    prior_mean = (
        float(np.dot(prior_weights / prior_weights.sum(), prior_values))
        if len(prior_values) >= 3 and float(prior_weights.sum()) > 0
        else baseline
    )
    relative_change = (recent_mean - prior_mean) / max(prior_mean, 12.0)
    role_shift = len(prior_values) >= 3 and abs(relative_change) >= 0.18
    recent_blend = 0.70 if role_shift else 0.35
    expected = recent_blend * recent_mean + (1.0 - recent_blend) * baseline
    dispersion = 1.00 if role_shift else 0.90
    trend = (
        "Alza reciente" if role_shift and relative_change > 0
        else "Baja reciente" if role_shift
        else "Estable"
    )
    return baseline, float(expected), dispersion, bool(role_shift), trend


def _adjusted_player_rates(
    observed: np.ndarray,
    minutes: np.ndarray,
    baseline_history: pd.DataFrame | None,
    stat: str,
    role_shift: bool,
) -> np.ndarray:
    """Shrink noisy game-level rates toward the player's earlier-season rate."""
    counts = np.asarray(observed, dtype=float).reshape(-1)
    mins = np.asarray(minutes, dtype=float).reshape(-1)
    rates = np.divide(counts, mins, out=np.zeros_like(counts), where=mins > 0)
    if baseline_history is None or baseline_history.empty or stat not in baseline_history.columns:
        return rates

    prior_minutes = pd.to_numeric(
        baseline_history.get("MIN_NUM", pd.Series(dtype=float)), errors="coerce"
    ).to_numpy(float)
    prior_counts = pd.to_numeric(baseline_history[stat], errors="coerce").to_numpy(float)
    valid = np.isfinite(prior_minutes) & (prior_minutes > 0) & np.isfinite(prior_counts)
    if int(valid.sum()) < 5 or float(prior_minutes[valid].sum()) < 120.0:
        return rates

    prior_minutes = prior_minutes[valid]
    prior_counts = np.maximum(prior_counts[valid], 0.0)
    age = np.arange(len(prior_minutes) - 1, -1, -1, dtype=float)
    recency = np.power(0.5, age / 12.0)
    prior_rate = float(np.dot(recency, prior_counts) / max(float(np.dot(recency, prior_minutes)), 1e-9))
    if not np.isfinite(prior_rate) or prior_rate < 0:
        return rates

    prior_exposure_minutes = 45.0 if role_shift else 75.0
    adjusted = (
        np.maximum(counts, 0.0) + prior_rate * prior_exposure_minutes
    ) / (mins + prior_exposure_minutes)
    return np.maximum(adjusted, 0.0)


def _fit_player_prop_calibrators(
    player_rows: pd.DataFrame | None, day: date,
) -> tuple[dict[str, LogisticRegression], dict[str, dict]]:
    """Calibración global de props con pronósticos históricos estrictamente prepartido.

    Para cada aparición histórica se reconstruye una distribución usando solo los
    15 partidos anteriores del jugador. Se evalúa el calibrador en el último 20%
    cronológico y solo se conserva si mejora el Brier fuera de muestra.
    """
    empty: tuple[dict[str, LogisticRegression], dict[str, dict]] = ({}, {})
    required = {"GAME_DATE", "PLAYER_ID"}
    if player_rows is None or player_rows.empty or not required.issubset(player_rows.columns):
        return empty

    max_date = pd.to_datetime(player_rows["GAME_DATE"], errors="coerce").max()
    cache_key = (
        len(player_rows), str(pd.Timestamp(max_date).date()) if pd.notna(max_date) else "",
        str(day), str(player_rows["PLAYER_ID"].nunique()),
    )
    if cache_key in _PLAYER_PROP_CALIBRATION_CACHE:
        return _PLAYER_PROP_CALIBRATION_CACHE[cache_key]

    history = player_rows.copy()
    history["GAME_DATE"] = pd.to_datetime(history["GAME_DATE"], errors="coerce").dt.normalize()
    if "MIN_NUM" not in history.columns:
        history["MIN_NUM"] = pd.to_numeric(history.get("MIN", np.nan), errors="coerce")
    history["MIN_NUM"] = pd.to_numeric(history["MIN_NUM"], errors="coerce")
    history["PLAYER_ID"] = history["PLAYER_ID"].astype(str).str.strip()
    season_start_year = day.year if day.month >= 7 else day.year - 1
    season_start = pd.Timestamp(year=season_start_year, month=7, day=1)
    history = history.loc[
        history["GAME_DATE"].notna()
        & (history["GAME_DATE"] >= season_start)
        & (history["GAME_DATE"] < pd.Timestamp(day))
        & history["PLAYER_ID"].ne("")
        & history["PLAYER_ID"].ne("nan")
        & history["MIN_NUM"].gt(0)
    ].copy()
    if len(history) < 500:
        return empty

    for stat in _PLAYER_PROP_CALIBRATION_BASE_STATS:
        if stat not in history.columns:
            history[stat] = np.nan
        history[stat] = pd.to_numeric(history[stat], errors="coerce")
    history = history.sort_values(
        ["PLAYER_ID", "GAME_DATE", "GAME_ID"] if "GAME_ID" in history.columns
        else ["PLAYER_ID", "GAME_DATE"]
    )

    examples: dict[str, list[tuple[pd.Timestamp, float, int, float]]] = {}
    quantiles = (0.10, 0.25, 0.50, 0.75, 0.90)

    for _, player in history.groupby("PLAYER_ID", sort=False):
        player = player.reset_index(drop=True)
        if len(player) < 6:
            continue
        for position in range(5, len(player)):
            target = player.iloc[position]
            previous = player.iloc[:position].copy()
            if "TEAM_ABBREVIATION" in previous.columns:
                target_team = normalize_team_abbreviation(target.get("TEAM_ABBREVIATION", ""))
                previous_teams = previous["TEAM_ABBREVIATION"].map(normalize_team_abbreviation)
                different_team_positions = np.flatnonzero(previous_teams.ne(target_team).to_numpy())
                if len(different_team_positions):
                    previous = previous.iloc[int(different_team_positions[-1]) + 1:].copy()
            prior = previous.tail(15).copy()
            baseline_history = previous.iloc[:-len(prior)].copy() if len(previous) > len(prior) else previous.iloc[0:0].copy()
            prior_minutes = pd.to_numeric(prior["MIN_NUM"], errors="coerce").to_numpy(float)
            valid_minutes = np.isfinite(prior_minutes) & (prior_minutes > 0)
            if int(valid_minutes.sum()) < 5:
                continue

            recency = np.arange(len(prior) - 1, -1, -1, dtype=float)
            base_weights = np.power(0.5, recency / 6.0)
            base_weights = base_weights / base_weights.sum()
            distributions: dict[str, tuple[np.ndarray, np.ndarray]] = {}

            for stat in _PLAYER_PROP_CALIBRATION_BASE_STATS:
                observed = pd.to_numeric(prior[stat], errors="coerce").to_numpy(float)
                valid = valid_minutes & np.isfinite(observed)
                if int(valid.sum()) < max(3, int(np.ceil(len(prior) * 0.60))):
                    continue
                weights = base_weights[valid]
                weights = weights / weights.sum()
                mins = prior_minutes[valid]
                base_minutes, expected_minutes, minute_dispersion, role_shift, _ = _project_player_minutes(
                    mins, weights
                )
                scenario_minutes = np.clip(
                    expected_minutes + minute_dispersion * (mins - base_minutes), 0.0, 55.0
                )
                rates = _adjusted_player_rates(
                    observed[valid], mins, baseline_history, stat, role_shift
                )
                scenarios = np.rint(np.maximum(0.0, rates * scenario_minutes))
                distributions[stat] = (scenarios.astype(float), weights)

            actual_values: dict[str, float] = {}
            for stat in _PLAYER_PROP_CALIBRATION_BASE_STATS:
                value = pd.to_numeric(pd.Series([target.get(stat, np.nan)]), errors="coerce").iloc[0]
                if pd.notna(value) and np.isfinite(value):
                    actual_values[stat] = max(0.0, float(value))
            if "FGM" in actual_values and "FG3M" in actual_values:
                actual_values["FG2M"] = max(0.0, actual_values["FGM"] - actual_values["FG3M"])

            # Para combinadas se usan escenarios emparejados de los mismos partidos;
            # si falta una estadística, se omite esa combinada en lugar de imputar cero.
            for combo, components in _PLAYER_PROP_CALIBRATION_COMBOS.items():
                common = valid_minutes.copy()
                for component in components:
                    if component not in prior.columns:
                        common[:] = False
                        break
                    values = pd.to_numeric(prior[component], errors="coerce").to_numpy(float)
                    common &= np.isfinite(values)
                if int(common.sum()) < max(5, int(np.ceil(len(prior) * 0.60))):
                    continue
                weights = base_weights[common]
                weights = weights / weights.sum()
                mins = prior_minutes[common]
                base_minutes, expected_minutes, minute_dispersion, role_shift, _ = _project_player_minutes(
                    mins, weights
                )
                scenario_minutes = np.clip(
                    expected_minutes + minute_dispersion * (mins - base_minutes), 0.0, 55.0
                )
                combo_scenarios = np.zeros(int(common.sum()), dtype=float)
                actual_combo = 0.0
                complete = True
                for component in components:
                    prior_values = pd.to_numeric(prior.loc[common, component], errors="coerce").to_numpy(float)
                    target_value = actual_values.get(component)
                    if target_value is None:
                        complete = False
                        break
                    rates = _adjusted_player_rates(
                        prior_values, mins, baseline_history, component, role_shift
                    )
                    combo_scenarios += np.rint(np.maximum(0.0, rates * scenario_minutes))
                    actual_combo += target_value
                if complete:
                    distributions[combo] = (combo_scenarios, weights)
                    actual_values[combo] = actual_combo

            # Dobles anotados también se construyen con el mismo escenario FGM/FG3M.
            if "FGM" in prior.columns and "FG3M" in prior.columns:
                fgm_values = pd.to_numeric(prior["FGM"], errors="coerce").to_numpy(float)
                fg3_values = pd.to_numeric(prior["FG3M"], errors="coerce").to_numpy(float)
                common = valid_minutes & np.isfinite(fgm_values) & np.isfinite(fg3_values)
                if int(common.sum()) >= max(5, int(np.ceil(len(prior) * 0.60))):
                    weights = base_weights[common]
                    weights = weights / weights.sum()
                    effective_sample_sizes_by_stat["FG2M"] = float(1.0 / np.sum(np.square(weights)))
                    sample_counts_by_stat["FG2M"] = int(common.sum())
                    mins = prior_minutes[common]
                    base_minutes, expected_minutes, minute_dispersion, role_shift, _ = _project_player_minutes(
                        mins, weights
                    )
                    scenario_minutes = np.clip(
                        expected_minutes + minute_dispersion * (mins - base_minutes), 0.0, 55.0
                    )
                    fgm_rates = _adjusted_player_rates(
                        fgm_values[common], mins, baseline_history, "FGM", role_shift
                    )
                    fg3_rates = _adjusted_player_rates(
                        fg3_values[common], mins, baseline_history, "FG3M", role_shift
                    )
                    fgm_scenarios = np.rint(np.maximum(0.0, fgm_rates * scenario_minutes))
                    fg3_scenarios = np.rint(np.maximum(0.0, fg3_rates * scenario_minutes))
                    distributions["FG2M"] = (np.maximum(0.0, fgm_scenarios - fg3_scenarios), weights)

            target_date = pd.Timestamp(target["GAME_DATE"])
            for stat, (scenarios, weights) in distributions.items():
                if stat not in actual_values or not len(scenarios):
                    continue
                thresholds = sorted({
                    float(np.floor(_weighted_quantile(scenarios, weights, q)) + 0.5)
                    for q in quantiles
                })
                if not thresholds:
                    continue
                row_weight = 1.0 / len(thresholds)
                bucket = examples.setdefault(stat, [])
                for line in thresholds:
                    raw_over = float(np.sum(weights[scenarios > line]))
                    label = int(actual_values[stat] > line)
                    bucket.append((target_date, raw_over, label, row_weight))

    calibrators: dict[str, LogisticRegression] = {}
    diagnostics: dict[str, dict] = {}
    for stat, records in examples.items():
        frame = pd.DataFrame(records, columns=["date", "raw", "actual", "weight"])
        unique_dates = np.array(sorted(frame["date"].dropna().unique()))
        if len(frame) < 350 or len(unique_dates) < 15:
            continue
        cutoff_index = min(len(unique_dates) - 1, max(1, int(len(unique_dates) * 0.80)))
        cutoff = pd.Timestamp(unique_dates[cutoff_index])
        train = frame.loc[frame["date"] < cutoff]
        validation = frame.loc[frame["date"] >= cutoff]
        if len(train) < 200 or len(validation) < 80 or train["actual"].nunique() < 2:
            continue

        x_train = np.log(np.clip(train["raw"].to_numpy(float), 0.002, 0.998) /
                         (1.0 - np.clip(train["raw"].to_numpy(float), 0.002, 0.998))).reshape(-1, 1)
        x_validation = np.log(np.clip(validation["raw"].to_numpy(float), 0.002, 0.998) /
                              (1.0 - np.clip(validation["raw"].to_numpy(float), 0.002, 0.998))).reshape(-1, 1)
        model = LogisticRegression(C=0.18, solver="lbfgs", max_iter=800)
        try:
            model.fit(
                x_train, train["actual"].to_numpy(int),
                sample_weight=train["weight"].to_numpy(float),
            )
            if float(model.coef_[0, 0]) <= 0:
                continue
            raw_brier = float(np.average(
                np.square(validation["actual"].to_numpy(float) - validation["raw"].to_numpy(float)),
                weights=validation["weight"].to_numpy(float),
            ))
            calibrated_validation = model.predict_proba(x_validation)[:, 1]
            calibrated_brier = float(np.average(
                np.square(validation["actual"].to_numpy(float) - calibrated_validation),
                weights=validation["weight"].to_numpy(float),
            ))
            # Solo se usa el calibrador si mejora de forma medible datos cronológicamente posteriores.
            if calibrated_brier > raw_brier - 0.001:
                continue
            all_x = np.log(np.clip(frame["raw"].to_numpy(float), 0.002, 0.998) /
                           (1.0 - np.clip(frame["raw"].to_numpy(float), 0.002, 0.998))).reshape(-1, 1)
            final_model = LogisticRegression(C=0.18, solver="lbfgs", max_iter=800)
            final_model.fit(
                all_x, frame["actual"].to_numpy(int),
                sample_weight=frame["weight"].to_numpy(float),
            )
            if float(final_model.coef_[0, 0]) > 0:
                calibrators[stat] = final_model
                diagnostics[stat] = {
                    "Muestras": int(len(frame)),
                    "Brier sin calibrar": raw_brier,
                    "Brier calibrado": calibrated_brier,
                    "Mejora Brier": raw_brier - calibrated_brier,
                }
        except (ValueError, FloatingPointError):
            continue

    result = (calibrators, diagnostics)
    _PLAYER_PROP_CALIBRATION_CACHE[cache_key] = result
    if len(_PLAYER_PROP_CALIBRATION_CACHE) > 6:
        oldest = next(iter(_PLAYER_PROP_CALIBRATION_CACHE))
        _PLAYER_PROP_CALIBRATION_CACHE.pop(oldest, None)
    return result


def _calibrate_player_probability(
    raw_probability: float,
    market: str,
    calibrators: dict[str, LogisticRegression],
    effective_sample_size: float,
    calibration_diagnostics: dict[str, dict] | None = None,
    role_shift: bool = False,
) -> tuple[float, str, float]:
    """Blend validated calibration with raw evidence according to sample reliability.

    A global player-prop calibrator can improve the average Brier score while a
    particular player's recent sample is still small or unstable. Its correction
    is damped by the player's effective sample size and by the measured
    out-of-sample Brier gain. The last value is the adjustment weight, not a
    probability that the pick will win.
    """
    raw = float(np.clip(raw_probability, 0.001, 0.999))
    n_eff = max(1.0, float(effective_sample_size))
    model = calibrators.get(market)
    diagnostic = (calibration_diagnostics or {}).get(market, {})

    if model is not None:
        x = np.array([[_player_prop_logit(raw)]], dtype=float)
        calibrated = float(model.predict_proba(x)[0, 1])
        training_rows = max(0.0, float(diagnostic.get("Muestras", 0) or 0))
        brier_gain = max(0.0, float(diagnostic.get("Mejora Brier", 0) or 0))
        player_reliability = n_eff / (n_eff + 4.0)
        calibration_sample_reliability = float(
            np.sqrt(np.clip(training_rows / 500.0, 0.0, 1.0))
        )
        validation_reliability = float(
            np.clip(brier_gain / (brier_gain + 0.002), 0.15, 0.85)
        )
        stability_factor = 0.75 if role_shift else 1.0
        adjustment_weight = float(np.clip(
            player_reliability
            * calibration_sample_reliability
            * validation_reliability
            * stability_factor,
            0.0,
            0.75,
        ))
        blended = raw + adjustment_weight * (calibrated - raw)
        return (
            float(np.clip(blended, 0.001, 0.999)),
            "Histórica validada · ajuste ponderado",
            adjustment_weight * 100.0,
        )

    # Si no hay calibrador validado, contraer suavemente hacia 50%.
    prior_strength = 5.0
    prior_weight = prior_strength / (n_eff + prior_strength)
    conservative = raw + prior_weight * (0.5 - raw)
    return (
        float(np.clip(conservative, 0.001, 0.999)),
        "Conservadora (muestra limitada)",
        prior_weight * 100.0,
    )


def format_signed_half_line(value: float) -> str:
    """Format a handicap as a signed one-decimal half-point betting line."""
    return f"{half_point_line(value):+.1f}"



def format_matchup_handicap_lines(home_margin: float) -> tuple[str, str]:
    """Return home/away spread lines: favorite negative, underdog positive."""
    import math
    margin = float(home_margin)
    if not math.isfinite(margin):
        raise ValueError("La diferencia proyectada debe ser un número finito.")
    magnitude = math.floor(abs(margin)) + 0.5
    if margin > 0:
        return f"-{magnitude:.1f}", f"+{magnitude:.1f}"
    if margin < 0:
        return f"+{magnitude:.1f}", f"-{magnitude:.1f}"
    return "-0.5", "-0.5"


def points_from_boxscore_means(two_pm: float, three_pm: float, ftm: float) -> float:
    """Convert projected made-shot averages into points, without rounding inputs."""
    return 2.0 * float(two_pm) + 3.0 * float(three_pm) + float(ftm)

def current_team_player_history(
    player_rows: pd.DataFrame,
    team_abbr: str,
    day: date,
    lookback_days: int = 180,
) -> Tuple[pd.DataFrame, set[str], pd.DataFrame]:
    """Return recent player logs for the team's latest known franchise.

    Handles ESPN/NBA abbreviation variants. Players with ambiguous latest-team
    assignments are excluded, and old team rows never override a later transfer.
    """
    required = {"PLAYER_ID", "TEAM_ABBREVIATION", "GAME_DATE"}
    if player_rows is None or player_rows.empty or not required.issubset(player_rows.columns):
        empty = pd.DataFrame(columns=list(player_rows.columns) if player_rows is not None else [])
        return empty, set(), empty

    eligible = player_rows.copy()
    eligible["GAME_DATE"] = pd.to_datetime(eligible["GAME_DATE"], errors="coerce").dt.normalize()
    eligible["TEAM_ABBREVIATION"] = eligible["TEAM_ABBREVIATION"].map(normalize_team_abbreviation)
    eligible["PLAYER_ID"] = eligible["PLAYER_ID"].astype(str).str.strip()
    eligible = eligible.loc[
        eligible["GAME_DATE"].notna()
        & (eligible["GAME_DATE"] < pd.Timestamp(day))
        & eligible["PLAYER_ID"].ne("")
        & eligible["PLAYER_ID"].ne("nan")
    ].copy()
    if eligible.empty:
        return eligible, set(), eligible

    eligible = eligible.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"] if "GAME_ID" in eligible.columns else ["PLAYER_ID", "GAME_DATE"])
    team = normalize_team_abbreviation(team_abbr)

    # La rotación se construye únicamente con registros de la temporada NBA
    # correspondiente a la fecha elegida. Los CSV de la temporada anterior no
    # pueden aportar jugadores ni promedios a las tablas actuales.
    season_start_year = day.year if day.month >= 7 else day.year - 1
    season_start = pd.Timestamp(year=season_start_year, month=7, day=1)
    season_rows = eligible.loc[eligible["GAME_DATE"] >= season_start].copy()
    if season_rows.empty:
        return eligible, set(), season_rows

    # La franquicia actual se determina por la aparición más reciente dentro
    # de esta temporada, nunca por una mezcla de temporadas del caché.
    latest_dates = season_rows.groupby("PLAYER_ID")["GAME_DATE"].transform("max")
    latest_rows = season_rows.loc[season_rows["GAME_DATE"].eq(latest_dates)].copy()
    latest_team_counts = latest_rows.groupby("PLAYER_ID")["TEAM_ABBREVIATION"].nunique()
    unambiguous_ids = set(latest_team_counts.loc[latest_team_counts.eq(1)].index.astype(str))
    latest = latest_rows.loc[latest_rows["PLAYER_ID"].isin(unambiguous_ids)].drop_duplicates(
        subset=["PLAYER_ID"], keep="last"
    )
    active_ids = set(latest.loc[latest["TEAM_ABBREVIATION"] == team, "PLAYER_ID"])

    # No se recuperan jugadores usando registros antiguos de un equipo: hacerlo
    # reintroduciría traspasados cuando el caché no tenga una fila reciente local.
    team_rows = season_rows.loc[season_rows["TEAM_ABBREVIATION"] == team].copy()
    team_history = team_rows.loc[team_rows["PLAYER_ID"].isin(active_ids)].copy()
    if team_history.empty:
        return eligible, active_ids, team_history

    cache_as_of = team_history["GAME_DATE"].max()
    cutoff = cache_as_of - pd.Timedelta(days=max(1, int(lookback_days)))
    recent = team_history.loc[team_history["GAME_DATE"] >= cutoff].copy()
    if recent.empty:
        recent = team_history
    return eligible, active_ids, recent


def build_player_prop_lines(
    player_rows: pd.DataFrame,
    team_abbr: str,
    day: date,
    status_rows: pd.DataFrame | None = None,
    n_simulations: int = 12000,
    seed: int = 20261226,
    opponent_factors: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build empirical player points/assists/rebounds/blocks markets from current-season logs.

    Probabilities are weighted-bootstrap estimates from each player's last 15 appearances.
    GTD probabilities are conditional on the player taking the court; OUT players are excluded.
    """
    base_stat_labels = {
        "PTS": "Puntos",
        "AST": "Asistencias",
        "REB": "Rebotes",
        "BLK": "Tapones",
        "STL": "Robos",
        "FG2M": "Dobles anotados",
        "FG3M": "Triples anotados",
        "FGM": "Tiros de campo anotados",
        "FTM": "Tiros libres anotados",
        "TOV": "Pérdidas",
        "OREB": "Rebotes ofensivos",
        "DREB": "Rebotes defensivos",
    }
    combo_labels = {
        "PRA": "Puntos + Rebotes + Asistencias",
        "PR": "Puntos + Rebotes",
        "PA": "Puntos + Asistencias",
        "RA": "Rebotes + Asistencias",
        "SB": "Robos + Tapones",
    }
    stat_labels = {**base_stat_labels, **combo_labels}
    line_columns = [
        "Jugador", "Equipo", "Estado", "Estadística", "Minutos proyectados",
        "Proyección", "Línea", "Más (%)", "Menos (%)", "Muestra (PJ)",
        "Muestra efectiva", "Peso del ajuste (%)", "Tendencia de minutos", "Calibración", "Último partido", "Ajuste rival (%)", "Calidad de muestra",
    ]
    excluded_columns = ["Jugador", "Equipo", "Estado", "Motivo"]
    missing_columns = ["Jugador", "Equipo", "Motivo", "Último partido"]
    empty_lines = pd.DataFrame(columns=line_columns)
    empty_excluded = pd.DataFrame(columns=excluded_columns)
    empty_missing = pd.DataFrame(columns=missing_columns)
    team_code = normalize_team_abbreviation(team_abbr)

    status_by_id: dict[str, str] = {}
    status_by_name: dict[str, str] = {}
    if status_rows is not None and not status_rows.empty:
        for _, row in status_rows.iterrows():
            raw_status = str(row.get("Status", "Activo") or "Activo").strip()
            upper_status = raw_status.upper()
            normalized_status = (
                upper_status if upper_status in {"OUT", "GTD"}
                else classify_injury_status(raw_status) or "Activo"
            )
            player_id = str(row.get("PLAYER_ID", "") or "").strip()
            player_name = str(row.get("PLAYER_NAME", row.get("Jugador", "")) or "").strip()
            if player_id and player_id.lower() != "nan":
                status_by_id[player_id] = normalized_status
            key = normalize_player_name(player_name)
            if key:
                status_by_name[key] = normalized_status

    if player_rows is None or player_rows.empty:
        return empty_lines, empty_excluded, empty_missing

    _, active_ids, team_history = current_team_player_history(
        player_rows, team_code, day, lookback_days=180
    )
    if team_history.empty or not active_ids:
        no_data_rows = []
        if status_rows is not None and not status_rows.empty:
            for _, row in status_rows.iterrows():
                name = str(row.get("PLAYER_NAME", row.get("Jugador", "")) or "").strip()
                if name:
                    status = status_by_name.get(normalize_player_name(name), "Activo")
                    reason = "OUT · sin mercado" if status == "OUT" else "Sin historial verificable de esta temporada"
                    no_data_rows.append({
                        "Jugador": name, "Equipo": team_code, "Motivo": reason,
                        "Último partido": "N/D",
                    })
        return empty_lines, empty_excluded, pd.DataFrame(no_data_rows, columns=missing_columns)

    history = team_history.copy()
    history["PLAYER_ID"] = history["PLAYER_ID"].astype(str).str.strip()
    history["GAME_DATE"] = pd.to_datetime(history["GAME_DATE"], errors="coerce").dt.normalize()
    if "MIN_NUM" not in history.columns:
        history["MIN_NUM"] = pd.to_numeric(history.get("MIN", 0), errors="coerce")
    history["MIN_NUM"] = pd.to_numeric(history["MIN_NUM"], errors="coerce")
    raw_stat_columns = ["PTS", "AST", "REB", "BLK", "STL", "FG3M", "FGM", "FTM", "TOV", "OREB", "DREB"]
    for stat in raw_stat_columns:
        if stat not in history.columns:
            history[stat] = np.nan
        history[stat] = pd.to_numeric(history[stat], errors="coerce").clip(lower=0.0)
    # Dobles anotados = tiros de campo convertidos menos triples convertidos.
    history["FG2M"] = (history["FGM"] - history["FG3M"]).clip(lower=0.0)
    # No inferir robos ni tapones si la fuente no los entregó.
    for stat in ("PTS", "AST", "REB", "BLK", "STL", "FG2M", "FG3M", "FGM", "FTM", "TOV", "OREB", "DREB"):
        if stat in history.columns:
            history[stat] = pd.to_numeric(history[stat], errors="coerce")

    player_calibrators, _player_calibration_diagnostics = _fit_player_prop_calibrators(player_rows, day)
    rng = np.random.default_rng(int(seed))
    draws_count = max(2000, min(int(n_simulations), 30000))
    factor_map = opponent_factors or {}
    records: list[dict] = []
    excluded: list[dict] = []
    missing: list[dict] = []
    processed_ids: set[str] = set()

    for player_id in sorted(active_ids):
        group = history.loc[history["PLAYER_ID"].eq(str(player_id))].copy()
        if group.empty:
            continue
        group = group.sort_values(["GAME_DATE", "GAME_ID"] if "GAME_ID" in group.columns else ["GAME_DATE"])
        player_name = str(group.iloc[-1].get("PLAYER_NAME", "") or "").strip()
        status = status_by_id.get(str(player_id), status_by_name.get(normalize_player_name(player_name), "Activo"))
        processed_ids.add(str(player_id))

        if status == "OUT":
            excluded.append({
                "Jugador": player_name, "Equipo": team_code, "Estado": "OUT",
                "Motivo": "Excluido: no se generan mercados para jugadores OUT.",
            })
            continue

        group = group.loc[group["MIN_NUM"].notna() & (group["MIN_NUM"] > 0)].copy()
        if group.empty:
            missing.append({
                "Jugador": player_name, "Equipo": team_code,
                "Motivo": "Sin minutos válidos en el historial disponible.",
                "Último partido": "N/D",
            })
            continue
        latest_date = pd.Timestamp(group["GAME_DATE"].max())
        age_days = max(0, int((pd.Timestamp(day) - latest_date).days))
        if age_days > 45:
            missing.append({
                "Jugador": player_name, "Equipo": team_code,
                "Motivo": f"Sin aparición en los últimos 45 días ({age_days} días).",
                "Último partido": latest_date.date().isoformat(),
            })
            continue

        logs = group.tail(15).reset_index(drop=True)
        minutes = pd.to_numeric(logs["MIN_NUM"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        valid_min = minutes > 0
        logs = logs.loc[valid_min].reset_index(drop=True)
        minutes = minutes[valid_min]
        if len(logs) == 0:
            continue

        # Recency-weighted bootstrap: the latest appearance has the largest weight.
        recency = np.arange(len(logs) - 1, -1, -1, dtype=float)
        weights = np.power(0.5, recency / 6.0)
        weights = weights / weights.sum()
        effective_sample_size = float(1.0 / np.sum(np.square(weights)))
        baseline_history = group.iloc[:-len(logs)].copy() if len(group) > len(logs) else group.iloc[0:0].copy()
        base_minutes, expected_minutes, minute_dispersion, role_shift, minute_trend = _project_player_minutes(
            minutes, weights
        )
        sample_index = rng.choice(len(logs), size=draws_count, replace=True, p=weights)
        sampled_minutes = np.clip(
            expected_minutes + minute_dispersion * (minutes[sample_index] - base_minutes),
            0.0, 55.0,
        )
        quality = (
            "Alta (10+ PJ)" if len(logs) >= 10
            else "Media (5-9 PJ)" if len(logs) >= 5
            else "Baja (<5 PJ)"
        )
        player_status = (
            "GTD · condicionada a jugar" if status == "GTD" else "Activo"
        )

        simulated_by_stat: dict[str, np.ndarray] = {}
        effective_sample_sizes_by_stat: dict[str, float] = {}
        sample_counts_by_stat: dict[str, int] = {}
        for stat in base_stat_labels:
            if stat not in logs.columns:
                continue
            observed_series = pd.to_numeric(logs[stat], errors="coerce")
            # Missing source values are excluded and reweighted; they are never turned into zero.
            valid_stat = observed_series.notna().to_numpy()
            stat_sample_count = int(valid_stat.sum())
            if stat_sample_count < max(3, int(np.ceil(len(logs) * 0.60))):
                continue
            if bool(valid_stat.all()):
                observed = observed_series.to_numpy(dtype=float)
                stat_sample_index = sample_index
                stat_sampled_minutes = sampled_minutes
                stat_minutes = minutes
                stat_weights = weights
            else:
                stat_weights = weights[valid_stat]
                stat_weights = stat_weights / stat_weights.sum()
                stat_minutes = minutes[valid_stat]
                stat_base_minutes, stat_expected_minutes, stat_dispersion, _, _ = _project_player_minutes(
                    stat_minutes, stat_weights
                )
                stat_sample_index = rng.choice(
                    int(valid_stat.sum()), size=draws_count, replace=True, p=stat_weights
                )
                stat_sampled_minutes = np.clip(
                    stat_expected_minutes
                    + stat_dispersion * (stat_minutes[stat_sample_index] - stat_base_minutes),
                    0.0, 55.0,
                )
                observed = observed_series.to_numpy(dtype=float)[valid_stat]
            effective_sample_sizes_by_stat[stat] = float(1.0 / np.sum(np.square(stat_weights)))
            sample_counts_by_stat[stat] = stat_sample_count
            rates = _adjusted_player_rates(
                observed, stat_minutes, baseline_history, stat, role_shift
            )
            factor = float(factor_map.get(stat, 1.0))
            if not np.isfinite(factor):
                factor = 1.0
            pace_factor = float(factor_map.get("PACE", 1.0))
            if not np.isfinite(pace_factor):
                pace_factor = 1.0
            factor = float(np.clip(factor * pace_factor, 0.90, 1.10))
            simulated_by_stat[stat] = np.rint(np.maximum(
                0.0, rates[stat_sample_index] * stat_sampled_minutes * factor
            ))
        if "FGM" in simulated_by_stat and "FG3M" in simulated_by_stat:
            simulated_by_stat["FG2M"] = np.maximum(
                0, simulated_by_stat["FGM"] - simulated_by_stat["FG3M"]
            )
        if all(key in simulated_by_stat for key in ("PTS", "REB", "AST")):
            simulated_by_stat["PRA"] = (
                simulated_by_stat["PTS"] + simulated_by_stat["REB"] + simulated_by_stat["AST"]
            )
        if all(key in simulated_by_stat for key in ("PTS", "REB")):
            simulated_by_stat["PR"] = simulated_by_stat["PTS"] + simulated_by_stat["REB"]
        if all(key in simulated_by_stat for key in ("PTS", "AST")):
            simulated_by_stat["PA"] = simulated_by_stat["PTS"] + simulated_by_stat["AST"]
        if all(key in simulated_by_stat for key in ("REB", "AST")):
            simulated_by_stat["RA"] = simulated_by_stat["REB"] + simulated_by_stat["AST"]
        if all(key in simulated_by_stat for key in ("STL", "BLK")):
            simulated_by_stat["SB"] = simulated_by_stat["STL"] + simulated_by_stat["BLK"]

        # Los mercados combinados dependen de todos sus componentes: su evidencia
        # efectiva se limita al componente con menor cobertura, nunca al promedio.
        for combo, components in _PLAYER_PROP_CALIBRATION_COMBOS.items():
            if all(component in effective_sample_sizes_by_stat for component in components):
                effective_sample_sizes_by_stat[combo] = min(
                    effective_sample_sizes_by_stat[component] for component in components
                )
                sample_counts_by_stat[combo] = min(
                    sample_counts_by_stat[component] for component in components
                )
        if "FG2M" in simulated_by_stat and all(
            component in effective_sample_sizes_by_stat for component in ("FGM", "FG3M")
        ):
            effective_sample_sizes_by_stat["FG2M"] = min(
                effective_sample_sizes_by_stat["FGM"],
                effective_sample_sizes_by_stat["FG3M"],
            )
            sample_counts_by_stat["FG2M"] = min(
                sample_counts_by_stat["FGM"],
                sample_counts_by_stat["FG3M"],
            )

        for stat, simulated in simulated_by_stat.items():
            label = stat_labels[stat]
            if simulated.size == 0:
                continue
            projection = float(np.mean(simulated))
            q10, q90 = np.quantile(simulated, [0.10, 0.90])
            first_line = float(np.floor(q10) + 0.5)
            last_line = float(np.ceil(q90) - 0.5)
            if last_line < first_line:
                last_line = first_line
            market_lines = np.arange(first_line, last_line + 0.01, 1.0)
            for market_line in market_lines:
                raw_p_over = float(np.mean(simulated > market_line))
                stat_effective_sample_size = effective_sample_sizes_by_stat.get(
                    stat, effective_sample_size
                )
                stat_sample_count = sample_counts_by_stat.get(stat, len(logs))
                p_over, calibration_label, adjustment_weight = _calibrate_player_probability(
                    raw_p_over,
                    stat,
                    player_calibrators,
                    stat_effective_sample_size,
                    _player_calibration_diagnostics,
                    role_shift=role_shift,
                )
                p_under = 1.0 - p_over
                stat_quality = (
                    "Alta" if stat_sample_count >= 10 and stat_effective_sample_size >= 7.0
                    else "Media" if stat_sample_count >= 5 and stat_effective_sample_size >= 3.5
                    else "Baja"
                )
                records.append({
                    "Jugador": player_name,
                    "Equipo": team_code,
                    "Estado": player_status,
                    "Estadística": label,
                    "Minutos proyectados": expected_minutes,
                    "Proyección": projection,
                    "Línea": round(float(market_line), 1),
                    "Más (%)": p_over * 100.0,
                    "Menos (%)": p_under * 100.0,
                    "Muestra (PJ)": stat_sample_count,
                    "Muestra efectiva": stat_effective_sample_size,
                    "Peso del ajuste (%)": adjustment_weight,
                    "Tendencia de minutos": minute_trend,
                    "Calibración": calibration_label,
                    "Último partido": latest_date.date().isoformat(),
                    "Ajuste rival (%)": float(factor_map.get(stat, 1.0)) * 100.0,
                    "Calidad de muestra": stat_quality,
                })

    # Keep official/manual absences visible even when they cannot receive a data-backed projection.
    if status_rows is not None and not status_rows.empty:
        for _, row in status_rows.iterrows():
            player_id = str(row.get("PLAYER_ID", "") or "").strip()
            player_name = str(row.get("PLAYER_NAME", row.get("Jugador", "")) or "").strip()
            if not player_name or (player_id and player_id in processed_ids):
                continue
            status = status_by_name.get(normalize_player_name(player_name), "Activo")
            if status == "OUT":
                excluded.append({
                    "Jugador": player_name, "Equipo": team_code, "Estado": "OUT",
                    "Motivo": "Excluido: OUT y sin historial individual suficiente.",
                })
            else:
                missing.append({
                    "Jugador": player_name, "Equipo": team_code,
                    "Motivo": "Sin historial individual verificable para esta temporada.",
                    "Último partido": "N/D",
                })

    lines_frame = pd.DataFrame(records, columns=line_columns)
    if not lines_frame.empty:
        lines_frame = lines_frame.sort_values(
            ["Equipo", "Jugador", "Estadística", "Línea"]
        ).reset_index(drop=True)
    return (
        lines_frame,
        pd.DataFrame(excluded, columns=excluded_columns).drop_duplicates(
            subset=["Jugador", "Equipo"], keep="first"
        ).reset_index(drop=True),
        pd.DataFrame(missing, columns=missing_columns).drop_duplicates(
            subset=["Jugador", "Equipo"], keep="first"
        ).reset_index(drop=True),
    )
