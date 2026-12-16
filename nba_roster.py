"""Helpers for building team player rotations from cached NBA player game logs."""
from __future__ import annotations

import re
import unicodedata
from datetime import date
from typing import Tuple

import pandas as pd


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
    raw = re.sub(r"(?<!\\w)(?:jr|sr|ii|iii|iv)\\.?(?!\\w)", " ", raw, flags=re.I)
    raw = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]", "", raw.casefold())


def classify_injury_status(value: object) -> str | None:
    """Map report wording/reasons to the app's conservative OUT/GTD/Activo states."""
    text = str(value or "").strip().casefold()
    if not text:
        return None
    if re.search(
        r"\\b(not\\s+available|unavailable|out|suspended|suspension|inactive|ineligible|"
        r"not\\s+with\\s+team|away\\s+from\\s+team|personal\\s+reasons|"
        r"injury\\s+management|rest|g[\\s-]*league|on\\s+assignment)\\b",
        text,
    ):
        return "OUT"
    if re.search(r"\\b(questionable|doubtful|probable|day[- ]to[- ]day|game[- ]time\\s+decision)\\b", text):
        return "GTD"
    if re.search(r"\\b(available|active)\\b", text):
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
        name_parts = [part for part in re.split(r"[\\s,]+", name) if part]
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
