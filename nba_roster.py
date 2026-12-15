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


def normalize_team_abbreviation(value: object) -> str:
    raw = str(value or "").strip().upper()
    if raw in TEAM_CODE_ALIASES:
        return TEAM_CODE_ALIASES[raw]
    name_key = re.sub(r"[^A-Z0-9 ]", "", unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode())
    return TEAM_NAME_ALIASES.get(name_key, raw)


def current_team_player_history(
    player_rows: pd.DataFrame,
    team_abbr: str,
    day: date,
    lookback_days: int = 180,
) -> Tuple[pd.DataFrame, set[str], pd.DataFrame]:
    """Return recent player logs for the team's latest known franchise.

    Handles ESPN/NBA abbreviation variants and falls back to the latest team
    records when a feed has incomplete transfer history or inconsistent IDs.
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

    eligible = eligible.sort_values(["PLAYER_ID", "GAME_DATE"])
    latest = eligible.groupby("PLAYER_ID", as_index=False).tail(1)
    team = normalize_team_abbreviation(team_abbr)
    active_ids = set(latest.loc[latest["TEAM_ABBREVIATION"] == team, "PLAYER_ID"])

    # ESPN snapshots can omit an older team-change row; never let that make a
    # team with valid local logs appear empty.
    team_rows = eligible.loc[eligible["TEAM_ABBREVIATION"] == team].copy()
    if not active_ids and not team_rows.empty:
        team_latest = team_rows.groupby("PLAYER_ID", as_index=False).tail(1)
        active_ids = set(team_latest["PLAYER_ID"])
    team_history = team_rows.loc[team_rows["PLAYER_ID"].isin(active_ids)].copy()
    if team_history.empty:
        return eligible, active_ids, team_history

    cache_as_of = team_history["GAME_DATE"].max()
    cutoff = cache_as_of - pd.Timedelta(days=max(1, int(lookback_days)))
    recent = team_history.loc[team_history["GAME_DATE"] >= cutoff].copy()
    if recent.empty:
        recent = team_history
    return eligible, active_ids, recent
