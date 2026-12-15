"""Helpers for building team player rotations from cached NBA player game logs."""
from __future__ import annotations

from datetime import date
from typing import Tuple

import pandas as pd


def current_team_player_history(
    player_rows: pd.DataFrame,
    team_abbr: str,
    day: date,
    lookback_days: int = 180,
) -> Tuple[pd.DataFrame, set[str], pd.DataFrame]:
    """Return eligible rows, current-team player IDs and their recent team logs.

    The lookback is anchored to the newest available game in that team's cache,
    not the selected calendar date. This keeps a valid but older snapshot usable
    while a scheduled cache refresh is pending.
    """
    required = {"PLAYER_ID", "TEAM_ABBREVIATION", "GAME_DATE"}
    if player_rows is None or player_rows.empty or not required.issubset(player_rows.columns):
        empty = pd.DataFrame(columns=list(player_rows.columns) if player_rows is not None else [])
        return empty, set(), empty

    eligible = player_rows.copy()
    eligible["GAME_DATE"] = pd.to_datetime(eligible["GAME_DATE"], errors="coerce").dt.normalize()
    eligible["TEAM_ABBREVIATION"] = eligible["TEAM_ABBREVIATION"].astype(str).str.strip().str.upper()
    eligible["PLAYER_ID"] = eligible["PLAYER_ID"].astype(str)
    eligible = eligible.loc[
        eligible["GAME_DATE"].notna() & (eligible["GAME_DATE"] < pd.Timestamp(day))
    ].copy()
    if eligible.empty:
        return eligible, set(), eligible

    eligible = eligible.sort_values(["PLAYER_ID", "GAME_DATE"])
    latest = eligible.groupby("PLAYER_ID", as_index=False).tail(1)
    team = str(team_abbr).strip().upper()
    active_ids = set(latest.loc[latest["TEAM_ABBREVIATION"] == team, "PLAYER_ID"])
    if not active_ids:
        return eligible, set(), eligible.iloc[0:0].copy()

    team_history = eligible.loc[
        (eligible["TEAM_ABBREVIATION"] == team) & eligible["PLAYER_ID"].isin(active_ids)
    ].copy()
    if team_history.empty:
        return eligible, active_ids, team_history

    # Cache recency is measured against its own latest game date. Using day-180
    # incorrectly emptied every team when a snapshot was older than six months.
    cache_as_of = team_history["GAME_DATE"].max()
    cutoff = cache_as_of - pd.Timedelta(days=max(1, int(lookback_days)))
    recent = team_history.loc[team_history["GAME_DATE"] >= cutoff].copy()
    if recent.empty:
        recent = team_history
    return eligible, active_ids, recent
