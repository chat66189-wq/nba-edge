"""Fallback gratuito de datos NBA mediante ESPN Site API pública.

No necesita API key. Los endpoints son públicos/no documentados oficialmente por ESPN;
por ello el módulo valida esquemas y falla de forma explícita y controlada.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

LOG = logging.getLogger("nba_data_provider")
BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.espn.com/",
    "Origin": "https://www.espn.com",
}
SESSION = requests.Session()
SESSION.headers.update(HEADERS)

# ESPN occasionally uses abbreviations that differ from NBA.com.
ESPN_TO_NBA = {
    "GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "WSH": "WAS",
    "PHO": "PHX", "UTAH": "UTA", "BKN": "BKN", "BRK": "BKN",
}
NBA_TEAM_NAMES = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets",
    "CHA": "Charlotte Hornets", "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets", "DET": "Detroit Pistons",
    "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "LA Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat", "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans", "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards",
}

TEAM_COLUMNS = [
    "GAME_ID", "GAME_DATE", "TEAM_ID", "TEAM_ABBREVIATION", "MATCHUP", "MIN",
    "FGA", "FTA", "FGM", "FG3M", "FTM", "OREB", "DREB", "REB", "AST",
    "BLK", "TOV", "PF", "PTS",
]
PLAYER_COLUMNS = [
    "GAME_ID", "GAME_DATE", "PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION",
    "MIN", "PTS", "REB", "AST", "FG3M", "TOV", "BLK", "FGM", "FGA", "FTA",
    "OREB", "DREB", "FTM", "STL",
]


def _get_json(url: str, params: dict | None = None, timeout: float = 7.0) -> dict:
    """GET JSON con sesión persistente, cabeceras de navegador y reintentos acotados.

    Un 403 puede ser un bloqueo de ESPN a la IP de salida; los reintentos no
    garantizan evitarlo, pero permiten recuperarse de respuestas transitorias.
    """
    attempts = 4
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = SESSION.get(url, params=params, timeout=(5.0, timeout))
            if response.status_code in {403, 429, 500, 502, 503, 504}:
                response.raise_for_status()
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("ESPN devolvió un JSON inesperado.")
            return payload
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt >= attempts - 1:
                break
            delay = min(2 ** attempt, 8)
            LOG.warning(
                "ESPN request falló (intento %s/%s): %s. Reintentando en %ss.",
                attempt + 1, attempts, exc, delay,
            )
            time.sleep(delay)
    raise RuntimeError(f"No se pudo obtener JSON de ESPN tras {attempts} intentos: {last_error}") from last_error


def _get_team_entries(payload: dict) -> list[dict]:
    out = []
    for sport in payload.get("sports", []) or []:
        for league in sport.get("leagues", []) or []:
            for wrapper in league.get("teams", []) or []:
                team = wrapper.get("team", wrapper)
                if team.get("id") and team.get("abbreviation"):
                    out.append(team)
    if not out:
        raise ValueError("ESPN no devolvió la lista de equipos NBA.")
    return out


def _event_status_types(event: dict) -> list[dict]:
    """ESPN coloca el estado en event.status o dentro de competitions[].status."""
    found: list[dict] = []
    status = event.get("status")
    if isinstance(status, dict):
        status_type = status.get("type")
        if isinstance(status_type, dict):
            found.append(status_type)
        elif status:
            found.append(status)
    for competition in event.get("competitions", []) or []:
        if not isinstance(competition, dict):
            continue
        comp_status = competition.get("status")
        if not isinstance(comp_status, dict):
            continue
        status_type = comp_status.get("type")
        if isinstance(status_type, dict):
            found.append(status_type)
        elif comp_status:
            found.append(comp_status)
    return found


def _event_is_completed(event: dict) -> bool:
    for status_type in _event_status_types(event):
        state = str(status_type.get("state", "")).strip().lower()
        name = str(status_type.get("name", "")).strip().upper()
        completed = status_type.get("completed")
        if completed is True or state in {"post", "final"} or name in {
            "STATUS_FINAL", "STATUS_FULL_TIME", "FINAL"
        }:
            return True
    return False


def _event_competitors(event: dict) -> tuple[dict | None, dict | None]:
    competitions = event.get("competitions") or []
    if not competitions:
        return None, None
    home = away = None
    for competitor in competitions[0].get("competitors", []) or []:
        side = str(competitor.get("homeAway", "")).lower()
        if side == "home":
            home = competitor
        elif side == "away":
            away = competitor
    return home, away


def _float_stat(value: Any) -> float:
    if value is None:
        return 0.0
    text = str(value).strip().replace(",", "")
    if not text or text in {"--", "-", "N/A"}:
        return 0.0
    # ESPN displays made-attempted values as '12-25'. The caller chooses made/attempted.
    try:
        return float(text)
    except ValueError:
        return 0.0


def _min_to_float(value: Any) -> float:
    text = str(value or "0").strip()
    if ":" in text:
        parts = text.split(":")
        try:
            if len(parts) == 2:
                return float(parts[0]) + float(parts[1]) / 60
            if len(parts) == 3:
                return float(parts[0]) * 60 + float(parts[1]) + float(parts[2]) / 60
        except ValueError:
            return 0.0
    return _float_stat(value)


def _date_et(raw: Any) -> str:
    stamp = pd.to_datetime(raw, utc=True, errors="coerce")
    if pd.isna(stamp):
        return ""
    return stamp.tz_convert("America/New_York").date().isoformat()


def _abbr(team: dict) -> str:
    value = str(team.get("abbreviation", "")).upper()
    return ESPN_TO_NBA.get(value, value)


def _stats_from_items(items: list[dict]) -> dict[str, Any]:
    raw: dict[str, Any] = {}
    for item in items or []:
        name = str(item.get("name") or item.get("label") or item.get("abbreviation") or "").lower()
        display = item.get("displayValue", item.get("value", item.get("displayName", "0")))
        if name:
            raw[name] = display
    return raw


def _made_attempted(raw: dict, *keys: str) -> tuple[float, float]:
    for key in keys:
        if key in raw:
            text = str(raw[key]).strip()
            m = re.search(r"(-?\d+(?:\.\d+)?)\s*[-/]\s*(-?\d+(?:\.\d+)?)", text)
            if m:
                return float(m.group(1)), float(m.group(2))
            return _float_stat(text), _float_stat(text)
    return 0.0, 0.0


def _pick(raw: dict, *keys: str) -> float:
    for key in keys:
        if key in raw:
            return _float_stat(raw[key])
    return 0.0


def _team_stat_map(team_box: dict) -> dict[str, float]:
    stats = _stats_from_items(team_box.get("statistics", []) or [])
    # Common ESPN names + fallback aliases. Team boxscore is preferred so REB includes
    # official team rebounds when ESPN provides them.
    fgm, fga = _made_attempted(stats, "fieldgoalsmade-fieldgoalsattempted", "fieldgoals", "fg")
    fg3m, _ = _made_attempted(stats, "threepointfieldgoalsmade-threepointfieldgoalsattempted", "threepointfieldgoals", "3pt")
    ftm, fta = _made_attempted(stats, "freethrowsmade-freethrowsattempted", "freethrows", "ft")
    if not fga:
        fga = _pick(stats, "fieldgoalsattempted", "fga")
    if not fgm:
        fgm = _pick(stats, "fieldgoalsmade", "fgm")
    if not fta:
        fta = _pick(stats, "freethrowsattempted", "fta")
    if not ftm:
        ftm = _pick(stats, "freethrowsmade", "ftm")
    if not fg3m:
        fg3m = _pick(stats, "threepointfieldgoalsmade", "3pm", "fg3m")
    oreb = _pick(stats, "offensiverebounds", "offensiverebound", "oreb", "or")
    dreb = _pick(stats, "defensiverebounds", "defensiverebound", "dreb", "dr")
    reb = _pick(stats, "totalrebounds", "rebounds", "reb") or (oreb + dreb)
    return {
        "MIN": _min_to_float(stats.get("minutes", stats.get("min", 0))),
        "FGA": fga, "FTA": fta, "FGM": fgm, "FG3M": fg3m, "FTM": ftm,
        "OREB": oreb, "DREB": dreb, "REB": reb,
        "AST": _pick(stats, "assists", "ast"), "BLK": _pick(stats, "blocks", "blk"), "STL": _pick(stats, "steals", "stl"),
        "TOV": _pick(stats, "totalturnovers", "turnovers", "turnover", "to", "tov"),
        "PF": _pick(stats, "fouls", "personalfouls", "personal_fouls", "pf"),
        "PTS": _pick(stats, "points", "pts"),
    }


def _player_groups(team_entry: dict) -> list[dict]:
    groups = team_entry.get("statistics", []) or []
    return [g for g in groups if isinstance(g, dict)]


def _player_rows_for_team(team_entry: dict, game_id: str, game_date: str, team_abbr: str, team_id: str) -> list[dict]:
    out: list[dict] = []
    for group in _player_groups(team_entry):
        labels = group.get("labels") or group.get("names") or group.get("keys") or []
        for athlete_row in group.get("athletes", []) or []:
            athlete = athlete_row.get("athlete", {}) or {}
            values = athlete_row.get("stats", []) or []
            stats = {str(k).lower(): v for k, v in zip(labels, values)}
            # Some ESPN summaries use nested statistics dictionaries.
            if not stats and isinstance(athlete_row.get("statistics"), list):
                stats = _stats_from_items(athlete_row["statistics"])
            fgm, fga = _made_attempted(stats, "fg", "fieldgoals")
            fg3m, _ = _made_attempted(stats, "3pt", "3p", "threepointfieldgoals")
            ftm, fta = _made_attempted(stats, "ft", "freethrows")
            def p(*keys: str) -> float:
                for key in keys:
                    if key in stats:
                        return _float_stat(stats[key])
                return 0.0
            minutes = _min_to_float(stats.get("min", 0))
            if not athlete.get("id") or minutes <= 0:
                continue
            out.append({
                "GAME_ID": game_id, "GAME_DATE": game_date,
                "PLAYER_ID": str(athlete.get("id")),
                "PLAYER_NAME": athlete.get("displayName") or athlete.get("fullName") or "Unknown",
                "TEAM_ID": team_id, "TEAM_ABBREVIATION": team_abbr, "MIN": minutes,
                "PTS": p("pts", "points"), "REB": p("reb", "rebounds"),
                "AST": p("ast", "assists"), "FG3M": fg3m or p("3pm", "fg3m"),
                "TOV": p("to", "tov", "turnovers"), "BLK": p("blk", "blocks"), "STL": p("stl", "steals"),
                "FGM": fgm or p("fgm"), "FGA": fga or p("fga"), "FTA": fta or p("fta"),
                "OREB": p("oreb", "or"), "DREB": p("dreb", "dr"), "FTM": ftm or p("ftm"),
            })
    return out



def _boxscore_team_assignment(team_obj: dict, home_abbr: str, home_id: str, away_abbr: str, away_id: str) -> tuple[str, str] | None:
    """Resolve a boxscore side only from explicit, consistent metadata."""
    team_obj = team_obj if isinstance(team_obj, dict) else {}
    raw_id = str(team_obj.get("id") or "").strip()
    raw_abbr = _abbr(team_obj).strip().upper()
    id_to_side = {}
    if home_id:
        id_to_side[home_id] = (home_abbr, home_id)
    if away_id:
        id_to_side[away_id] = (away_abbr, away_id)
    if raw_id:
        resolved = id_to_side.get(raw_id)
        if resolved is None or (raw_abbr and raw_abbr != resolved[0]):
            return None
        return resolved
    if raw_abbr == home_abbr and home_abbr:
        return home_abbr, home_id
    if raw_abbr == away_abbr and away_abbr:
        return away_abbr, away_id
    return None

def _parse_summary(payload: dict, event: dict) -> tuple[list[dict], list[dict]]:
    box = payload.get("boxscore", {}) or {}
    team_boxes = box.get("teams", []) or []
    player_boxes = box.get("players", []) or []
    if len(team_boxes) < 2:
        raise ValueError("El resumen ESPN no incluye dos boxscores de equipo.")
    competitors = []
    home, away = _event_competitors(event)
    if home is None or away is None:
        # Try summary event data if the schedule object omitted competitors.
        header = payload.get("header", {}) or {}
        competitions = header.get("competitions", []) or []
        if competitions:
            for comp in competitions:
                for c in comp.get("competitors", []) or []:
                    competitors.append(c)
            home = next((x for x in competitors if x.get("homeAway") == "home"), None)
            away = next((x for x in competitors if x.get("homeAway") == "away"), None)
    if home is None or away is None:
        raise ValueError("No se pudo identificar local y visitante en el evento ESPN.")

    def side_meta(c: dict) -> tuple[str, str, str]:
        team = c.get("team", {}) or {}
        return _abbr(team), str(team.get("id", "")), str(team.get("displayName") or team.get("name") or "")
    home_abbr, home_id, home_name = side_meta(home)
    away_abbr, away_id, away_name = side_meta(away)
    event_id = str(event.get("id") or (payload.get("header", {}).get("id")) or "")
    game_id = f"ESPN{event_id}"
    game_date = _date_et(event.get("date") or payload.get("header", {}).get("competitions", [{}])[0].get("date"))
    if not game_date:
        raise ValueError("ESPN no informó una fecha válida para el partido.")

    team_rows: list[dict] = []
    player_rows: list[dict] = []
    for team_box in team_boxes:
        assignment = _boxscore_team_assignment(team_box.get("team", {}) or {}, home_abbr, home_id, away_abbr, away_id)
        if assignment is None:
            continue
        abbr, _resolved_id = assignment
        is_home = abbr == home_abbr
        team_id = home_id if is_home else away_id
        opponent_abbr = away_abbr if is_home else home_abbr
        name = home_name if is_home else away_name
        stats = _team_stat_map(team_box)
        # A final score is always present in completed events; use competitor score
        # if ESPN's team-stat block omits points.
        competitor = home if is_home else away
        stats["PTS"] = stats["PTS"] or _float_stat(competitor.get("score", 0))
        if stats["MIN"] <= 0:
            stats["MIN"] = 240.0
        team_rows.append({
            "GAME_ID": game_id, "GAME_DATE": game_date, "TEAM_ID": team_id,
            "TEAM_ABBREVIATION": abbr,
            "MATCHUP": f"{abbr} vs. {opponent_abbr}" if is_home else f"{abbr} @ {opponent_abbr}",
            **stats,
        })
    for team_entry in player_boxes:
        assignment = _boxscore_team_assignment(team_entry.get("team", {}) or {}, home_abbr, home_id, away_abbr, away_id)
        if assignment is None:
            LOG.warning("Se excluyó bloque de jugadores ESPN sin equipo verificable (game=%s, team=%s)", game_id, team_entry.get("team"))
            continue
        abbr, team_id = assignment
        player_rows.extend(_player_rows_for_team(team_entry, game_id, game_date, abbr, team_id))

    if len(team_rows) != 2:
        raise ValueError(f"Boxscore ESPN incompleto: {len(team_rows)} equipos identificados.")
    # ESPN no siempre incluye minutos agregados en las estadísticas del equipo.
    # La suma de minutos de jugadores permite detectar OT (265, 290, etc.) y evitar
    # normalizar un partido con prórroga como si hubiera durado exactamente 240 min.
    player_minutes: dict[str, float] = {}
    for prow in player_rows:
        key = str(prow["TEAM_ABBREVIATION"])
        player_minutes[key] = player_minutes.get(key, 0.0) + float(prow.get("MIN", 0) or 0)
    for row in team_rows:
        if player_minutes.get(row["TEAM_ABBREVIATION"], 0) > 0:
            row["MIN"] = player_minutes[row["TEAM_ABBREVIATION"]]
        if not row.get("MIN") or row["MIN"] <= 0:
            row["MIN"] = 240.0
    return team_rows, player_rows


def espn_season_year(season: str) -> int:
    """ESPN etiqueta temporadas NBA por el año en que terminan (2026 = 2025-26)."""
    match = re.fullmatch(r"(\d{4})-(\d{2})", str(season).strip())
    if not match:
        raise ValueError(f"Temporada NBA inválida: {season!r}; se esperaba YYYY-YY.")
    start = int(match.group(1))
    end = (start // 100) * 100 + int(match.group(2))
    if end <= start:
        end += 100
    if end != start + 1:
        raise ValueError(f"Temporada NBA inconsistente: {season!r}.")
    return end



def _parse_roster_player_ids(payload: dict) -> set[str]:
    """Extract ESPN athlete IDs from flat or position-grouped roster payloads."""
    ids: set[str] = set()
    athletes = payload.get("athletes", []) or []
    for item in athletes:
        if not isinstance(item, dict):
            continue
        nested = item.get("items")
        if isinstance(nested, list):
            for athlete in nested:
                if isinstance(athlete, dict) and athlete.get("id"):
                    ids.add(str(athlete["id"]).strip())
        elif item.get("id"):
            ids.add(str(item["id"]).strip())
    return {value for value in ids if value}


def _fetch_current_roster_ids(teams: list[dict], timeout: float, workers: int) -> dict[str, set[str]]:
    """Fetch current ESPN roster membership for every NBA franchise."""
    def load(team: dict) -> tuple[str, set[str]]:
        team_id = str(team.get("id") or "").strip()
        abbr = _abbr(team)
        if not team_id or not abbr:
            raise ValueError(f"Equipo ESPN sin ID/abreviatura para validar roster: {team!r}")
        payload = _get_json(f"{BASE}/teams/{team_id}/roster", params={"limit": 500}, timeout=timeout)
        ids = _parse_roster_player_ids(payload)
        if len(ids) < 8:
            raise RuntimeError(f"Roster ESPN insuficiente para {abbr}: {len(ids)} jugadores.")
        return abbr, ids

    result: dict[str, set[str]] = {}
    errors: list[str] = []
    with cf.ThreadPoolExecutor(max_workers=min(workers, 12)) as pool:
        futures = {pool.submit(load, team): team for team in teams}
        for future in cf.as_completed(futures):
            try:
                abbr, ids = future.result()
                result[abbr] = ids
            except Exception as exc:
                team = futures[future]
                errors.append(f"{team.get('abbreviation')}: {exc}")
    if len(result) != len(teams):
        raise RuntimeError(
            f"No se pudo verificar el roster actual de todas las franquicias "
            f"({len(result)}/{len(teams)}). No se publicará una caché de jugadores sin validar. "
            + " | ".join(errors[:8])
        )
    return result


def _filter_player_rows_to_current_rosters(player_df: pd.DataFrame, teams: list[dict], rosters: dict[str, set[str]]) -> pd.DataFrame:
    """Keep only player-game rows whose team/player pair is on that team's current roster."""
    if player_df is None or player_df.empty:
        return pd.DataFrame(columns=list(player_df.columns) if player_df is not None else [])
    team_ids = {_abbr(team): str(team.get("id") or "").strip() for team in teams}
    allowed = {
        (team_ids.get(abbr, ""), str(player_id))
        for abbr, player_ids in rosters.items()
        for player_id in player_ids
        if team_ids.get(abbr, "")
    }
    keys = list(zip(player_df["TEAM_ID"].astype(str), player_df["PLAYER_ID"].astype(str)))
    return player_df.loc[[key in allowed for key in keys]].copy().reset_index(drop=True)


def fetch_espn_season_logs(season: str, cache_dir: str | Path, games_per_team: int = 20,
                           workers: int = 8, timeout: float = 7.0) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Construye logs por boxscore para los últimos N partidos completados de cada equipo."""
    start_year = int(str(season)[:4])
    espn_year = espn_season_year(season)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    team_path = cache / f"team_gamelog_{season.replace('-', '_')}.csv"
    player_path = cache / f"player_gamelog_{season.replace('-', '_')}.csv"

    teams_payload = _get_json(f"{BASE}/teams", params={"limit": 100}, timeout=timeout)
    teams = _get_team_entries(teams_payload)
    all_events: dict[str, dict] = {}
    per_team_errors: list[str] = []

    def load_schedule(team: dict) -> tuple[str, list[dict]]:
        # ESPN's team-schedule route is keyed by numeric ESPN team ID, not abbreviation.
        # Using /teams/{abbr}/schedule can return an empty schedule without an HTTP error.
        team_id = str(team.get("id", "")).strip()
        abbr = str(team.get("abbreviation", "")).upper()
        if not team_id:
            raise ValueError(f"ESPN no informó ID para el equipo {abbr or team!r}.")
        url = f"{BASE}/teams/{team_id}/schedule"
        payload = _get_json(
            url,
            params={"season": espn_year, "seasontype": 2},
            timeout=timeout,
        )
        events = payload.get("events", []) or []
        done = [e for e in events if _event_is_completed(e)]
        done.sort(key=lambda e: str(e.get("date", "")))
        if not events:
            LOG.warning(
                "ESPN schedule vacío para %s (id=%s, season=%s); claves=%s",
                abbr, team_id, espn_year, sorted(payload.keys()),
            )
        elif not done:
            statuses = sorted({
                str(status_type.get("state") or status_type.get("name") or "unknown")
                for event in events
                for status_type in (_event_status_types(event) or [{"state": "unknown"}])
            })
            LOG.warning(
                "ESPN no marcó partidos finalizados para %s (id=%s, season=%s); "
                "eventos=%s, estados=%s",
                abbr, team_id, espn_year, len(events), statuses,
            )
        return abbr, done[-max(1, int(games_per_team)):]

    with cf.ThreadPoolExecutor(max_workers=min(workers, 12)) as pool:
        futures = {pool.submit(load_schedule, team): team for team in teams}
        for future in cf.as_completed(futures):
            team = futures[future]
            try:
                abbr, events = future.result()
                for event in events:
                    event_id = str(event.get("id", ""))
                    if event_id:
                        all_events[event_id] = event
            except Exception as exc:
                per_team_errors.append(f"{team.get('abbreviation')}: {exc}")

    if not all_events:
        raise RuntimeError("ESPN no devolvió calendarios finalizados. " + " | ".join(per_team_errors[:5]))

    def load_summary(item: tuple[str, dict]) -> tuple[list[dict], list[dict]]:
        event_id, event = item
        payload = _get_json(f"{BASE}/summary", params={"event": event_id}, timeout=timeout)
        return _parse_summary(payload, event)

    team_rows: list[dict] = []
    player_rows: list[dict] = []
    summary_errors: list[str] = []
    with cf.ThreadPoolExecutor(max_workers=min(workers, 12)) as pool:
        futures = {pool.submit(load_summary, item): item[0] for item in all_events.items()}
        for future in cf.as_completed(futures):
            event_id = futures[future]
            try:
                t_rows, p_rows = future.result()
                team_rows.extend(t_rows)
                player_rows.extend(p_rows)
            except Exception as exc:
                summary_errors.append(f"{event_id}: {exc}")

    team_df = pd.DataFrame(team_rows, columns=TEAM_COLUMNS)
    player_df = pd.DataFrame(player_rows, columns=PLAYER_COLUMNS)
    if not player_df.empty:
        # La asignación del bloque de boxscore no basta: validamos cada jugador
        # contra el roster vigente de ESPN para impedir que un atleta etiquetado
        # en el equipo equivocado contamine la rotación.
        current_rosters = _fetch_current_roster_ids(teams, timeout=timeout, workers=workers)
        before_roster_filter = len(player_df)
        player_df = _filter_player_rows_to_current_rosters(player_df, teams, current_rosters)
        LOG.info(
            "Roster membership validation: %s/%s player rows retained",
            len(player_df), before_roster_filter,
        )
        if player_df.empty:
            raise RuntimeError("La validación contra los rosters actuales descartó todos los logs de jugadores.")
    if not team_df.empty:
        team_df = team_df.drop_duplicates(["GAME_ID", "TEAM_ABBREVIATION"]).sort_values(["GAME_DATE", "GAME_ID"])
        # Validate minimum schema and season dates before replacing a previously good cache.
        if len(team_df) < 100 or team_df["TEAM_ABBREVIATION"].nunique() < 20:
            raise RuntimeError(f"Fallback ESPN insuficiente: {len(team_df)} filas, {team_df['TEAM_ABBREVIATION'].nunique()} equipos.")
        parsed_dates = pd.to_datetime(team_df["GAME_DATE"], errors="coerce")
        season_start = pd.Timestamp(f"{start_year}-07-01")
        season_end = pd.Timestamp(f"{start_year + 1}-06-30")
        outside = parsed_dates.isna() | (parsed_dates < season_start) | (parsed_dates > season_end)
        if outside.any():
            examples = team_df.loc[outside, "GAME_DATE"].astype(str).head(5).tolist()
            raise RuntimeError(
                f"ESPN devolvió {int(outside.sum())} filas fuera de la temporada {season} "
                f"(ventana {season_start.date()} a {season_end.date()}); ejemplos={examples}. "
                f"Se solicitó season={espn_year}."
            )
        team_df.to_csv(team_path, index=False)
    if not player_df.empty:
        team_counts = player_df.groupby(["GAME_ID", "PLAYER_ID"])["TEAM_ABBREVIATION"].nunique()
        ambiguous = set(team_counts.loc[team_counts.gt(1)].index)
        if ambiguous:
            player_df = player_df.loc[~player_df.set_index(["GAME_ID", "PLAYER_ID"]).index.isin(ambiguous)].copy()
        player_df = player_df.drop_duplicates(["GAME_ID", "PLAYER_ID"], keep="first")
        player_df = player_df.sort_values(["GAME_DATE", "TEAM_ABBREVIATION"])
        player_df.to_csv(player_path, index=False)
    if team_df.empty:
        raise RuntimeError("ESPN no produjo boxscores de equipos válidos.")

    manifest = {
        "season": season,
        "espn_season_year": espn_year,
        "source": "ESPN public Site API",
        "updated_at_utc": datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds"),
        "team_rows": int(len(team_df)), "player_rows": int(len(player_df)),
        "games": int(team_df["GAME_ID"].nunique()),
        "teams": int(team_df["TEAM_ABBREVIATION"].nunique()),
        "schedules_loaded": len(teams) - len(per_team_errors),
        "events_attempted": len(all_events), "summary_errors": len(summary_errors),
        "schedule_errors": per_team_errors[:20], "summary_error_samples": summary_errors[:20],
    }
    return team_df, player_df, manifest


def fetch_espn_schedule(day: str | datetime | Any, timeout: float = 5.0) -> pd.DataFrame:
    """Scoreboard público ESPN para una fecha (útil cuando falla ScoreboardV2/V3)."""
    date_text = day.isoformat() if hasattr(day, "isoformat") else str(day)
    date_key = re.sub(r"\D", "", date_text)[:8]
    payload = _get_json(f"{BASE}/scoreboard", params={"dates": date_key}, timeout=timeout)
    rows = []
    for event in payload.get("events", []) or []:
        home, away = _event_competitors(event)
        if home is None or away is None:
            continue
        ht, at = home.get("team", {}) or {}, away.get("team", {}) or {}
        home_abbr, away_abbr = _abbr(ht), _abbr(at)
        status = (event.get("status", {}) or {}).get("type", {}) or {}
        rows.append({
            "GAME_ID": str(event.get("id", "")),
            "HOME": NBA_TEAM_NAMES.get(home_abbr, ht.get("displayName") or ht.get("name") or ht.get("abbreviation")),
            "AWAY": NBA_TEAM_NAMES.get(away_abbr, at.get("displayName") or at.get("name") or at.get("abbreviation")),
            "STATUS": status.get("detail") or status.get("shortDetail") or status.get("state") or "Programado",
        })
    return pd.DataFrame(rows, columns=["GAME_ID", "HOME", "AWAY", "STATUS"])
