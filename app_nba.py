from __future__ import annotations

"""NBA EDGE — Streamlit app gratuita para proyecciones prepartido y análisis +EV.

Datos: NBA.com Stats mediante nba_api + reporte oficial de lesiones NBA en PDF.
No usa APIs comerciales, claves privadas ni cuotas descargadas de casas.

Ejecución local:
    pip install -r requirements_nba_ev.txt
    streamlit run app_nba.py

Google Colab:
    !pip install -r requirements_nba_ev.txt
    # Subir app_nba.py y requirements_nba_ev.txt al entorno
    !streamlit run app_nba.py --server.port 8501 --server.address 0.0.0.0 --server.headless true > /tmp/streamlit.log 2>&1 &
    !wget -q -O cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
    !chmod +x cloudflared
    !./cloudflared tunnel --url http://localhost:8501 --no-autoupdate

Notas metodológicas importantes:
- LeagueGameLog solo trae totales de partido. Se normaliza cada boxscore a 48 minutos
  para aproximar estadísticas reglamentarias y se modela OT como una capa separada.
- La normalización de OT por minutos de equipo es una aproximación, no el desglose real
  de cada acción de la prórroga. El backtest informa el error observado de esa solución.
- GTD se modela como 50% de probabilidad de ausencia; el usuario puede editar OUT/GTD.
- Las líneas y cuotas son introducidas por el usuario. No se inventan cuotas.
- El modelo no valida lesiones que el reporte no contenga y no garantiza rentabilidad.
"""

import html
import io
import json
import logging
import os
import math
import re
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from bs4 import BeautifulSoup
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from nba_api.stats.endpoints import leaguegamelog
from nba_api.stats.static import teams as nba_teams
from nba_data_provider import fetch_espn_schedule, fetch_espn_season_logs
from nba_injury_parser import parse_injury_report_text
from nba_advanced import (
    WeightedEnsemble, learn_ensemble_weights, fit_market_calibrators,
    calibrate_probability, calibrate_settlement_probabilities,
    fit_regulation_result_calibrator, calibrate_regulation_outcomes,
    sample_joint_residuals, simulation_summary, best_over_under_pick,
)
from nba_roster import (current_team_player_history, normalize_team_abbreviation,
                        normalize_player_name as normalize_roster_player_name,
                        classify_injury_status, absence_impact_profile, append_report_only_absences,
                        filter_injury_rows_for_team, points_from_boxscore_means,
                        build_matchup_status_rows, displayed_total_from_sides,
                        has_valid_visible_player_stats, half_point_line, format_recommended_total_line,
                        format_signed_half_line, format_matchup_handicap_lines,
                        apply_report_statuses_to_roster, build_player_prop_lines)
from nba_context import (
    DERIVED_CONTEXT_STATS, PLAYER_CONTEXT_STATS, VARIABILITY_STATS, TREND_STATS,
    add_boxscore_context_features, attach_player_rotation_context,
    add_advanced_rolling_features, add_venue_rolling_features, VENUE_STATS,
)


# =============================================================================
# CONFIGURACIÓN
# =============================================================================

APP_TITLE = "NBA EDGE | Predictive Analytics"
APP_DIR = Path(__file__).resolve().parent
CACHE_DIR = APP_DIR / "nba_data_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SEASON_TYPE = "Regular Season"
LEAGUE_ID = "00"
ROLLING_WINDOWS = (5, 10, 15)
N_SIMULATIONS_DEFAULT = 25_000
N_BACKTEST_SIMULATIONS = 3_000
KELLY_FRACTION = 0.25
MAX_BANKROLL_FRACTION = 0.02
MIN_BACKTEST_GAMES = 30
RANDOM_SEED = 20261214
PICKS_FILE = CACHE_DIR / "evaluated_picks.csv"
LOCAL_TZ = "America/Argentina/Buenos_Aires"

# Boxscore team-level. REB se mantiene directo, ya que puede incluir rebotes de equipo.
TARGETS = ["PTS", "REB", "OREB", "DREB", "AST", "FG3M", "TOV", "BLK", "FTM", "FGM", "PF"]
MODEL_TARGETS = TARGETS + ["PACE"]
ROLLING_STATS = TARGETS + ["FGA", "FTA"]
CATEGORICAL_FEATURES = ["TEAM_ABBREVIATION", "OPP_ABBREV"]
FEATURES: List[str] = []

STAT_LABELS = {
    "PTS": "Puntos", "REB": "Rebotes", "OREB": "Rebotes ofensivos",
    "DREB": "Rebotes defensivos", "AST": "Asistencias", "FG3M": "Triples anotados",
    "TOV": "Pérdidas", "BLK": "Tapones", "FTM": "Tiros libres anotados",
    "FGM": "Tiros de campo anotados", "FG2M": "Tiros de 2 anotados", "PF": "Faltas personales",
}
RETENTION = {
    # Porción del volumen del jugador ausente que se espera conservar con reemplazos.
    # El resto se descuenta de la proyección del equipo.
    "PTS": 0.55, "REB": 0.72, "OREB": 0.72, "DREB": 0.72,
    "AST": 0.58, "FG3M": 0.55, "TOV": 0.65, "BLK": 0.70,
    "FTM": 0.55, "FGM": 0.55, "PF": 0.80,
}

# Umbrales de RMSE para definir si el error histórico es suficientemente bajo.
# Son reglas iniciales conservadoras y visibles, no umbrales aprendidos ni garantía de edge.
MARKET_RMSE_LIMITS = {
    "Moneyline": 13.0, "Hándicap (línea 0)": 13.0, "Total puntos": 18.0,
    "Puntos por equipo": 10.0, "Rebotes": 11.0, "Asistencias": 6.0,
    "Triples": 4.8, "Pérdidas": 4.8, "Tapones": 2.8,
}

NBA_HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/125 Safari/537.36",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
    "Accept": "application/json, text/plain, */*",
    "Connection": "keep-alive",
}

WEB_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/125 Safari/537.36",
    "Accept": "text/html,application/pdf,application/xhtml+xml,*/*",
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("nba_edge_app")


# =============================================================================
# EQUIPOS, NOMBRES Y FECHAS
# =============================================================================

TEAM_LIST = nba_teams.get_teams()
TEAM_LOOKUP: Dict[str, dict] = {}
TEAM_BY_ABBR: Dict[str, dict] = {}
for _team in TEAM_LIST:
    TEAM_BY_ABBR[_team["abbreviation"].upper()] = _team
    for _name in (_team.get("full_name"), _team.get("nickname"), _team.get("abbreviation")):
        if _name:
            TEAM_LOOKUP[re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", str(_name)).encode("ascii", "ignore").decode().lower())] = _team


def normalize_name(value: Any) -> str:
    value = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]", "", value.lower())


def normalize_player_name(value: Any) -> str:
    """Compatibility wrapper over the shared roster/report name normalizer."""
    return normalize_roster_player_name(value)


def resolve_team(value: str) -> dict:
    key = normalize_name(value)
    if key in TEAM_LOOKUP:
        return TEAM_LOOKUP[key]
    matches = [v for k, v in TEAM_LOOKUP.items() if key and (key in k or k in key)]
    if matches:
        return matches[0]
    raise ValueError(f"No se reconoce el equipo: {value}")


def nba_season_for_day(day: date) -> str:
    start = day.year if day.month >= 7 else day.year - 1
    return f"{start}-{str(start + 1)[-2:]}"


def previous_season(season: str) -> str:
    start = int(season[:4]) - 1
    return f"{start}-{str(start + 1)[-2:]}"


def nba_default_date() -> date:
    # NBA schedule/report are keyed to Eastern Time, not the browser's timezone.
    return datetime.now(ZoneInfo("America/New_York")).date()


def parse_minutes(value: Any) -> float:
    """Admite MIN como número, '34', '34:12' o string con formato de duración."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip()
    if not text:
        return np.nan
    if ":" in text:
        bits = text.split(":")
        try:
            if len(bits) == 2:
                return float(bits[0]) + float(bits[1]) / 60.0
            if len(bits) == 3:
                return float(bits[0]) * 60 + float(bits[1]) + float(bits[2]) / 60.0
        except ValueError:
            return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def _season_cache_file(prefix: str, season: str) -> Path:
    return CACHE_DIR / f"{prefix}_{season.replace('-', '_')}.csv"


def _fresh(path: Path, hours: float) -> bool:
    return path.exists() and (time.time() - path.stat().st_mtime) < hours * 3600


# =============================================================================
# DESCARGA DE LOGS NBA.COM (EQUIPOS Y JUGADORES)
# =============================================================================


def _write_source_manifest(season: str, source: str, team_rows: int, player_rows: int = 0) -> None:
    """Persistencia ligera de procedencia para auditoría del origen de datos."""
    manifest_path = CACHE_DIR / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    except Exception:
        manifest = {}
    manifest[season] = {
        "source": source,
        "updated_at_utc": datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds"),
        "team_rows": int(team_rows), "player_rows": int(player_rows),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_log_cache(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists() or path.stat().st_size < 20:
        return None
    try:
        cached = pd.read_csv(path, dtype={"GAME_ID": str, "PLAYER_ID": str})
        return cached if not cached.empty else None
    except Exception as exc:
        LOGGER.warning("Caché CSV ilegible (%s): %s", path, exc)
        return None


def download_season_log(season: str, player_or_team: str = "T", force: bool = False) -> pd.DataFrame:
    """Carga primero el snapshot versionado; la red se consulta solo al refrescar o si falta.

    Orden: CSV del repositorio/caché -> NBA Stats con timeout corto -> ESPN público ->
    última copia válida. Así el arranque de Community Cloud no queda bloqueado 60 s.
    """
    kind = player_or_team.upper()
    prefix = "player_gamelog" if kind == "P" else "team_gamelog"
    path = _season_cache_file(prefix, season)
    bundled = _read_log_cache(path)
    if bundled is not None and not force:
        return bundled
    if bundled is None and not force:
        raise RuntimeError(
            f"No existe snapshot local para {season} ({kind}). Para evitar bloquear el arranque "
            "de Streamlit Cloud no se hacen descargas largas en cada visita. Ejecutá GitHub Actions > "
            "Update NBA data cache, o usá el botón 'Actualizar datos NBA' para disparar NBA.com y "
            "el fallback ESPN con timeout limitado."
        )

    last_error: Optional[Exception] = None
    try:
        from nba_api.stats.endpoints import leaguegamelog as _leaguegamelog
        timeout = float(os.getenv("NBA_API_TIMEOUT_SECONDS", "8"))
        endpoint = _leaguegamelog.LeagueGameLog(
            counter=0, direction="ASC", league_id=LEAGUE_ID,
            player_or_team_abbreviation=kind, season=season,
            season_type_all_star=SEASON_TYPE, sorter="DATE",
            timeout=timeout, headers=NBA_HEADERS,
        )
        data = endpoint.league_game_log.get_data_frame()
        if data is None or data.empty:
            raise RuntimeError(f"NBA.com devolvió 0 filas para {season} ({kind}).")
        if "GAME_ID" in data.columns:
            data["GAME_ID"] = data["GAME_ID"].astype(str).str.zfill(10)
        data.to_csv(path, index=False)
        # Si NBA Stats responde solo a uno de los logs, no se presume que el otro exista.
        _write_source_manifest(season, "NBA.com Stats", len(data) if kind == "T" else 0,
                               len(data) if kind == "P" else 0)
        return data
    except Exception as exc:
        last_error = exc
        LOGGER.warning("NBA.com Stats no disponible para %s (%s): %s", season, kind, exc)

    # ESPN se consulta solo si no hay snapshot utilizable o el usuario fuerza actualización.
    try:
        games_per_team = int(os.getenv("NBA_ESPN_GAMES_PER_TEAM", "20"))
        games_per_team = max(8, min(games_per_team, 30))
        team_data, player_data, manifest = fetch_espn_season_logs(
            season, CACHE_DIR, games_per_team=games_per_team,
            workers=int(os.getenv("NBA_ESPN_WORKERS", "10")),
            timeout=float(os.getenv("NBA_ESPN_TIMEOUT_SECONDS", "5")),
        )
        _write_source_manifest(season, "ESPN public Site API", len(team_data), len(player_data))
        selected = player_data if kind == "P" else team_data
        if selected is not None and not selected.empty:
            return selected
        raise RuntimeError("ESPN no produjo el tipo de historial solicitado.")
    except Exception as espn_error:
        LOGGER.warning("Fallback ESPN falló para %s (%s): %s", season, kind, espn_error)
        cached = _read_log_cache(path)
        if cached is not None:
            return cached
        raise RuntimeError(
            f"No fue posible obtener {season} ({kind}). NBA.com: {last_error}. ESPN: {espn_error}. "
            "Agregá los CSV pre-generados en /nba_data_cache o ejecutá el workflow Update NBA data."
        ) from espn_error


def download_history(day: date, force: bool = False) -> pd.DataFrame:
    current = nba_season_for_day(day)
    seasons = [previous_season(current), current]
    frames = []
    errors = []
    for season in seasons:
        try:
            frames.append(download_season_log(season, "T", force))
        except Exception as exc:
            errors.append(f"{season}: {exc}")
    if not frames:
        raise RuntimeError("No se pudo obtener ninguna temporada. " + " | ".join(errors))
    if errors:
        LOGGER.warning("Historial parcial de equipos; temporadas omitidas: %s", " | ".join(errors))
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=[c for c in ("GAME_ID", "TEAM_ABBREVIATION") if c in frames[0].columns], keep="last"
    )


def download_player_history(day: date, force: bool = False) -> pd.DataFrame:
    current = nba_season_for_day(day)
    seasons = [previous_season(current), current]
    frames = []
    errors = []
    for season in seasons:
        try:
            frames.append(download_season_log(season, "P", force))
        except Exception as exc:
            errors.append(f"{season}: {exc}")
    if not frames:
        raise RuntimeError("No se pudo obtener ningún historial de jugadores. " + " | ".join(errors))
    if errors:
        LOGGER.warning("Historial parcial de jugadores; temporadas omitidas: %s", " | ".join(errors))
    data = pd.concat(frames, ignore_index=True)
    if "GAME_ID" in data.columns:
        data["GAME_ID"] = data["GAME_ID"].astype(str).str.zfill(10)
    return data


# =============================================================================
# INGENIERÍA DE VARIABLES, AJUSTE A 48 MINUTOS Y DEFENSA PERMITIDA
# =============================================================================


def feature_columns() -> List[str]:
    cols = [
        "IS_HOME", "REST_DAYS", "B2B", "GAMES_PRIOR",
        "GAMES_LAST_7", "GAMES_LAST_14",
        "OPP_REST_DAYS", "OPP_B2B", "OPP_GAMES_PRIOR",
        "OPP_GAMES_LAST_7", "OPP_GAMES_LAST_14",
    ]
    rate_stats = ["PACE", "ORTG", "DRTG"]
    context_stats = DERIVED_CONTEXT_STATS + PLAYER_CONTEXT_STATS
    for window in ROLLING_WINDOWS:
        for stat in ROLLING_STATS + rate_stats + context_stats:
            cols.extend([f"OWN_{stat}_L{window}", f"OPP_OWN_{stat}_L{window}"])
        for stat in ROLLING_STATS:
            cols.extend([f"ALLOW_{stat}_L{window}", f"OPP_ALLOW_{stat}_L{window}"])
        for stat in VARIABILITY_STATS:
            cols.extend([f"OWN_{stat}_SD_L{window}", f"OPP_OWN_{stat}_SD_L{window}"])
        for stat in VENUE_STATS:
            cols.extend([f"OWN_{stat}_VENUE_L{window}", f"OPP_OWN_{stat}_VENUE_L{window}"])
            if stat != "PACE":
                cols.extend([f"ALLOW_{stat}_VENUE_L{window}", f"OPP_ALLOW_{stat}_VENUE_L{window}"])
    for stat in TREND_STATS:
        cols.extend([f"OWN_{stat}_TREND_5_15", f"OPP_OWN_{stat}_TREND_5_15"])
    return list(dict.fromkeys(cols))


FEATURES = feature_columns()


def build_team_game_rows(raw: pd.DataFrame, player_rows: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    required = {
        "GAME_ID", "GAME_DATE", "TEAM_ID", "TEAM_ABBREVIATION", "MATCHUP", "MIN",
        "FGA", "FTA", "FGM", "FG3M", "FTM", "OREB", "DREB", "REB", "AST", "BLK", "TOV", "PF", "PTS",
    }
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"LeagueGameLog no contiene columnas necesarias: {sorted(missing)}")

    df = raw.copy()
    df["GAME_ID"] = df["GAME_ID"].astype(str).str.zfill(10)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce").dt.normalize()
    df["TEAM_ABBREVIATION"] = df["TEAM_ABBREVIATION"].map(normalize_team_abbreviation)
    df["MIN_NUM"] = df["MIN"].map(parse_minutes)
    for col in TARGETS + ["FGA", "FTA"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["GAME_DATE", "GAME_ID", "MIN_NUM", "PTS", "TEAM_ABBREVIATION", "MATCHUP"])
    df = df.drop_duplicates(subset=["GAME_ID", "TEAM_ABBREVIATION"], keep="last")
    df["IS_HOME"] = df["MATCHUP"].astype(str).str.contains(r"\bvs\.", case=False, regex=True).astype(int)
    df["OPP_ABBREV"] = df["MATCHUP"].astype(str).str.split().str[-1].str.upper()

    opp_cols = ["GAME_ID", "TEAM_ABBREVIATION"] + TARGETS + ["FGA", "FTA", "MIN_NUM"]
    opponent = df[opp_cols].copy()
    rename = {"TEAM_ABBREVIATION": "OPP_ABBREV", "MIN_NUM": "OPP_MIN_NUM"}
    rename.update({c: f"OPP_{c}" for c in TARGETS + ["FGA", "FTA"]})
    opponent = opponent.rename(columns=rename)
    df = df.merge(opponent, on=["GAME_ID", "OPP_ABBREV"], how="inner", validate="one_to_one")

    # Los registros de equipo incluyen OT. Se aproxima el boxscore reglamentario
    # aplicando la fracción 240/minutos totales del equipo.
    df["REG_SCALE"] = (240.0 / df["MIN_NUM"].replace(0, np.nan)).clip(upper=1.0)
    for stat in TARGETS + ["FGA", "FTA"]:
        df[f"REG_{stat}"] = df[stat] * df["REG_SCALE"]
        df[f"OPP_REG_{stat}"] = df[f"OPP_{stat}"] * (240.0 / df["OPP_MIN_NUM"].replace(0, np.nan)).clip(upper=1.0)

    poss = df["FGA"] + 0.44 * df["FTA"] - df["OREB"] + df["TOV"]
    opp_poss = df["OPP_FGA"] + 0.44 * df["OPP_FTA"] - df["OPP_OREB"] + df["OPP_TOV"]
    df["TEAM_POSS_REG"] = poss * df["REG_SCALE"]
    df["OPP_POSS_REG"] = opp_poss * (240.0 / df["OPP_MIN_NUM"].replace(0, np.nan)).clip(upper=1.0)
    df["PACE"] = ((df["TEAM_POSS_REG"] + df["OPP_POSS_REG"]) / 2.0)
    df["ORTG"] = 100.0 * df["REG_PTS"] / df["TEAM_POSS_REG"].replace(0, np.nan)
    df["DRTG"] = 100.0 * df["OPP_REG_PTS"] / df["TEAM_POSS_REG"].replace(0, np.nan)

    df = df.sort_values(["TEAM_ABBREVIATION", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    team_groups = df.groupby("TEAM_ABBREVIATION", sort=False)
    prev_date = team_groups["GAME_DATE"].shift(1)
    rest = (df["GAME_DATE"] - prev_date).dt.days
    df["REST_DAYS"] = rest.fillna(3).clip(lower=0, upper=7).astype(float)
    df["B2B"] = (df["REST_DAYS"] <= 1).astype(int)
    df["GAMES_PRIOR"] = team_groups.cumcount().astype(float)

    for stat in ROLLING_STATS:
        source = f"REG_{stat}"
        grp = df.groupby("TEAM_ABBREVIATION", sort=False)[source]
        for window in ROLLING_WINDOWS:
            df[f"OWN_{stat}_L{window}"] = grp.transform(
                lambda s, w=window: s.shift(1).rolling(w, min_periods=1).mean()
            )
        allowed = f"OPP_REG_{stat}"
        grp_allowed = df.groupby("TEAM_ABBREVIATION", sort=False)[allowed]
        for window in ROLLING_WINDOWS:
            df[f"ALLOW_{stat}_L{window}"] = grp_allowed.transform(
                lambda s, w=window: s.shift(1).rolling(w, min_periods=1).mean()
            )

    for stat in ("PACE", "ORTG", "DRTG"):
        grp = df.groupby("TEAM_ABBREVIATION", sort=False)[stat]
        for window in ROLLING_WINDOWS:
            df[f"OWN_{stat}_L{window}"] = grp.transform(
                lambda s, w=window: s.shift(1).rolling(w, min_periods=1).mean()
            )

    # Contexto derivado de oportunidades/eficiencia y de la rotación individual.
    # Las métricas de jugadores solo se conservan cuando sus boxscores coinciden
    # razonablemente con los totales oficiales del equipo.
    df = add_boxscore_context_features(df)
    df = attach_player_rotation_context(df, player_rows)
    df = add_advanced_rolling_features(df, ROLLING_WINDOWS)
    df = add_venue_rolling_features(df, ROLLING_WINDOWS)

    rolling_columns = [c for c in df.columns if c.startswith("OWN_") or c.startswith("ALLOW_")] + [
        "REST_DAYS", "B2B", "GAMES_PRIOR", "GAMES_LAST_7", "GAMES_LAST_14"
    ]
    opp_features = df[["GAME_ID", "TEAM_ABBREVIATION"] + rolling_columns].copy()
    opp_rename = {"TEAM_ABBREVIATION": "OPP_ABBREV"}
    opp_rename.update({c: f"OPP_{c}" for c in rolling_columns})
    opp_features = opp_features.rename(columns=opp_rename)
    df = df.merge(opp_features, on=["GAME_ID", "OPP_ABBREV"], how="inner", validate="one_to_one")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=TARGETS + ["GAME_DATE", "TEAM_ABBREVIATION", "OPP_ABBREV", "REG_PTS"])
    return df.sort_values(["GAME_DATE", "GAME_ID", "IS_HOME"], ascending=[True, True, False]).reset_index(drop=True)


def team_snapshot(rows: pd.DataFrame, team_abbr: str, day: date, is_home: int) -> Dict[str, float]:
    hist = rows.loc[(rows["TEAM_ABBREVIATION"] == team_abbr) & (rows["GAME_DATE"].dt.date < day)].sort_values(
        ["GAME_DATE", "GAME_ID"]
    )
    if hist.empty:
        raise ValueError(f"No hay historial anterior suficiente para {team_abbr}.")
    snap: Dict[str, float] = {}
    for window in ROLLING_WINDOWS:
        recent = hist.tail(window)
        for stat in ROLLING_STATS:
            snap[f"OWN_{stat}_L{window}"] = float(recent[f"REG_{stat}"].mean())
            snap[f"ALLOW_{stat}_L{window}"] = float(recent[f"OPP_REG_{stat}"].mean())
        for stat in ("PACE", "ORTG", "DRTG"):
            snap[f"OWN_{stat}_L{window}"] = float(recent[stat].mean())
        for stat in DERIVED_CONTEXT_STATS + PLAYER_CONTEXT_STATS:
            snap[f"OWN_{stat}_L{window}"] = (
                float(recent[stat].mean()) if stat in recent and recent[stat].notna().any() else np.nan
            )
        for stat in VARIABILITY_STATS:
            source = f"REG_{stat}" if stat != "PACE" else "PACE"
            values = pd.to_numeric(recent[source], errors="coerce").dropna()
            snap[f"OWN_{stat}_SD_L{window}"] = (
                float(values.std(ddof=0)) if len(values) >= 3 else np.nan
            )
    venue_hist = hist.loc[pd.to_numeric(hist["IS_HOME"], errors="coerce").eq(int(is_home))]
    for window in ROLLING_WINDOWS:
        venue_recent = venue_hist.tail(window)
        for stat in VENUE_STATS:
            source = "PACE" if stat == "PACE" else f"REG_{stat}"
            values = pd.to_numeric(venue_recent[source], errors="coerce").dropna()
            snap[f"OWN_{stat}_VENUE_L{window}"] = float(values.mean()) if len(values) >= 2 else np.nan
            if stat != "PACE":
                allowed = pd.to_numeric(venue_recent[f"OPP_REG_{stat}"], errors="coerce").dropna()
                snap[f"ALLOW_{stat}_VENUE_L{window}"] = float(allowed.mean()) if len(allowed) >= 2 else np.nan
    for stat in TREND_STATS:
        short = pd.to_numeric(hist.tail(5)[f"REG_{stat}"], errors="coerce").mean()
        long = pd.to_numeric(hist.tail(15)[f"REG_{stat}"], errors="coerce").mean()
        snap[f"OWN_{stat}_TREND_5_15"] = float(short - long) if np.isfinite(short) and np.isfinite(long) else np.nan
    rest = min(7, max(0, (pd.Timestamp(day) - hist["GAME_DATE"].max()).days))
    snap["REST_DAYS"] = float(rest)
    snap["B2B"] = int(rest <= 1)
    snap["GAMES_PRIOR"] = float(len(hist))
    snap["GAMES_LAST_7"] = float((hist["GAME_DATE"] > pd.Timestamp(day) - pd.Timedelta(days=7)).sum())
    snap["GAMES_LAST_14"] = float((hist["GAME_DATE"] > pd.Timestamp(day) - pd.Timedelta(days=14)).sum())
    return snap


def build_future_features(home: dict, away: dict, rows: pd.DataFrame, day: date) -> pd.DataFrame:
    hs = team_snapshot(rows, home["abbreviation"], day, is_home=1)
    aws = team_snapshot(rows, away["abbreviation"], day, is_home=0)
    home_row: Dict[str, Any] = {"TEAM_ABBREVIATION": home["abbreviation"], "OPP_ABBREV": away["abbreviation"], "IS_HOME": 1}
    home_row.update(hs)
    home_row.update({f"OPP_{k}": v for k, v in aws.items()})
    away_row: Dict[str, Any] = {"TEAM_ABBREVIATION": away["abbreviation"], "OPP_ABBREV": home["abbreviation"], "IS_HOME": 0}
    away_row.update(aws)
    away_row.update({f"OPP_{k}": v for k, v in hs.items()})
    return pd.DataFrame([home_row, away_row])[FEATURES + CATEGORICAL_FEATURES]


# =============================================================================
# PLAYER LOGS E INJURY REPORT OF NBA.COM
# =============================================================================


def prepare_player_history(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    required = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "GAME_DATE", "MIN"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"PlayerGameLog/LeagueGameLog no contiene: {missing}")
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce").dt.normalize()
    df["MIN_NUM"] = df["MIN"].map(parse_minutes)
    df["TEAM_ABBREVIATION"] = df["TEAM_ABBREVIATION"].map(normalize_team_abbreviation)
    for col in ["PTS", "REB", "AST", "FG3M", "TOV", "BLK", "FGM", "FGA", "FTA", "OREB", "DREB", "FTM"]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df.dropna(subset=["GAME_DATE", "MIN_NUM", "PLAYER_NAME"])


def team_player_table(player_rows: pd.DataFrame, team_abbr: str, day: date,
                      report: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Build the current-team rotation and preserve every full-name OUT/GTD report row."""
    empty_cols = [
        "PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "MIN", "PTS", "REB", "AST",
        "FG3M", "TOV", "BLK", "USAGE_PROXY", "GP_LAST10", "PLAY_RATE_LAST10",
        "Status", "HAS_HISTORY", "Motivo",
    ]
    team_code = normalize_team_abbreviation(team_abbr)
    eligible, active_ids, team_history = current_team_player_history(player_rows, team_code, day)

    report_absence_names = set()
    if report is not None and not report.empty and {"TEAM_ABBREVIATION", "PLAYER_NAME", "Status"}.issubset(report.columns):
        report_team = report.loc[
            report["TEAM_ABBREVIATION"].map(normalize_team_abbreviation).eq(team_code)
        ]
        report_absence_names = {
            normalize_player_name(row["PLAYER_NAME"])
            for _, row in report_team.iterrows()
            if classify_injury_status(row.get("Status")) in {"OUT", "GTD"}
        }

    out = []
    if not team_history.empty:
        cache_as_of = pd.Timestamp(team_history["GAME_DATE"].max())
        age_days = max(0, (pd.Timestamp(day) - cache_as_of).days)
        if age_days > 45:
            st.caption(
                f"Historial de {team_code}: último partido disponible {cache_as_of.date()} "
                f"({age_days} días antes de la fecha seleccionada). Revisá la fecha de actualización de caché."
            )
    grouped_players = (
        {str(pid): group for pid, group in team_history.sort_values("GAME_DATE").groupby("PLAYER_ID")}
        if not team_history.empty else {}
    )
    if not team_history.empty and "GAME_ID" in team_history.columns:
        recent_team_games = (
            team_history[["GAME_ID", "GAME_DATE"]].drop_duplicates()
            .sort_values(["GAME_DATE", "GAME_ID"]).tail(10)["GAME_ID"].astype(str).tolist()
        )
    else:
        recent_team_games = []
    team_game_count = max(1, len(recent_team_games))
    for player_id in active_ids:
        group = grouped_players.get(str(player_id))
        if group is None or group.empty:
            continue
        if recent_team_games and "GAME_ID" in group.columns:
            recent = group.loc[group["GAME_ID"].astype(str).isin(recent_team_games)].copy()
            gp_last10 = int(recent["GAME_ID"].astype(str).nunique())
            minutes = float(recent["MIN_NUM"].sum() / team_game_count) if not recent.empty else 0.0
            averages = {
                stat: float(recent[stat].sum() / team_game_count) if not recent.empty else 0.0
                for stat in [
                    "PTS", "REB", "AST", "FG3M", "TOV", "BLK", "FGM", "FGA",
                    "FTA", "OREB", "DREB", "FTM",
                ]
            }
        else:
            recent = group.tail(10)
            gp_last10 = int(len(recent))
            minutes = float(recent["MIN_NUM"].mean())
            averages = {
                stat: float(recent[stat].mean())
                for stat in [
                    "PTS", "REB", "AST", "FG3M", "TOV", "BLK", "FGM", "FGA",
                    "FTA", "OREB", "DREB", "FTM",
                ]
            }
        if recent.empty:
            recent = group.tail(1)
        play_rate = float(gp_last10 / team_game_count) if recent_team_games else 1.0
        player_name = str(recent.iloc[-1]["PLAYER_NAME"])
        reported_absent = normalize_player_name(player_name) in report_absence_names
        valid_stats = minutes >= 3.0 and has_valid_visible_player_stats({"MIN": minutes, **averages})
        if not valid_stats and not reported_absent:
            continue
        usage_proxy = (
            (averages["FGA"] + 0.44 * averages["FTA"] + averages["TOV"])
            / max(minutes, 1.0) * 36.0
        )
        out.append({
            "PLAYER_ID": str(player_id), "PLAYER_NAME": player_name,
            "TEAM_ABBREVIATION": team_code, "MIN": minutes, **averages,
            "USAGE_PROXY": float(usage_proxy), "GP_LAST10": gp_last10,
            "PLAY_RATE_LAST10": play_rate, "Status": "Activo",
            "HAS_HISTORY": True, "Motivo": "",
        })

    table = pd.DataFrame(out, columns=empty_cols)
    if not table.empty:
        table = table.sort_values(["MIN", "USAGE_PROXY"], ascending=False)
        regular = table.head(22)
        reported = table.loc[table["PLAYER_NAME"].map(normalize_player_name).isin(report_absence_names)]
        table = pd.concat([regular, reported], ignore_index=True).drop_duplicates("PLAYER_ID", keep="first")

    # Apply statuses to rows already backed by team-specific logs, then append
    # full-name official OUT/GTD entries without logs as explicitly unverified data.
    if report is not None and not report.empty:
        table = apply_report_statuses_to_roster(table, report, team_code)
        table = append_report_only_absences(table, report, team_code)
    if table.empty:
        return pd.DataFrame(columns=empty_cols)
    table["TEAM_ABBREVIATION"] = table["TEAM_ABBREVIATION"].map(normalize_team_abbreviation)
    return table.reset_index(drop=True)

def _team_aliases() -> List[Tuple[str, str]]:
    aliases: List[Tuple[str, str]] = []
    for abbr, team in TEAM_BY_ABBR.items():
        aliases.append((team["full_name"], abbr))
        aliases.append((team["nickname"], abbr))
    aliases.extend([
        ("LA Clippers", "LAC"), ("LA Lakers", "LAL"), ("Los Angeles Clippers", "LAC"),
        ("Los Angeles Lakers", "LAL"), ("New York Knicks", "NYK"), ("Golden State Warriors", "GSW"),
    ])
    # unique, longer aliases first
    return sorted(set(aliases), key=lambda x: len(x[0]), reverse=True)


TEAM_ALIASES = _team_aliases()


def _match_team_prefix_or_substring(line: str) -> Tuple[Optional[str], str]:
    for name, abbr in TEAM_ALIASES:
        pattern = re.compile(re.escape(name), re.I)
        found = pattern.search(line)
        if found:
            rest = (line[:found.start()] + " " + line[found.end():]).strip()
            return abbr, re.sub(r"\s+", " ", rest).strip()
    return None, line


def fetch_official_injury_report(day: date) -> Tuple[pd.DataFrame, str, str]:
    """Busca el PDF NBA más reciente publicado para la fecha NBA seleccionada."""
    url = "https://www.nba.com/players/injury-report"
    try:
        response = requests.get(url, headers=WEB_HEADERS, timeout=7)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        pattern = re.compile(r"Injury-Report_(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})(AM|PM)\.pdf", re.I)
        candidates = []
        for a in soup.find_all("a", href=True):
            href = a["href"]
            m = pattern.search(href)
            if not m or m.group(1) != day.strftime("%Y-%m-%d"):
                continue
            hour = int(m.group(2)) % 12 + (12 if m.group(4).upper() == "PM" else 0)
            minute = int(m.group(3))
            candidates.append((hour * 60 + minute, href))
        if not candidates:
            stale = CACHE_DIR / f"injuries_{day.isoformat()}.csv"
            if stale.exists():
                old = pd.read_csv(stale)
                age_h = (time.time() - stale.stat().st_mtime) / 3600
                return old, "", f"Fallback: reporte NBA guardado hace {age_h:.1f} h; no se encontró una actualización para {day} (fecha NBA ET)."
            return pd.DataFrame(columns=["TEAM_ABBREVIATION", "PLAYER_NAME", "Status"]), "", f"Sin PDF oficial para {day} (fecha NBA ET). Usá el editor manual."
        _, pdf_url = max(candidates, key=lambda x: x[0])
        if pdf_url.startswith("/"):
            pdf_url = "https://www.nba.com" + pdf_url
        if pdf_url.startswith("//"):
            pdf_url = "https:" + pdf_url
        pdf_response = requests.get(pdf_url, headers=WEB_HEADERS, timeout=9)
        pdf_response.raise_for_status()
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(pdf_response.content))
        extracted_texts = []
        for page in reader.pages:
            # NBA cambió a un PDF tabular con columnas Team / Player / Current Status.
            # El modo layout conserva mejor la relación entre celdas; también probamos
            # el extractor clásico por compatibilidad con ediciones anteriores.
            try:
                layout_text = page.extract_text(extraction_mode="layout") or ""
            except (TypeError, ValueError):
                layout_text = ""
            plain_text = page.extract_text() or ""
            if layout_text:
                extracted_texts.append(layout_text)
            if plain_text and plain_text != layout_text:
                extracted_texts.append(plain_text)
        statuses = []
        for extracted in extracted_texts:
            statuses.extend(parse_injury_report_text(extracted, TEAM_ALIASES))
        result = pd.DataFrame(statuses)
        if not result.empty:
            result = result.drop_duplicates(
                subset=["TEAM_ABBREVIATION", "PLAYER_NAME"], keep="last"
            )
        stamp = re.search(pattern, pdf_url)
        report_time = f"{stamp.group(2)}:{stamp.group(3)} {stamp.group(4)} ET" if stamp else "hora no identificada"
        if result.empty:
            raise ValueError("El PDF se descargó, pero no se pudieron extraer filas de jugadores; posible cambio de formato.")
        result.to_csv(CACHE_DIR / f"injuries_{day.isoformat()}.csv", index=False)
        fetched = datetime.now(ZoneInfo("UTC")).astimezone(ZoneInfo(LOCAL_TZ)).strftime("%d/%m/%Y %H:%M")
        return result, pdf_url, f"Reporte NBA ET {report_time} · consultado {fetched} ART · {len(result)} registros."
    except Exception as exc:
        stale = CACHE_DIR / f"injuries_{day.isoformat()}.csv"
        if stale.exists():
            old = pd.read_csv(stale)
            age_h = (time.time() - stale.stat().st_mtime) / 3600
            return old, "", f"Fallback por error de lectura ({exc}); usando reporte guardado hace {age_h:.1f} h. Verificá manualmente."
        failed_pdf_url = locals().get("pdf_url", "")
        return (
            pd.DataFrame(columns=["TEAM_ABBREVIATION", "PLAYER_NAME", "Status"]),
            failed_pdf_url,
            f"Reporte NBA no disponible/ilegible: {exc}. "
            "Se conserva el enlace al PDF para revisión y podés marcar OUT/GTD manualmente."
        )


def apply_report_defaults(player_table: pd.DataFrame, report: pd.DataFrame, team_abbr: str) -> pd.DataFrame:
    return apply_report_statuses_to_roster(player_table, report, team_abbr)


def make_regression_pipeline(model_kind: str = "hist") -> Pipeline:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if model_kind == "ridge":
        numeric_steps.append(("scale", StandardScaler()))
    numeric = Pipeline(numeric_steps)
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    pre = ColumnTransformer(
        [("numeric", numeric, FEATURES), ("categorical", categorical, CATEGORICAL_FEATURES)],
        remainder="drop", sparse_threshold=0.0,
    )
    if model_kind == "hist":
        model = HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=0.045, max_iter=140,
            max_leaf_nodes=15, min_samples_leaf=25, l2_regularization=8.0,
            early_stopping=False, random_state=RANDOM_SEED,
        )
    elif model_kind == "extra_trees":
        model = ExtraTreesRegressor(
            n_estimators=120, max_depth=12, min_samples_leaf=4,
            max_features=0.85, n_jobs=-1, random_state=RANDOM_SEED,
        )
    elif model_kind == "ridge":
        model = Ridge(alpha=35.0)
    else:
        raise ValueError(f"Tipo de modelo desconocido: {model_kind}")
    return Pipeline([("preprocess", pre), ("model", model)])


ENSEMBLE_MODEL_SPECS = (
    ("hist", "HistGradient Boosting"),
    ("extra_trees", "Extra Trees"),
    ("ridge", "Ridge"),
)


def fit_weighted_ensemble(
    x_train: pd.DataFrame, y_train: pd.Series,
    x_calibration: Optional[pd.DataFrame] = None,
    y_calibration: Optional[pd.Series] = None,
    fixed_weights: Optional[np.ndarray] = None,
    fixed_validation_mae: Optional[Dict[str, float]] = None,
    sample_weight: Optional[np.ndarray] = None,
) -> WeightedEnsemble:
    """Entrena tres familias y aprende pesos solo con el bloque de calibración."""
    estimators = []
    validation_predictions = {}
    names = []
    validation_mae: Dict[str, float] = dict(fixed_validation_mae or {})
    for kind, label in ENSEMBLE_MODEL_SPECS:
        estimator = make_regression_pipeline(kind)
        fit_kwargs = {}
        if sample_weight is not None:
            weights_array = np.asarray(sample_weight, dtype=float).reshape(-1)
            if len(weights_array) != len(x_train) or not np.isfinite(weights_array).all():
                raise ValueError("Los pesos temporales no coinciden con las filas de entrenamiento.")
            fit_kwargs["model__sample_weight"] = weights_array
        estimator.fit(x_train, y_train.astype(float), **fit_kwargs)
        estimators.append(estimator)
        names.append(label)
        if fixed_weights is None:
            if x_calibration is None or y_calibration is None:
                raise ValueError("Falta el bloque temporal para ponderar los modelos.")
            validation_predictions[label] = estimator.predict(x_calibration)
    if fixed_weights is None:
        target_values = y_calibration.astype(float).to_numpy()
        validation_mae = {
            name: float(mean_absolute_error(target_values, validation_predictions[name]))
            for name in names
        }
        learned_names, weights = learn_ensemble_weights(
            validation_predictions, target_values, equal_shrinkage=0.30
        )
        if learned_names != names:
            raise RuntimeError("El orden de los modelos cambió durante la ponderación del ensemble.")
    else:
        weights = np.asarray(fixed_weights, dtype=float)
    return WeightedEnsemble(
        estimators=estimators, weights=weights, names=names,
        validation_mae=validation_mae,
    )


@dataclass
class ResidualBundle:
    independent: np.ndarray
    pace_shock: np.ndarray
    beta: np.ndarray
    columns: List[str]


@dataclass
class NBAEngine:
    models: Dict[str, Any]
    residuals: ResidualBundle
    overtime_pool: np.ndarray
    calibrator: Dict[str, LogisticRegression]
    backtest: pd.DataFrame
    backtest_games: int
    train_rows: pd.DataFrame
    prediction_day: date
    probability_shrink_keys: set[str] = field(default_factory=set)
    regulation_result_calibrator: Dict[str, Any] = field(default_factory=dict)


def _pair_rows(rows: pd.DataFrame) -> pd.DataFrame:
    home = rows.loc[rows["IS_HOME"] == 1].set_index("GAME_ID")
    away = rows.loc[rows["IS_HOME"] == 0].set_index("GAME_ID")
    return home.join(away, how="inner", lsuffix="_HOME", rsuffix="_AWAY").reset_index()


def _build_residual_bundle(cal: pd.DataFrame) -> ResidualBundle:
    paired = _pair_rows(cal)
    if len(paired) < 25:
        raise ValueError(f"Calibración insuficiente: solo {len(paired)} partidos emparejados.")
    cols: List[str] = []
    values = []
    for stat in MODEL_TARGETS:
        target = f"REG_{stat}" if stat != "PACE" else "PACE"
        for side in ("HOME", "AWAY"):
            col = f"ERR_{side}_{stat}"
            actual_col = f"{target}_{side}"
            pred_col = f"PRED_{stat}_{side}"
            if actual_col not in paired.columns or pred_col not in paired.columns:
                raise ValueError(f"Falta columna de calibración {actual_col}/{pred_col}.")
            values.append((paired[actual_col].to_numpy(float) - paired[pred_col].to_numpy(float)))
            cols.append(col)
    matrix = np.column_stack(values)
    pace_home_idx = cols.index("ERR_HOME_PACE")
    pace_away_idx = cols.index("ERR_AWAY_PACE")
    pace_shock = np.nanmean(matrix[:, [pace_home_idx, pace_away_idx]], axis=1)
    pace_shock = np.nan_to_num(pace_shock, nan=0.0)
    var = float(np.var(pace_shock))
    if var < 1e-8:
        beta = np.zeros(matrix.shape[1])
    else:
        beta = np.array([np.cov(matrix[:, j], pace_shock, ddof=0)[0, 1] / var for j in range(matrix.shape[1])])
    independent = matrix - np.outer(pace_shock, beta)
    independent = np.nan_to_num(independent, nan=0.0, posinf=0.0, neginf=0.0)
    return ResidualBundle(independent=independent, pace_shock=pace_shock, beta=beta, columns=cols)


def _build_overtime_pool(cal_rows: pd.DataFrame) -> np.ndarray:
    """Estimación por periodo de 5 min a partir de partidos cuyo MIN supera 240."""
    paired = _pair_rows(cal_rows)
    ot_rows = []
    for _, game in paired.iterrows():
        mins_h = float(game.get("MIN_NUM_HOME", 240))
        mins_a = float(game.get("MIN_NUM_AWAY", 240))
        n_ot = int(max(0, round((max(mins_h, mins_a) - 240.0) / 25.0)))
        if n_ot <= 0:
            continue
        row = []
        for side in ("HOME", "AWAY"):
            for stat in TARGETS:
                full_value = float(game.get(f"{stat}_{side}", 0.0))
                reg_value = float(game.get(f"REG_{stat}_{side}", full_value))
                row.append(max(0.0, (full_value - reg_value) / n_ot))
        ot_rows.append(row)
    if not ot_rows:
        return np.empty((0, len(TARGETS) * 2), dtype=float)
    return np.nan_to_num(np.asarray(ot_rows, dtype=float), nan=0.0)


def _predict_split(models: Dict[str, Pipeline], frame: pd.DataFrame) -> pd.DataFrame:
    result = frame[["GAME_ID", "IS_HOME", "PTS", "REB", "AST", "FG3M", "TOV", "BLK", "MIN_NUM"]].copy()
    for stat in MODEL_TARGETS:
        target = frame[FEATURES + CATEGORICAL_FEATURES]
        result[f"PRED_{stat}"] = models[stat].predict(target)
    return result


def _points_from_boxscore(stats: Dict[str, np.ndarray]) -> np.ndarray:
    """Puntos coherentes con los tiros anotados: 2*FGM + FG3M + FTM."""
    stats["FGM"] = np.maximum(stats["FGM"], stats["FG3M"])
    return 2.0 * stats["FGM"] + stats["FG3M"] + stats["FTM"]


def _sample_regulation(
    pred_home: Dict[str, float], pred_away: Dict[str, float], bundle: ResidualBundle,
    n: int, rng: np.random.Generator,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    m = len(bundle.independent)
    residual_matrix = sample_joint_residuals(
        bundle.independent, bundle.pace_shock, bundle.beta, n, rng
    )
    home: Dict[str, np.ndarray] = {}
    away: Dict[str, np.ndarray] = {}
    for stat in TARGETS:
        if stat == "PTS":
            continue  # PTS se reconstruye desde FGM, FG3M y FTM.
        hcol = bundle.columns.index(f"ERR_HOME_{stat}")
        acol = bundle.columns.index(f"ERR_AWAY_{stat}")
        hdraw = np.rint(np.maximum(0.0, pred_home[stat] + residual_matrix[:, hcol])).astype(int)
        adraw = np.rint(np.maximum(0.0, pred_away[stat] + residual_matrix[:, acol])).astype(int)
        home[stat] = hdraw
        away[stat] = adraw
    home["PTS"] = _points_from_boxscore(home)
    away["PTS"] = _points_from_boxscore(away)
    return home, away


def _injury_effects(
    team_stats: Dict[str, np.ndarray], injury_table: Optional[pd.DataFrame], n: int,
    rng: np.random.Generator,
) -> list[dict]:
    """Apply OUT/GTD loss after replacement, scaled by the player's actual rotation load."""
    if injury_table is None or injury_table.empty:
        return []
    impact_rows = []
    for _, player in injury_table.iterrows():
        status = classify_injury_status(player.get("Status", "Activo")) or "Activo"
        if status not in ("OUT", "GTD"):
            continue
        profile = absence_impact_profile(player)
        absence_probability = 1.0 if status == "OUT" else 0.50
        absent = np.ones(n, dtype=bool) if status == "OUT" else (rng.random(n) < 0.50)
        impact_weight = float(profile["weight"])
        for stat, retention in RETENTION.items():
            if stat not in team_stats or impact_weight <= 0:
                continue
            try:
                contribution = float(player.get(stat, 0.0) or 0.0)
            except (TypeError, ValueError):
                contribution = 0.0
            if not np.isfinite(contribution) or contribution <= 0:
                continue
            # RETENTION is the share expected to be absorbed by available teammates.
            # The tier weight keeps marginal/low-minute absences near-neutral.
            loss = contribution * (1.0 - retention) * impact_weight
            team_stats[stat][absent] = np.maximum(0, team_stats[stat][absent] - loss)
        team_stats["FGM"] = np.maximum(team_stats["FGM"], team_stats["FG3M"])
        try:
            player_points = max(0.0, float(player.get("PTS", 0.0) or 0.0))
        except (TypeError, ValueError):
            player_points = 0.0
        impact_rows.append({
            "Jugador": str(player.get("PLAYER_NAME", "Jugador sin nombre")),
            "Estado": status,
            "Impacto": profile["tier"],
            "Peso": impact_weight,
            "Minutos": float(player.get("MIN", 0.0) or 0.0),
            "PTS promedio": player_points,
            "Ajuste esperado PTS": player_points * (1.0 - RETENTION["PTS"]) * impact_weight * absence_probability,
            "Motivo": str(player.get("Motivo", "") or ""),
        })
    return impact_rows


def _simulate_overtime(
    home: Dict[str, np.ndarray], away: Dict[str, np.ndarray], pred_home: Dict[str, float],
    pred_away: Dict[str, float], overtime_pool: np.ndarray, rng: np.random.Generator,
) -> float:
    n = len(home["PTS"])
    reg_ties = home["PTS"] == away["PTS"]
    initial_ot_probability = float(np.mean(reg_ties))
    tie_idx = np.flatnonzero(reg_ties)
    if len(tie_idx) == 0:
        return initial_ot_probability

    for _period in range(10):
        if len(tie_idx) == 0:
            break
        if len(overtime_pool):
            sampled = overtime_pool[rng.integers(0, len(overtime_pool), size=len(tie_idx))]
            cursor = 0
            for stat in TARGETS:
                if stat == "PTS":
                    cursor += 2  # Se omite el residual de puntos: se deriva del boxscore.
                    continue
                h_add = np.rint(np.maximum(0, sampled[:, cursor])).astype(int)
                cursor += 1
                a_add = np.rint(np.maximum(0, sampled[:, cursor])).astype(int)
                cursor += 1
                home[stat][tie_idx] += h_add
                away[stat][tie_idx] += a_add
        else:
            # Fallback explícito si aún no hay OT en la muestra de calibración.
            for stat in TARGETS:
                if stat == "PTS":
                    continue
                h_rate = max(0.05, float(pred_home[stat]) / 48.0 * 5.0)
                a_rate = max(0.05, float(pred_away[stat]) / 48.0 * 5.0)
                home[stat][tie_idx] += rng.poisson(h_rate, size=len(tie_idx))
                away[stat][tie_idx] += rng.poisson(a_rate, size=len(tie_idx))
        home["PTS"] = _points_from_boxscore(home)
        away["PTS"] = _points_from_boxscore(away)
        tie_idx = np.flatnonzero(home["PTS"] == away["PTS"])

    # Desempate de seguridad prácticamente nunca usado; evita empate final imposible.
    if len(tie_idx):
        home_wins = rng.random(len(tie_idx)) < 0.5
        # Desempate de seguridad como tiro libre anotado para conservar score/boxscore.
        home["FTM"][tie_idx[home_wins]] += 1
        away["FTM"][tie_idx[~home_wins]] += 1
        home["PTS"] = _points_from_boxscore(home)
        away["PTS"] = _points_from_boxscore(away)
    return initial_ot_probability


def simulate_joint(
    pred_home: Dict[str, float], pred_away: Dict[str, float], bundle: ResidualBundle,
    overtime_pool: np.ndarray, n: int = N_SIMULATIONS_DEFAULT, seed: int = RANDOM_SEED,
    injury_home: Optional[pd.DataFrame] = None, injury_away: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    home, away = _sample_regulation(pred_home, pred_away, bundle, n, rng)
    # OUT y GTD alteran la distribución reglamentaria antes de determinar si hay OT.
    home_injury_impacts = _injury_effects(home, injury_home, n, rng)
    away_injury_impacts = _injury_effects(away, injury_away, n, rng)
    # Lesiones pueden ajustar variables; el marcador siempre se deriva del boxscore.
    home["PTS"] = _points_from_boxscore(home)
    away["PTS"] = _points_from_boxscore(away)
    # Guardar el resultado al final de los 48 minutos, antes de cualquier prórroga.
    regulation_margin = home["PTS"].astype(float) - away["PTS"].astype(float)
    regulation_home_win_probability = float(np.mean(regulation_margin > 0))
    regulation_draw_probability = float(np.mean(regulation_margin == 0))
    regulation_away_win_probability = float(np.mean(regulation_margin < 0))
    ot_probability = _simulate_overtime(home, away, pred_home, pred_away, overtime_pool, rng)
    home["FG2M"] = np.maximum(0, home["FGM"] - home["FG3M"])
    away["FG2M"] = np.maximum(0, away["FGM"] - away["FG3M"])
    total = {s: home[s] + away[s] for s in list(TARGETS) + ["FG2M"]}
    margin = home["PTS"].astype(float) - away["PTS"].astype(float)
    return {
        "home": home, "away": away, "total": total, "margin": margin,
        "total_points": total["PTS"], "regulation_tie_probability": ot_probability,
        "regulation_margin": regulation_margin,
        "regulation_home_win_probability": regulation_home_win_probability,
        "regulation_draw_probability": regulation_draw_probability,
        "regulation_away_win_probability": regulation_away_win_probability,
        "home_win_probability_raw": float(np.mean(margin > 0)),
        "home_injury_impacts": home_injury_impacts,
        "away_injury_impacts": away_injury_impacts,
    }


def _calibration_probability(cal_pairs: pd.DataFrame) -> Dict[str, LogisticRegression]:
    """Platt scaling independiente para ganador, margen, puntos y estadísticas."""
    return fit_market_calibrators(cal_pairs)


def _safe_logloss(y: Sequence[int], p: Sequence[float]) -> float:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(log_loss(y, np.clip(np.asarray(p), 1e-6, 1 - 1e-6), labels=[0, 1]))


def _regression_metrics(actual: Sequence[float], predicted: Sequence[float]) -> Tuple[float, float]:
    return float(mean_absolute_error(actual, predicted)), float(np.sqrt(mean_squared_error(actual, predicted)))


def _probability_metrics(y: Sequence[int], p: Sequence[float]) -> Tuple[float, float]:
    if len(y) == 0:
        return float("nan"), float("nan")
    probs = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return float(brier_score_loss(y, probs)), _safe_logloss(y, probs)


def calculate_backtest(
    test_rows: pd.DataFrame, models: Dict[str, Any], bundle: ResidualBundle,
    overtime_pool: np.ndarray, n_sims: int = N_BACKTEST_SIMULATIONS,
    calibrators: Optional[Dict[str, LogisticRegression]] = None,
    regulation_calibrator: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, int]:
    if test_rows.empty:
        return pd.DataFrame(), 0
    preds = _predict_split(models, test_rows)
    merged = test_rows.merge(preds[["GAME_ID", "IS_HOME"] + [f"PRED_{s}" for s in MODEL_TARGETS]],
                             on=["GAME_ID", "IS_HOME"], how="left", validate="one_to_one")
    pairs = _pair_rows(merged)
    if pairs.empty:
        return pd.DataFrame(), 0

    stat_metrics = ["REB", "OREB", "DREB", "AST", "FG3M", "TOV", "BLK", "FTM", "FGM", "PF"]
    all_actual: Dict[str, List[float]] = {
        "margin": [], "total_pts": [], "team_pts": [],
        **{stat: [] for stat in stat_metrics},
    }
    all_pred: Dict[str, List[float]] = {
        "margin": [], "total_pts": [], "team_pts": [],
        **{stat: [] for stat in stat_metrics},
    }
    team_actual: Dict[str, List[float]] = {stat: [] for stat in stat_metrics}
    team_predicted: Dict[str, List[float]] = {stat: [] for stat in stat_metrics}
    event_y: Dict[str, List[int]] = {
        key: [] for key in ["ml", "spread", "total_pts", "team_pts"]
        + [f"stat_total_{stat}" for stat in stat_metrics]
        + [f"stat_team_{stat}" for stat in stat_metrics]
    }
    event_p: Dict[str, List[float]] = {key: [] for key in event_y}
    event_p_raw: Dict[str, List[float]] = {key: [] for key in event_y}
    regulation_result_y: List[int] = []
    regulation_result_raw: List[List[float]] = []
    regulation_result_adjusted: List[List[float]] = []

    for game_no, (_, game) in enumerate(pairs.iterrows()):
        ph = {stat: float(game[f"PRED_{stat}_HOME"]) for stat in TARGETS}
        pa = {stat: float(game[f"PRED_{stat}_AWAY"]) for stat in TARGETS}
        sim = simulate_joint(
            ph, pa, bundle, overtime_pool, n=n_sims,
            seed=RANDOM_SEED + game_no * 17,
        )

        # Resultado de 48 minutos: MIN > 240 identifica que el juego llegó a OT.
        # En esos partidos la etiqueta reglamentaria es empate, nunca el ganador final.
        try:
            home_minutes = float(game["MIN_NUM_HOME"])
            away_minutes = float(game["MIN_NUM_AWAY"])
            actual_reg_margin = float(game["REG_PTS_HOME"] - game["REG_PTS_AWAY"])
            predicted_reg_margin = float(game["PRED_PTS_HOME"] - game["PRED_PTS_AWAY"])
            if np.isfinite([home_minutes, away_minutes, actual_reg_margin, predicted_reg_margin]).all():
                regulation_draw = home_minutes > 240.5 or away_minutes > 240.5
                if regulation_draw:
                    regulation_outcome = 1
                elif actual_reg_margin > 0:
                    regulation_outcome = 2
                elif actual_reg_margin < 0:
                    regulation_outcome = 0
                else:
                    regulation_outcome = None
                if regulation_outcome is not None:
                    raw_three_way = [
                        float(sim["regulation_home_win_probability"]),
                        float(sim["regulation_draw_probability"]),
                        float(sim["regulation_away_win_probability"]),
                    ]
                    adjusted_three_way = calibrate_regulation_outcomes(
                        regulation_calibrator, *raw_three_way,
                        predicted_margin=predicted_reg_margin,
                    )
                    regulation_result_y.append(regulation_outcome)
                    regulation_result_raw.append(raw_three_way)
                    regulation_result_adjusted.append(list(adjusted_three_way))
        except (KeyError, TypeError, ValueError):
            pass

        actual_h_pts, actual_a_pts = float(game["PTS_HOME"]), float(game["PTS_AWAY"])
        actual_margin = actual_h_pts - actual_a_pts
        actual_total_pts = actual_h_pts + actual_a_pts
        pred_margin = float(np.mean(sim["margin"]))
        pred_total_pts = float(np.mean(sim["total_points"]))
        p_ml_raw = float(np.mean(np.asarray(sim["margin"]) > 0))
        p_ml, _, _ = calibrate_settlement_probabilities(
            calibrators, "margin", p_ml_raw, 0.0, 1.0 - p_ml_raw,
            higher_is_win=True, effective_sample_size=len(bundle.independent),
        )
        y_ml = int(actual_margin > 0)

        all_actual["margin"].append(actual_margin)
        all_pred["margin"].append(pred_margin)
        all_actual["total_pts"].append(actual_total_pts)
        all_pred["total_pts"].append(pred_total_pts)
        event_y["ml"].append(y_ml)
        event_p["ml"].append(p_ml)
        event_p_raw["ml"].append(p_ml_raw)
        event_y["spread"].append(y_ml)
        event_p["spread"].append(p_ml)
        event_p_raw["spread"].append(p_ml_raw)

        p_over_total_raw = float(np.mean(sim["total_points"] > pred_total_pts))
        p_over_total, _, _ = calibrate_settlement_probabilities(
            calibrators, "total_pts", p_over_total_raw, 0.0, 1.0 - p_over_total_raw,
            higher_is_win=True, effective_sample_size=len(bundle.independent),
        )
        event_y["total_pts"].append(int(actual_total_pts > pred_total_pts))
        event_p["total_pts"].append(p_over_total)
        event_p_raw["total_pts"].append(p_over_total_raw)

        for side in ("HOME", "AWAY"):
            actual_pts = float(game[f"PTS_{side}"])
            pred_pts = float(np.mean(sim[side.lower()]["PTS"]))
            all_actual["team_pts"].append(actual_pts)
            all_pred["team_pts"].append(pred_pts)
            p_over_raw = float(np.mean(sim[side.lower()]["PTS"] > pred_pts))
            p_over, _, _ = calibrate_settlement_probabilities(
                calibrators, "team_pts", p_over_raw, 0.0, 1.0 - p_over_raw,
                higher_is_win=True, effective_sample_size=len(bundle.independent),
            )
            event_y["team_pts"].append(int(actual_pts > pred_pts))
            event_p["team_pts"].append(p_over)
            event_p_raw["team_pts"].append(p_over_raw)

        for stat in stat_metrics:
            actual = float(game[f"{stat}_HOME"] + game[f"{stat}_AWAY"])
            predicted = float(np.mean(sim["total"][stat]))
            all_actual[stat].append(actual)
            all_pred[stat].append(predicted)
            raw_over = float(np.mean(sim["total"][stat] > predicted))
            event_y[f"stat_total_{stat}"].append(int(actual > predicted))
            calibrated_over, _, _ = calibrate_settlement_probabilities(
                calibrators, f"stat_total_{stat}", raw_over, 0.0, 1.0 - raw_over,
                higher_is_win=True, effective_sample_size=len(bundle.independent),
            )
            event_p[f"stat_total_{stat}"].append(calibrated_over)
            event_p_raw[f"stat_total_{stat}"].append(raw_over)
            for side in ("HOME", "AWAY"):
                side_key = side.lower()
                actual_side = float(game[f"{stat}_{side}"])
                simulated_side = np.asarray(sim[side_key][stat], dtype=float)
                predicted_side = float(np.mean(simulated_side))
                team_actual[stat].append(actual_side)
                team_predicted[stat].append(predicted_side)
                raw_side_over = float(np.mean(simulated_side > predicted_side))
                event_y[f"stat_team_{stat}"].append(int(actual_side > predicted_side))
                calibrated_side_over, _, _ = calibrate_settlement_probabilities(
                    calibrators, f"stat_team_{stat}", raw_side_over, 0.0, 1.0 - raw_side_over,
                    higher_is_win=True, effective_sample_size=len(bundle.independent),
                )
                event_p[f"stat_team_{stat}"].append(calibrated_side_over)
                event_p_raw[f"stat_team_{stat}"].append(raw_side_over)

    records = []
    base_metrics = [
        ("Moneyline", "margin", "ml"),
        ("Hándicap (línea 0)", "margin", "spread"),
        ("Total puntos", "total_pts", "total_pts"),
        ("Puntos por equipo", "team_pts", "team_pts"),
    ]
    def probability_diagnostics(event_key: str, market_key: str) -> dict:
        outcomes = event_y[event_key]
        raw_values = np.asarray(event_p_raw[event_key], dtype=float)
        raw_brier, raw_ll = _probability_metrics(outcomes, raw_values)
        adjusted_values = np.asarray(event_p[event_key], dtype=float)
        adjusted_brier, adjusted_ll = _probability_metrics(outcomes, adjusted_values)
        shrink_values = np.asarray([
            calibrate_settlement_probabilities(
                {}, market_key, value, 0.0, 1.0 - value,
                higher_is_win=True, effective_sample_size=len(bundle.independent),
            )[0]
            for value in raw_values
        ], dtype=float)
        shrink_brier, shrink_ll = _probability_metrics(outcomes, shrink_values)
        has_calibrator = market_key in (calibrators or {})
        if has_calibrator and adjusted_brier <= shrink_brier - 0.001:
            selected_brier, selected_ll = adjusted_brier, adjusted_ll
            adjustment_status = "Calibrador validado"
        elif shrink_brier <= raw_brier - 0.001:
            selected_brier, selected_ll = shrink_brier, shrink_ll
            adjustment_status = "Ajuste conservador validado"
        else:
            selected_brier, selected_ll = raw_brier, raw_ll
            adjustment_status = "Sin mejora / sin evidencia"
        return {
            "Brier": selected_brier,
            "Log-Loss": selected_ll,
            "Brier sin calibrar": raw_brier,
            "Brier ajustado": selected_brier,
            "Ajuste probabilístico": adjustment_status,
        }

    for label, actual_key, event_key in base_metrics:
        mae, rmse = _regression_metrics(all_actual[actual_key], all_pred[actual_key])
        market_key = {"Moneyline": "margin", "Hándicap (línea 0)": "margin", "Total puntos": "total_pts", "Puntos por equipo": "team_pts"}[label]
        diagnostics = probability_diagnostics(event_key, market_key)
        records.append({
            "Mercado": label, "MAE": mae, "RMSE": rmse,
            **diagnostics, "Muestras": len(all_actual[actual_key]),
        })
    for stat in stat_metrics:
        mae, rmse = _regression_metrics(all_actual[stat], all_pred[stat])
        event_key = f"stat_total_{stat}"
        diagnostics = probability_diagnostics(event_key, event_key)
        records.append({
            "Mercado": STAT_LABELS.get(stat, stat), "MAE": mae, "RMSE": rmse,
            **diagnostics, "Muestras": len(all_actual[stat]),
        })
        team_key = f"stat_team_{stat}"
        team_mae, team_rmse = _regression_metrics(team_actual[stat], team_predicted[stat])
        team_diagnostics = probability_diagnostics(team_key, team_key)
        records.append({
            "Mercado": f"{STAT_LABELS.get(stat, stat)} por equipo",
            "MAE": team_mae, "RMSE": team_rmse,
            **team_diagnostics, "Muestras": len(team_actual[stat]),
        })
    if regulation_result_y:
        labels = np.asarray(regulation_result_y, dtype=int)
        raw_probs = np.asarray(regulation_result_raw, dtype=float)
        adjusted_probs = np.asarray(regulation_result_adjusted, dtype=float)
        one_hot = np.eye(3, dtype=float)[labels]
        raw_brier = float(np.mean(np.mean(np.square(raw_probs - one_hot), axis=1)))
        adjusted_brier = float(np.mean(np.mean(np.square(adjusted_probs - one_hot), axis=1)))
        raw_probs_safe = np.clip(raw_probs, 1e-6, 1.0)
        raw_probs_safe = raw_probs_safe / raw_probs_safe.sum(axis=1, keepdims=True)
        adjusted_probs_safe = np.clip(adjusted_probs, 1e-6, 1.0)
        adjusted_probs_safe = adjusted_probs_safe / adjusted_probs_safe.sum(axis=1, keepdims=True)
        raw_logloss = float(log_loss(labels, raw_probs_safe, labels=[0, 1, 2]))
        adjusted_logloss = float(log_loss(labels, adjusted_probs_safe, labels=[0, 1, 2]))
        if regulation_calibrator and adjusted_brier <= raw_brier - 0.001:
            selected_brier, selected_logloss = adjusted_brier, adjusted_logloss
            result_adjustment_status = "Calibrador 3 resultados validado"
        else:
            selected_brier, selected_logloss = raw_brier, raw_logloss
            result_adjustment_status = "Sin mejora / sin evidencia"
        records.append({
            "Mercado": "Resultado (48 minutos)",
            "MAE": np.nan,
            "RMSE": np.nan,
            "Brier": selected_brier,
            "Log-Loss": selected_logloss,
            "Brier sin calibrar": raw_brier,
            "Brier ajustado": selected_brier,
            "Ajuste probabilístico": result_adjustment_status,
            "Muestras": len(labels),
        })
    return pd.DataFrame(records), len(pairs)

def _recency_sample_weights(
    game_dates: Sequence[Any], reference_day: date | pd.Timestamp,
    half_life_days: float = 180.0, minimum_weight: float = 0.20,
) -> np.ndarray:
    dates = pd.to_datetime(pd.Series(game_dates), errors="coerce")
    reference = pd.Timestamp(reference_day)
    age_days = (reference - dates).dt.days.clip(lower=0).fillna(365.0).to_numpy(float)
    weights = np.power(0.5, age_days / max(1.0, float(half_life_days)))
    weights = np.maximum(weights, float(minimum_weight))
    return weights / max(float(np.mean(weights)), 1e-9)


def fit_engine(rows: pd.DataFrame, day: date) -> NBAEngine:
    data = rows.loc[rows["GAME_DATE"].dt.date < day].copy()
    if len(data) < 500:
        raise ValueError(f"Historial insuficiente: {len(data)} filas de equipo. Se requieren al menos 500.")
    dates = np.array(sorted(data["GAME_DATE"].dropna().unique()))
    if len(dates) < 60:
        raise ValueError("Se requieren al menos 60 fechas distintas para backtest temporal.")
    # Split cronológico 70/10/20: el último 20% se evalúa realmente fuera de muestra.
    idx70 = max(1, int(len(dates) * 0.70))
    idx80 = max(idx70 + 1, int(len(dates) * 0.80))
    idx80 = min(idx80, len(dates) - 1)
    cut70 = pd.Timestamp(dates[idx70])
    cut80 = pd.Timestamp(dates[idx80])
    train = data.loc[data["GAME_DATE"] < cut70].copy()
    calibration = data.loc[(data["GAME_DATE"] >= cut70) & (data["GAME_DATE"] < cut80)].copy()
    test = data.loc[data["GAME_DATE"] >= cut80].copy()
    if len(train) < 300 or len(calibration) < 80 or len(test) < 80:
        raise ValueError(f"Split temporal insuficiente: train={len(train)}, calibración={len(calibration)}, test={len(test)}.")

    base_models: Dict[str, WeightedEnsemble] = {}
    x_train = train[FEATURES + CATEGORICAL_FEATURES]
    x_calibration = calibration[FEATURES + CATEGORICAL_FEATURES]
    train_weights = _recency_sample_weights(train["GAME_DATE"], cut70)
    LOGGER.info("Split cronológico 70/10/20: train=%d, calibración=%d, test=%d", len(train), len(calibration), len(test))
    for stat in MODEL_TARGETS:
        target = f"REG_{stat}" if stat != "PACE" else "PACE"
        base_models[stat] = fit_weighted_ensemble(
            x_train, train[target], x_calibration, calibration[target],
            sample_weight=train_weights,
        )

    cal_pred = _predict_split(base_models, calibration)
    calibration = calibration.reset_index(drop=True)
    calibration = calibration.merge(cal_pred[["GAME_ID", "IS_HOME"] + [f"PRED_{s}" for s in MODEL_TARGETS]],
                                    on=["GAME_ID", "IS_HOME"], how="left", validate="one_to_one")
    residual_bundle = _build_residual_bundle(calibration)
    overtime_pool = _build_overtime_pool(calibration)
    cal_pairs = _pair_rows(calibration)
    calibrator = _calibration_probability(cal_pairs)
    regulation_result_calibrator = fit_regulation_result_calibrator(cal_pairs)

    # Backtest: último 20% cronológico reservado; no interviene en el ajuste ni calibración.
    backtest, backtest_games = calculate_backtest(
        test, base_models, residual_bundle, overtime_pool,
        calibrators=calibrator, regulation_calibrator=regulation_result_calibrator,
    )
    result_row = backtest.loc[backtest["Mercado"] == "Resultado (48 minutos)"] if not backtest.empty else pd.DataFrame()
    if result_row.empty or str(result_row.iloc[0].get("Ajuste probabilístico", "")) != "Calibrador 3 resultados validado":
        regulation_result_calibrator = {}
    # Un calibrador solo llega a producción cuando mejora Brier en el bloque
    # cronológico reservado; de lo contrario se conserva la probabilidad cruda.
    market_calibration_keys = {
        "Moneyline": "margin",
        "Hándicap (línea 0)": "margin",
        "Total puntos": "total_pts",
        "Puntos por equipo": "team_pts",
    }
    for stat, label in STAT_LABELS.items():
        if stat in MODEL_TARGETS and stat != "PTS":
            market_calibration_keys[label] = f"stat_total_{stat}"
            market_calibration_keys[f"{label} por equipo"] = f"stat_team_{stat}"
    probability_shrink_keys: set[str] = set()
    if not backtest.empty and "Ajuste probabilístico" in backtest.columns:
        for _, metric_row in backtest.iterrows():
            market_key = market_calibration_keys.get(str(metric_row.get("Mercado", "")))
            adjustment_status = str(metric_row.get("Ajuste probabilístico", ""))
            if not market_key:
                continue
            if adjustment_status != "Calibrador validado":
                calibrator.pop(market_key, None)
            if adjustment_status == "Ajuste conservador validado":
                probability_shrink_keys.add(market_key)

    # Modelo de producción reentrenado con toda la información previa a la fecha analizada.
    production_models: Dict[str, WeightedEnsemble] = {}
    x_all = data[FEATURES + CATEGORICAL_FEATURES]
    production_weights = _recency_sample_weights(data["GAME_DATE"], day)
    for stat in MODEL_TARGETS:
        target = f"REG_{stat}" if stat != "PACE" else "PACE"
        production_models[stat] = fit_weighted_ensemble(
            x_all, data[target], fixed_weights=base_models[stat].weights,
            fixed_validation_mae=base_models[stat].validation_mae,
            sample_weight=production_weights,
        )

    return NBAEngine(
        models=production_models, residuals=residual_bundle, overtime_pool=overtime_pool,
        calibrator=calibrator, backtest=backtest, backtest_games=backtest_games,
        train_rows=data, prediction_day=day, probability_shrink_keys=probability_shrink_keys,
        regulation_result_calibrator=regulation_result_calibrator,
    )


# =============================================================================
# FIXTURE, PREDICCIÓN Y CALCULADORA +EV
# =============================================================================


def download_schedule(day: date, force: bool = False) -> pd.DataFrame:
    """Descarga calendario con fallback local por fecha."""
    schedule_cache = CACHE_DIR / f"schedule_{day.isoformat()}.csv"
    """Descarga los encuentros del día. Se usa ScoreboardV2 solo para GameHeader
    (IDs local/visitante); NBA recomienda V3 para datos de marcador, pero V3 separa
    GameHeader y LineScore y no coloca home/away IDs en GameHeader.
    """
    id_lookup = {int(t["id"]): t for t in TEAM_LIST}
    last_error: Optional[Exception] = None

    if schedule_cache.exists() and _fresh(schedule_cache, 20 / 60) and not force:
        try:
            return pd.read_csv(schedule_cache)
        except Exception:
            pass

    # Una llamada breve a ESPN se prioriza para evitar Scoreboard NBA Stats en Cloud.
    try:
        espn_first = fetch_espn_schedule(day, timeout=float(os.getenv("NBA_ESPN_SCHEDULE_TIMEOUT_SECONDS", "5")))
        if not espn_first.empty:
            espn_first.to_csv(schedule_cache, index=False)
            return espn_first
    except Exception as espn_first_error:
        LOGGER.info("ESPN schedule primario no disponible: %s", espn_first_error)
    # ScoreboardV2 sigue siendo práctico para leer HOME_TEAM_ID/VISITOR_TEAM_ID.
    # No se usa su LineScore (que presenta incidencias históricas documentadas).
    try:
        from nba_api.stats.endpoints import scoreboardv2
        endpoint = scoreboardv2.ScoreboardV2(
            game_date=day.strftime("%Y-%m-%d"), day_offset=0, league_id=LEAGUE_ID,
            timeout=float(os.getenv("NBA_SCHEDULE_TIMEOUT_SECONDS", "7")), headers=NBA_HEADERS,
        )
        games = endpoint.game_header.get_data_frame()
        if games is not None and not games.empty:
            rows = []
            for _, row in games.iterrows():
                try:
                    home = id_lookup[int(row["HOME_TEAM_ID"])]
                    away = id_lookup[int(row["VISITOR_TEAM_ID"])]
                    rows.append({
                        "GAME_ID": str(row.get("GAME_ID", "")),
                        "HOME": home["full_name"], "AWAY": away["full_name"],
                        "STATUS": str(row.get("GAME_STATUS_TEXT", "Programado")),
                    })
                except Exception:
                    continue
            if rows:
                result = pd.DataFrame(rows)
                result.to_csv(schedule_cache, index=False)
                return result
    except Exception as exc:
        last_error = exc

    # Fallback V3: line_score contiene los tricodes de los dos equipos por partido.
    # El orden de las filas de cada GAME_ID es el publicado por el endpoint (home, away).
    try:
        from nba_api.stats.endpoints import scoreboardv3
        endpoint = scoreboardv3.ScoreboardV3(game_date=day.strftime("%Y-%m-%d"), timeout=float(os.getenv("NBA_SCHEDULE_TIMEOUT_SECONDS", "7")), headers=NBA_HEADERS)
        headers = endpoint.game_header.get_data_frame()
        lines = endpoint.line_score.get_data_frame()
        if headers is None or headers.empty or lines is None or lines.empty:
            if schedule_cache.exists():
                return pd.read_csv(schedule_cache)
            try:
                espn = fetch_espn_schedule(day, timeout=float(os.getenv("NBA_ESPN_SCHEDULE_TIMEOUT_SECONDS", "5")))
                if not espn.empty:
                    espn.to_csv(schedule_cache, index=False)
                return espn
            except Exception as espn_error:
                LOGGER.warning("ESPN scoreboard fallback sin respuesta para %s: %s", day, espn_error)
                return pd.DataFrame(columns=["GAME_ID", "HOME", "AWAY", "STATUS"])
        header_cols = {str(c).lower(): c for c in headers.columns}
        line_cols = {str(c).lower(): c for c in lines.columns}
        game_col = header_cols.get("gameid")
        code_col = header_cols.get("gamecode")
        status_col = header_cols.get("gamestatustext")
        line_game_col = line_cols.get("gameid")
        tricode_col = line_cols.get("teamtricode")
        if not all([game_col, line_game_col, tricode_col]):
            raise RuntimeError("ScoreboardV3 no devolvió las columnas esperadas.")
        rows = []
        for _, header in headers.iterrows():
            gid = str(header[game_col])
            home = away = None
            # gameCode oficial: YYYYMMDD/AWAYTEAMHOMETEAM. Es preferible a
            # inferir la localía por el orden de las filas de LineScore.
            if code_col:
                code = str(header.get(code_col, "")).upper().split("/")[-1]
                if len(code) >= 6:
                    away = TEAM_BY_ABBR.get(code[-6:-3])
                    home = TEAM_BY_ABBR.get(code[-3:])
            if not home or not away:
                pair = lines.loc[lines[line_game_col].astype(str) == gid]
                tricodes = pair[tricode_col].astype(str).tolist()
                if len(tricodes) < 2:
                    continue
                # Fallback por orden de publicación cuando gameCode no se puede leer.
                home = TEAM_BY_ABBR.get(tricodes[0].upper())
                away = TEAM_BY_ABBR.get(tricodes[1].upper())
            if not home or not away:
                continue
            rows.append({"GAME_ID": gid, "HOME": home["full_name"], "AWAY": away["full_name"],
                         "STATUS": str(header.get(status_col, "Programado")) if status_col else "Programado"})
        if rows:
            result = pd.DataFrame(rows)
            result.to_csv(schedule_cache, index=False)
            return result
        if schedule_cache.exists():
            return pd.read_csv(schedule_cache)
        return pd.DataFrame(columns=["GAME_ID", "HOME", "AWAY", "STATUS"])
    except Exception as exc:
        if schedule_cache.exists():
            LOGGER.warning("Usando calendario en caché para %s", day)
            return pd.read_csv(schedule_cache)
        try:
            espn = fetch_espn_schedule(day, timeout=float(os.getenv("NBA_ESPN_SCHEDULE_TIMEOUT_SECONDS", "5")))
            if not espn.empty:
                espn.to_csv(schedule_cache, index=False)
                return espn
            return pd.DataFrame(columns=["GAME_ID", "HOME", "AWAY", "STATUS"])
        except Exception as espn_error:
            LOGGER.warning("ESPN scoreboard no disponible para %s: %s", day, espn_error)
            return pd.DataFrame(columns=["GAME_ID", "HOME", "AWAY", "STATUS"])



def _player_opponent_factors(
    engine: NBAEngine, opponent_abbr: str, own_abbr: Optional[str] = None,
) -> Dict[str, float]:
    """Estimate modest, reliability-shrunk defensive and pace adjustments for player props."""
    data = engine.train_rows.loc[
        engine.train_rows["GAME_DATE"].dt.date < engine.prediction_day
    ].copy()
    data = data.sort_values(["GAME_DATE", "GAME_ID"])
    opponent = normalize_team_abbreviation(opponent_abbr)
    history = data.loc[data["TEAM_ABBREVIATION"].eq(opponent)]
    factors: Dict[str, float] = {}

    # ESPN/NBA team logs expose opponent-allowed rates for the same boxscore markets.
    # Shrink short samples to league average and cap the adjustment to avoid overreaction.
    for stat in ("PTS", "AST", "REB", "OREB", "DREB", "FG3M", "TOV", "BLK", "FTM", "FGM"):
        allowed_col = f"OPP_REG_{stat}"
        own_col = f"REG_{stat}"
        if history.empty or allowed_col not in history.columns or own_col not in data.columns:
            factors[stat] = 1.0
            continue
        allowed = pd.to_numeric(history[allowed_col], errors="coerce").dropna()
        league_values = pd.to_numeric(data[own_col], errors="coerce").dropna()
        league_base = float(league_values.mean()) if not league_values.empty else float("nan")
        if len(allowed) < 3 or not np.isfinite(league_base) or league_base <= 0:
            factors[stat] = 1.0
            continue
        short = float(allowed.tail(5).mean())
        long = float(allowed.tail(10).mean())
        observed_ratio = (0.60 * short + 0.40 * long) / league_base
        reliability = min(1.0, len(allowed.tail(10)) / 12.0)
        shrunk_ratio = 1.0 + reliability * (observed_ratio - 1.0)
        factors[stat] = float(np.clip(shrunk_ratio, 0.95, 1.05))

    if own_abbr:
        own = normalize_team_abbreviation(own_abbr)
        own_history = data.loc[data["TEAM_ABBREVIATION"].eq(own)]
        opponent_pace = pd.to_numeric(history.get("PACE", pd.Series(dtype=float)), errors="coerce").dropna()
        own_pace = pd.to_numeric(own_history.get("PACE", pd.Series(dtype=float)), errors="coerce").dropna()
        league_pace = pd.to_numeric(data.get("PACE", pd.Series(dtype=float)), errors="coerce").dropna()
        if len(opponent_pace) >= 3 and len(own_pace) >= 3 and not league_pace.empty:
            recent_opponent = 0.65 * float(opponent_pace.tail(5).mean()) + 0.35 * float(opponent_pace.tail(10).mean())
            recent_own = 0.65 * float(own_pace.tail(5).mean()) + 0.35 * float(own_pace.tail(10).mean())
            base_pace = float(league_pace.mean())
            if np.isfinite(base_pace) and base_pace > 0:
                raw_pace = ((recent_opponent + recent_own) / 2.0) / base_pace
                pace_reliability = min(
                    1.0, min(len(opponent_pace.tail(10)), len(own_pace.tail(10))) / 12.0
                )
                factors["PACE"] = float(np.clip(
                    1.0 + pace_reliability * (raw_pace - 1.0), 0.97, 1.03
                ))
            else:
                factors["PACE"] = 1.0
        else:
            factors["PACE"] = 1.0
    else:
        factors["PACE"] = 1.0
    return factors


def predict_match(
    engine: NBAEngine, home_name: str, away_name: str, n_simulations: int = N_SIMULATIONS_DEFAULT,
    seed: int = RANDOM_SEED, injury_home: Optional[pd.DataFrame] = None, injury_away: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    home_team, away_team = resolve_team(home_name), resolve_team(away_name)
    injury_home = filter_injury_rows_for_team(injury_home, home_team["abbreviation"]) if injury_home is not None else None
    injury_away = filter_injury_rows_for_team(injury_away, away_team["abbreviation"]) if injury_away is not None else None
    if home_team["id"] == away_team["id"]:
        raise ValueError("El equipo local y visitante deben ser distintos.")
    x = build_future_features(home_team, away_team, engine.train_rows, engine.prediction_day)
    predictions: Dict[str, Dict[str, float]] = {"home": {}, "away": {}}
    for stat, model in engine.models.items():
        values = model.predict(x)
        predictions["home"][stat] = float(values[0])
        predictions["away"][stat] = float(values[1])
    pred_home = {s: predictions["home"][s] for s in TARGETS}
    pred_away = {s: predictions["away"][s] for s in TARGETS}
    # El score proyectado no se predice por separado: debe coincidir con los tiros anotados.
    for side in (pred_home, pred_away):
        side["FGM"] = max(side["FGM"], side["FG3M"])
        side["PTS"] = 2.0 * side["FGM"] + side["FG3M"] + side["FTM"]
    sims = simulate_joint(pred_home, pred_away, engine.residuals, engine.overtime_pool,
                          n=n_simulations, seed=seed, injury_home=injury_home, injury_away=injury_away)
    raw_win = float(np.mean(sims["margin"] > 0))
    def context_number(row: pd.Series, key: str) -> Optional[float]:
        value = pd.to_numeric(pd.Series([row.get(key, np.nan)]), errors="coerce").iloc[0]
        return float(value) if pd.notna(value) and np.isfinite(value) else None
    context_summary = {
        "expected_pace": float(np.nanmean([
            x.iloc[0].get("OWN_PACE_L10", np.nan),
            x.iloc[1].get("OWN_PACE_L10", np.nan),
        ])),
        "home": {
            key: context_number(x.iloc[0], key) for key in [
                "REST_DAYS", "GAMES_LAST_7", "GAMES_LAST_14",
                "OWN_AST_RATE_L10", "OWN_OREB_RATE_L10", "OWN_DREB_RATE_L10",
                "OWN_TOV_RATE_L10", "OWN_EFG_PCT_L10", "OWN_TS_PCT_PROXY_L10",
                "OWN_ROTATION_SIZE_10_L10", "OWN_TOP5_MIN_SHARE_L10",
            ]
        },
        "away": {
            key: context_number(x.iloc[1], key) for key in [
                "REST_DAYS", "GAMES_LAST_7", "GAMES_LAST_14",
                "OWN_AST_RATE_L10", "OWN_OREB_RATE_L10", "OWN_DREB_RATE_L10",
                "OWN_TOV_RATE_L10", "OWN_EFG_PCT_L10", "OWN_TS_PCT_PROXY_L10",
                "OWN_ROTATION_SIZE_10_L10", "OWN_TOP5_MIN_SHARE_L10",
            ]
        },
    }
    home_means = {s: float(np.mean(sims["home"][s])) for s in sims["home"]}
    away_means = {s: float(np.mean(sims["away"][s])) for s in sims["away"]}
    # El marcador mostrado se reconstruye de los promedios del boxscore visible:
    # 2*2PM + 3*3PM + FTM. Así no puede divergir de la tabla de tiros.
    home_means["PTS"] = points_from_boxscore_means(home_means["FG2M"], home_means["FG3M"], home_means["FTM"])
    away_means["PTS"] = points_from_boxscore_means(away_means["FG2M"], away_means["FG3M"], away_means["FTM"])
    # Calibrar sobre el margen ya ajustado por las bajas, no sobre la línea base sin lesiones.
    calibration_sample_size = int(len(engine.residuals.independent))
    has_margin_adjustment = (
        "margin" in engine.calibrator or "margin" in engine.probability_shrink_keys
    )
    calibrated_win, _, _ = calibrate_settlement_probabilities(
        engine.calibrator, "margin", raw_win, 0.0, 1.0 - raw_win,
        higher_is_win=True,
        effective_sample_size=calibration_sample_size if has_margin_adjustment else None,
    )
    regulation_raw = (
        float(sims["regulation_home_win_probability"]),
        float(sims["regulation_draw_probability"]),
        float(sims["regulation_away_win_probability"]),
    )
    regulation_probs = calibrate_regulation_outcomes(
        engine.regulation_result_calibrator,
        *regulation_raw,
        predicted_margin=float(np.mean(sims["regulation_margin"])),
    )
    regulation_result_is_calibrated = bool(engine.regulation_result_calibrator)
    sim_summary = simulation_summary(sims)
    model_weights = {
        stat: {name: float(weight) for name, weight in zip(model.names, model.weights)}
        for stat, model in engine.models.items()
    }
    model_validation_mae = {
        stat: {name: float(model.validation_mae.get(name, np.nan)) for name in model.names}
        for stat, model in engine.models.items()
    }
    total_means = {s: float(np.mean(sims["total"][s])) for s in sims["total"]}
    total_means["PTS"] = home_means["PTS"] + away_means["PTS"]
    return {
        "home_name": home_team["full_name"], "away_name": away_team["full_name"],
        "home_abbr": home_team["abbreviation"], "away_abbr": away_team["abbreviation"],
        "home_prediction": home_means, "away_prediction": away_means, "total_prediction": total_means,
        "home_win_prob": calibrated_win, "away_win_prob": 1.0 - calibrated_win,
        "calibration_sample_size": calibration_sample_size,
        "probability_shrink_keys": sorted(engine.probability_shrink_keys),
        "regulation_home_win_prob": float(regulation_probs[0]),
        "regulation_draw_prob": float(regulation_probs[1]),
        "regulation_away_win_prob": float(regulation_probs[2]),
        "regulation_result_calibrated": regulation_result_is_calibrated,
        "regulation_result_method": (
            "Calibración de 3 resultados validada" if regulation_result_is_calibrated
            else "Simulación original · sin calibración validada"
        ),
        "regulation_result_sample_size": int(engine.regulation_result_calibrator.get("sample_size", 0)),
        "regulation_result_draw_count": int(engine.regulation_result_calibrator.get("draw_count", 0)),
        "expected_margin_home": float(np.mean(sims["margin"])),
        "fair_handicap_home": float(np.mean(sims["margin"])),
        "fair_handicap_away": -float(np.mean(sims["margin"])),
        "ot_probability": float(sims["regulation_tie_probability"]),
        "simulations": sims,
        "simulation_summary": sim_summary,
        "context_summary": context_summary,
        "model_weights": model_weights,
        "model_validation_mae": model_validation_mae,
        "probability_calibrators": engine.calibrator,
        "home_injury_impacts": sims.get("home_injury_impacts", []),
        "away_injury_impacts": sims.get("away_injury_impacts", []),
        "backtest": engine.backtest,
        "backtest_games": engine.backtest_games,
    }


def _settlement_probabilities(wins: np.ndarray, pushes: np.ndarray) -> Tuple[float, float, float]:
    wins = np.asarray(wins, dtype=bool)
    pushes = np.asarray(pushes, dtype=bool)
    p_win = float(np.mean(wins))
    p_push = float(np.mean(pushes))
    p_loss = max(0.0, 1.0 - p_win - p_push)
    return p_win, p_push, p_loss


def _probability_calibration_key(stat: str, scope: str) -> str:
    stat = str(stat).upper()
    scope = str(scope).lower()
    if stat == "PTS":
        return "total_pts" if scope == "total" else "team_pts"
    return f"stat_{'total' if scope == 'total' else 'team'}_{stat}"


def _effective_probability_sample(prediction: dict, market_key: str) -> Optional[float]:
    """Return historical sample size only when this market earned an adjustment in backtest."""
    calibrators = prediction.get("probability_calibrators", {}) or {}
    shrink_keys = set(prediction.get("probability_shrink_keys", []))
    if market_key in calibrators or market_key in shrink_keys:
        value = prediction.get("calibration_sample_size")
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None
    return None


def evaluate_value(
    prediction: dict, market: str, odds: float, side: str, line: Optional[float] = None,
    stat: str = "PTS", team: str = "total", bankroll: float = 100.0,
    kelly_fraction: float = KELLY_FRACTION, max_bankroll_fraction: float = MAX_BANKROLL_FRACTION,
) -> dict:
    if odds <= 1.0:
        raise ValueError("La cuota decimal debe ser superior a 1.00.")
    if bankroll < 0:
        raise ValueError("El bankroll no puede ser negativo.")
    sims = prediction["simulations"]
    market, side = market.lower().strip(), side.lower().strip()
    if market == "moneyline":
        p_win = prediction["home_win_prob"] if side == "home" else prediction["away_win_prob"]
        p_push, p_loss = 0.0, 1.0 - p_win
    elif market == "over_under":
        if line is None or team not in ("home", "away", "total"):
            raise ValueError("Para Más/Menos, indicá línea y alcance del mercado.")
        stat = stat.upper()
        if stat not in sims[team]:
            raise ValueError(f"Estadística no disponible: {stat}.")
        values = np.asarray(sims[team][stat])
        if side == "over":
            wins, pushes = values > line, np.isclose(values, line)
        elif side == "under":
            wins, pushes = values < line, np.isclose(values, line)
        else:
            raise ValueError("Selección debe ser over o under.")
        p_win, p_push, p_loss = _settlement_probabilities(wins, pushes)
        p_win, p_push, p_loss = calibrate_settlement_probabilities(
            prediction.get("probability_calibrators", {}),
            _probability_calibration_key(stat, team),
            p_win, p_push, p_loss, higher_is_win=(side == "over"),
            effective_sample_size=_effective_probability_sample(
                prediction, _probability_calibration_key(stat, team)
            ),
        )
    elif market == "spread":
        if line is None:
            raise ValueError("Ingresá el hándicap con signo del equipo seleccionado, por ejemplo -4.5.")
        adjusted = sims["margin"] + line if side == "home" else -sims["margin"] + line
        wins, pushes = adjusted > 0, np.isclose(adjusted, 0)
        p_win, p_push, p_loss = _settlement_probabilities(wins, pushes)
        p_win, p_push, p_loss = calibrate_settlement_probabilities(
            prediction.get("probability_calibrators", {}), "margin",
            p_win, p_push, p_loss, higher_is_win=(side == "home"),
            effective_sample_size=_effective_probability_sample(prediction, "margin"),
        )
    elif market == "parity":
        total = np.asarray(sims["total_points"]).astype(int)
        wins = (total % 2 == 0) if side == "even" else (total % 2 == 1)
        p_win, p_push, p_loss = _settlement_probabilities(wins, np.zeros_like(wins, dtype=bool))
    elif market == "winner_total":
        if line is None:
            raise ValueError("Ingresá la línea de puntos totales.")
        totals = np.asarray(sims["total_points"])
        home_wins = np.asarray(sims["margin"]) > 0
        if side == "home_over":
            correct_winner, correct_total = home_wins, totals > line
        elif side == "home_under":
            correct_winner, correct_total = home_wins, totals < line
        elif side == "away_over":
            correct_winner, correct_total = ~home_wins, totals > line
        elif side == "away_under":
            correct_winner, correct_total = ~home_wins, totals < line
        else:
            raise ValueError("Selección combinada inválida.")
        wins = correct_winner & correct_total
        # Supuesto conservador: si gana el ganador pero el total cae exactamente en la línea,
        # se trata como push. Confirmar la regla específica de la casa para el combo.
        pushes = correct_winner & np.isclose(totals, line)
        p_win, p_push, p_loss = _settlement_probabilities(wins, pushes)
    elif market == "margin":
        margin = np.asarray(sims["margin"])
        groups = {
            "home_1_5": (margin >= 1) & (margin <= 5), "home_6_10": (margin >= 6) & (margin <= 10),
            "home_11_15": (margin >= 11) & (margin <= 15), "home_16_plus": margin >= 16,
            "away_1_5": (margin <= -1) & (margin >= -5), "away_6_10": (margin <= -6) & (margin >= -10),
            "away_11_15": (margin <= -11) & (margin >= -15), "away_16_plus": margin <= -16,
        }
        if side not in groups:
            raise ValueError("Rango de margen inválido.")
        wins = groups[side]
        p_win, p_push, p_loss = _settlement_probabilities(wins, np.zeros_like(wins, dtype=bool))
    else:
        raise ValueError("Mercado no admitido.")

    b = float(odds - 1.0)
    ev = p_win * b - p_loss
    fair_odds = 1.0 + p_loss / p_win if p_win > 0 else float("inf")
    # Kelly exacto con push: f=(b*p_win-p_loss)/(b*(p_win+p_loss)).
    denom = b * (p_win + p_loss)
    full_kelly = max(0.0, ev / denom) if denom > 0 else 0.0
    fraction = min(full_kelly * kelly_fraction, max_bankroll_fraction) if ev > 0 else 0.0
    return {
        "p_win": p_win, "p_push": p_push, "p_loss": p_loss, "odds": float(odds),
        "fair_odds": float(fair_odds), "ev_per_unit": float(ev), "ev_percent": float(ev * 100),
        "full_kelly_percent": float(full_kelly * 100), "stake_percent": float(fraction * 100),
        "stake": float(bankroll * fraction), "positive_ev": bool(ev > 0),
    }


def grade_pick(prediction: dict, ev: dict, market_metric: str, is_combo: bool = False) -> Tuple[str, str]:
    bt = prediction.get("backtest", pd.DataFrame())
    games = int(prediction.get("backtest_games", 0))
    if bt.empty or games < MIN_BACKTEST_GAMES:
        return "NO APOSTAR", "Muestra de backtest insuficiente."

    metrics_to_check = [market_metric]
    if is_combo:
        # Ganador + total exige que ambos componentes tengan historial aceptable.
        metrics_to_check = ["Moneyline", "Total puntos"]
    checked = []
    for name in metrics_to_check:
        row = bt.loc[bt["Mercado"] == name]
        limit = MARKET_RMSE_LIMITS.get(name)
        if row.empty or limit is None or not np.isfinite(row.iloc[0]["RMSE"]):
            return "NO APOSTAR", f"No hay error histórico válido para {name}."
        metric = row.iloc[0]
        rmse = float(metric["RMSE"])
        brier = float(metric["Brier"])
        # Si el score probabilístico no supera el baseline de 0.25 de forma
        # razonable, no se autoriza un pick con una mera proyección puntual.
        if np.isfinite(brier) and brier > 0.26:
            return "NO APOSTAR", f"Brier demasiado alto para {name}: {brier:.3f}."
        checked.append((name, rmse, limit, brier))

    p = float(ev["p_win"])
    edge = float(ev["ev_per_unit"])
    if is_combo:
        pass_probability = p >= 0.35 and edge >= 0.10
    else:
        pass_probability = p > 0.58 and edge > 0.05
    if not pass_probability:
        return "NO APOSTAR", "No supera simultáneamente el umbral de probabilidad y EV."

    # Para combos se toma el peor RMSE relativo de sus dos patas.
    worst_ratio = max(rmse / limit for _, rmse, limit, _ in checked)
    if worst_ratio <= 0.80 and edge >= (0.08 if not is_combo else 0.12) and (p >= 0.65 if not is_combo else p >= 0.40):
        grade = "A+"
    elif worst_ratio <= 1.0:
        grade = "A"
    elif worst_ratio <= 1.10:
        grade = "B"
    else:
        return "NO APOSTAR", "Error histórico demasiado alto para uno o más componentes del mercado."
    detail = "; ".join([f"{name}: RMSE {rmse:.2f}/{limit:.2f}, Brier {brier:.3f}" for name, rmse, limit, brier in checked])
    return grade, detail + "; filtros de EV/probabilidad superados."


# =============================================================================
# STREAMLIT UI
# =============================================================================

st.set_page_config(page_title=APP_TITLE, page_icon="🏀", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Manrope:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root {
  color-scheme: dark;
  --bg: #07111c;
  --panel: rgba(13, 28, 43, .88);
  --panel-strong: rgba(17, 37, 55, .96);
  --line: rgba(111, 163, 190, .20);
  --line-strong: rgba(107, 192, 218, .38);
  --text: #edf6fb;
  --muted: #91aabd;
  --cyan: #71d5e8;
  --blue: #69a9ff;
  --mint: #7ce0bd;
  --amber: #e6bd7a;
}
html, body, [class*="css"] { font-family: 'Manrope', sans-serif; color: var(--text); }
.stApp {
  background:
    radial-gradient(ellipse at 78% 0%, rgba(29, 115, 145, .20) 0, transparent 34%),
    radial-gradient(ellipse at 3% 28%, rgba(45, 75, 135, .17) 0, transparent 34%),
    linear-gradient(145deg, #060d16 0%, #0a1724 52%, #07111b 100%);
  color: var(--text);
}
.stApp:before {
  content: "";
  position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background-image:
    linear-gradient(rgba(129, 184, 206, .035) 1px, transparent 1px),
    linear-gradient(90deg, rgba(129, 184, 206, .035) 1px, transparent 1px);
  background-size: 44px 44px;
  mask-image: linear-gradient(to bottom, rgba(0,0,0,.55), transparent 86%);
}
[data-testid="stHeader"] { background: rgba(5, 13, 22, .70); backdrop-filter: blur(18px); }
[data-testid="stMainBlockContainer"], .main .block-container {
  position: relative; z-index: 1; max-width: 1580px;
  padding-top: 1.35rem; padding-bottom: 3rem;
}
.block-container { max-width: 1580px; }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(12, 28, 43, .98), rgba(7, 17, 28, .99));
  border-right: 1px solid var(--line-strong);
  box-shadow: 12px 0 40px rgba(0,0,0,.18);
}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
  font-family: 'Space Grotesk', sans-serif; letter-spacing: -.025em;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .8rem; }
[data-testid="stMetric"] {
  background: linear-gradient(145deg, rgba(20, 43, 62, .92), rgba(9, 22, 35, .96));
  border: 1px solid var(--line-strong); border-radius: 17px;
  padding: 15px 17px; box-shadow: 0 12px 32px rgba(0,0,0,.18);
}
[data-testid="stMetricLabel"] { color: #a0bacb; font-size: .78rem; font-weight: 700; letter-spacing: .025em; }
[data-testid="stMetricValue"] {
  color: #f0fbff; font-family: 'IBM Plex Mono', monospace;
  font-size: clamp(1.25rem, 2vw, 1.8rem); font-variant-numeric: tabular-nums;
}
[data-testid="stMetricDelta"] { font-family: 'IBM Plex Mono', monospace; }
.stTabs [data-baseweb="tab-list"] {
  display: flex; gap: 6px; background: rgba(10, 24, 37, .88);
  border: 1px solid var(--line); padding: 6px; border-radius: 16px;
  overflow-x: auto; scrollbar-width: thin;
}
.stTabs [data-baseweb="tab"] {
  min-height: 43px; height: auto; flex: 0 0 auto; color: #a8bdcc;
  border-radius: 11px; padding: 8px 14px; font-weight: 700;
  transition: background .18s ease, color .18s ease;
}
.stTabs [aria-selected="true"] {
  background: linear-gradient(135deg, rgba(39, 104, 133, .80), rgba(28, 65, 93, .92)) !important;
  color: #f2fcff !important; box-shadow: inset 0 0 0 1px rgba(121, 212, 232, .20);
}
.stButton > button, .stDownloadButton > button {
  border-radius: 12px; border: 1px solid rgba(111, 197, 220, .42);
  background: linear-gradient(135deg, #1c5b76, #173c58 65%, #163149);
  color: #f3fbff; font-weight: 800; letter-spacing: .025em;
  min-height: 43px; box-shadow: 0 8px 22px rgba(0,0,0,.16);
  transition: transform .16s ease, border-color .16s ease, filter .16s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #8de5f2; color: white; filter: brightness(1.12); transform: translateY(-1px);
}
.stButton > button:focus, .stDownloadButton > button:focus { box-shadow: 0 0 0 2px rgba(113,213,232,.24); }
.stSelectbox div[data-baseweb="select"] > div,
.stDateInput div[data-baseweb="input"], .stNumberInput div[data-baseweb="input"],
.stTextInput div[data-baseweb="input"] {
  background: rgba(8, 20, 32, .82); border-color: var(--line-strong); border-radius: 11px;
}
div[data-testid="stDataFrame"] {
  border: 1px solid var(--line); border-radius: 14px;
  overflow: hidden; background: rgba(9, 21, 33, .72);
}
section[data-testid="stExpander"] {
  border: 1px solid var(--line); border-radius: 14px;
  background: rgba(10, 23, 36, .70); overflow: hidden;
}
section[data-testid="stExpander"] summary { color: #d8e9f3; font-weight: 700; }
div[data-testid="stAlert"] { border-radius: 13px; border: 1px solid var(--line); }
[data-testid="stProgress"] > div > div { background: linear-gradient(90deg, #48a9cb, #83e0d0); border-radius: 999px; }
hr { border-color: rgba(119, 170, 197, .18); }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; letter-spacing: -.035em; }
h2 { color: #eaf7fc; }
.hero {
  position: relative; isolation: isolate; overflow: hidden;
  display: flex; align-items: center; justify-content: space-between; gap: 24px;
  padding: clamp(22px, 3vw, 34px); margin-bottom: 12px;
  border: 1px solid rgba(103, 191, 218, .37); border-radius: 23px;
  background:
    radial-gradient(circle at 78% 20%, rgba(65, 175, 202, .20), transparent 27%),
    linear-gradient(112deg, rgba(19, 65, 88, .98), rgba(11, 34, 52, .98) 57%, rgba(8, 23, 37, .99));
  box-shadow: 0 20px 55px rgba(0,0,0,.27), inset 0 1px 0 rgba(255,255,255,.045);
}
.hero:after {
  content: ""; position: absolute; z-index: -1; width: 230px; height: 230px;
  right: 12%; top: -118px; border: 1px solid rgba(133, 224, 239, .23);
  border-radius: 50%; box-shadow: 0 0 0 22px rgba(133,224,239,.035),
  0 0 0 48px rgba(133,224,239,.025), 0 0 68px rgba(72,184,220,.15);
}
.hero-content { min-width: 0; }
.hero-kicker, .section-kicker {
  color: var(--cyan); font-family: 'IBM Plex Mono', monospace;
  font-size: 10px; letter-spacing: .17em; text-transform: uppercase;
}
.hero-title {
  font-family: 'Space Grotesk', sans-serif; font-size: clamp(25px, 4vw, 39px);
  font-weight: 700; line-height: 1.1; letter-spacing: -.055em; margin: 8px 0;
}
.hero-sub { color: #b4cad7; font-size: 13px; line-height: 1.6; max-width: 760px; }
.hero-telemetry {
  flex: 0 0 auto; min-width: 155px; padding: 15px 17px;
  border: 1px solid rgba(139, 212, 231, .23); border-radius: 15px;
  background: rgba(4, 18, 30, .42); backdrop-filter: blur(8px);
}
.hero-telemetry-value {
  font-family: 'IBM Plex Mono', monospace; font-size: 24px;
  color: #c7f5fb; letter-spacing: -.04em;
}
.hero-telemetry-label { color: #95b5c7; font-size: 10px; letter-spacing: .12em; text-transform: uppercase; margin-top: 3px; }
.hero-chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 22px; }
.hero-chip {
  border: 1px solid rgba(105, 167, 197, .24); background: rgba(13, 31, 46, .78);
  color: #abc8d7; padding: 7px 11px; border-radius: 999px;
  font-family: 'IBM Plex Mono', monospace; font-size: 9px; letter-spacing: .08em;
}
.result-state {
  display: flex; align-items: center; gap: 9px; padding: 11px 14px; margin: 3px 0 13px;
  border-radius: 12px; border: 1px solid var(--line);
  background: rgba(11, 26, 40, .76); color: #b3c9d6; font-size: 12px;
}
.result-state.valid { border-color: rgba(124,224,189,.34); background: rgba(26,69,62,.24); color: #b6ecd9; }
.result-state-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--amber); box-shadow: 0 0 12px currentColor; flex: 0 0 auto; }
.result-state.valid .result-state-dot { background: var(--mint); }
.result-outcome-label {
  color: #9db8c9; font-family: 'IBM Plex Mono', monospace;
  font-size: 10px; text-transform: uppercase; letter-spacing: .1em; margin: 3px 0 7px;
}
.sim-interval-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 230px), 1fr));
  gap: 12px; margin: 12px 0 8px; width: 100%;
}
.sim-interval-card {
  min-width: 0; border: 1px solid var(--line-strong); border-radius: 16px;
  background: linear-gradient(145deg, rgba(20,43,62,.94), rgba(9,21,34,.96));
  padding: 14px 15px; box-shadow: 0 8px 24px rgba(0,0,0,.13);
}
.sim-interval-title { color: #9ab3c6; font-size: 12px; margin-bottom: 11px; }
.sim-interval-values { display: grid; grid-template-columns: minmax(0,1fr) minmax(0,1fr); gap: 12px; }
.sim-interval-value { min-width: 0; }
.sim-interval-tag { display: block; color: #6fa8c5; font-family: 'IBM Plex Mono', monospace; font-size: 10px; margin-bottom: 4px; }
.sim-interval-number {
  display: block; color: #e8f7ff; font-family: 'IBM Plex Mono', monospace;
  font-size: clamp(1.15rem, 4.4vw, 1.7rem); line-height: 1.15;
  white-space: normal; overflow-wrap: anywhere; font-variant-numeric: tabular-nums;
}
.sim-interval-single {
  color: #e8f7ff; font-family: 'IBM Plex Mono', monospace;
  font-size: clamp(1.4rem, 5vw, 1.9rem); white-space: normal;
  overflow-wrap: anywhere; line-height: 1.15;
}
.good { color: #75e0af; font-weight: 800; }
.bad { color: #ff9696; font-weight: 800; }
.small-muted { color: var(--muted); font-size: 12px; }
@media (max-width: 760px) {
  [data-testid="stMainBlockContainer"], .main .block-container { padding: .9rem .8rem 2rem; }
  .hero { align-items: flex-start; flex-direction: column; gap: 15px; border-radius: 18px; }
  .hero-telemetry { min-width: 0; width: 100%; display: flex; align-items: center; justify-content: space-between; }
  .hero-telemetry-value { font-size: 20px; }
  .stTabs [data-baseweb="tab"] { padding: 8px 11px; font-size: 12px; }
  [data-testid="stMetric"] { padding: 12px 13px; }
  .sim-interval-grid { grid-template-columns: minmax(0,1fr); }
}
@media (prefers-reduced-motion: reduce) {
  *, *:before, *:after { transition-duration: .01ms !important; animation-duration: .01ms !important; }
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="hero-content">
    <div class="hero-kicker">Quant workspace · NBA · Free data stack</div>
    <div class="hero-title">NBA EDGE <span style="color:#79d9e8">/</span> Signal Center</div>
    <div class="hero-sub">Centro de análisis prepartido · Modelos combinados · Simulación de escenarios · Probabilidades contrastadas con historial real</div>
  </div>
  <div class="hero-telemetry">
    <div>
      <div class="hero-telemetry-value">48:00</div>
      <div class="hero-telemetry-label">Regulation focus</div>
    </div>
    <div style="text-align:right">
      <div class="hero-telemetry-value" style="font-size:13px;color:#9de5d9">DATA FIRST</div>
      <div class="hero-telemetry-label">No paid feeds</div>
    </div>
  </div>
</div>
<div class="hero-chips">
  <span class="hero-chip">ENSEMBLE · 3 MODELOS</span>
  <span class="hero-chip">CALIBRACIÓN POR MERCADO</span>
  <span class="hero-chip">MONTE CARLO MULTIVARIADO</span>
  <span class="hero-chip">VALIDACIÓN CRONOLÓGICA</span>
  <span class="hero-chip">DATOS GRATUITOS</span>
</div>
""", unsafe_allow_html=True)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cached_team_history(day_iso: str, force: bool = False) -> pd.DataFrame:
    return download_history(date.fromisoformat(day_iso), force=force)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cached_player_history(day_iso: str, force: bool = False) -> pd.DataFrame:
    return download_player_history(date.fromisoformat(day_iso), force=force)


@st.cache_data(ttl=20 * 60, show_spinner=False)
def cached_schedule(day_iso: str, force: bool = False) -> pd.DataFrame:
    return download_schedule(date.fromisoformat(day_iso), force=force)


@st.cache_data(ttl=15 * 60, show_spinner=False)
def cached_injury_report(day_iso: str) -> Tuple[pd.DataFrame, str, str]:
    return fetch_official_injury_report(date.fromisoformat(day_iso))


@st.cache_resource(show_spinner=False)
def cached_engine(rows: pd.DataFrame, day_iso: str) -> NBAEngine:
    return fit_engine(rows, date.fromisoformat(day_iso))


def _load_day_data(day: date, force: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str, str, pd.DataFrame]:
    if force:
        cached_team_history.clear()
        cached_player_history.clear()
        cached_schedule.clear()
        cached_injury_report.clear()
        cached_engine.clear()
    raw = cached_team_history(day.isoformat(), force=force)
    try:
        players_raw = cached_player_history(day.isoformat(), force=force)
        players = prepare_player_history(players_raw)
    except Exception as player_error:
        LOGGER.warning("Player logs no disponibles: %s", player_error)
        players = pd.DataFrame(columns=["GAME_ID", "PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "GAME_DATE", "MIN_NUM",
                                        "PTS", "REB", "AST", "FG3M", "TOV", "BLK", "FGM", "FGA", "FTA", "OREB", "DREB", "FTM"])
    rows = build_team_game_rows(raw, players)
    try:
        schedule = cached_schedule(day.isoformat(), force=force)
    except Exception as schedule_error:
        LOGGER.warning("Calendario no disponible; se permite carga manual: %s", schedule_error)
        schedule = pd.DataFrame(columns=["GAME_ID", "HOME", "AWAY", "STATUS"])
    try:
        report, report_url, report_msg = cached_injury_report(day.isoformat())
    except Exception as injury_error:
        LOGGER.warning("Reporte de lesiones no disponible: %s", injury_error)
        report, report_url, report_msg = pd.DataFrame(columns=["TEAM_ABBREVIATION", "PLAYER_NAME", "Status"]), "", f"Reporte no disponible: {injury_error}. Usá el editor manual."
    return rows, players, schedule, report_url, report_msg, report


def _prepare_injury_editor(
    players: pd.DataFrame, report: pd.DataFrame, team_abbr: str, key: str,
) -> pd.DataFrame:
    table = team_player_table(players, team_abbr, app_day, report)
    table = apply_report_defaults(table, report, team_abbr)
    if table.empty:
        st.warning(f"No hay logs recientes de jugadores para {team_abbr}. Podés cargar manualmente el promedio por partido del jugador clave y marcar OUT/GTD.")
        visible = pd.DataFrame([{
            "Jugador": "", "Min": 0.0, "PTS": 0.0, "REB": 0.0, "AST": 0.0,
            "3PM": 0.0, "TOV": 0.0, "BLK": 0.0, "Status": "Activo",
        }])
        edited = st.data_editor(
            visible, key=key, hide_index=True, use_container_width=True, num_rows="dynamic",
            column_config={
                "Jugador": st.column_config.TextColumn(required=False),
                "Min": st.column_config.NumberColumn(min_value=0.0, max_value=48.0, step=0.5),
                "PTS": st.column_config.NumberColumn(min_value=0.0, step=0.5),
                "REB": st.column_config.NumberColumn(min_value=0.0, step=0.5),
                "AST": st.column_config.NumberColumn(min_value=0.0, step=0.5),
                "3PM": st.column_config.NumberColumn(min_value=0.0, step=0.5),
                "TOV": st.column_config.NumberColumn(min_value=0.0, step=0.5),
                "BLK": st.column_config.NumberColumn(min_value=0.0, step=0.5),
                "Status": st.column_config.SelectboxColumn(options=["Activo", "OUT", "GTD"], required=True),
            },
        )
        manual = pd.DataFrame({
            "PLAYER_ID": [f"manual_{i}" for i in range(len(edited))],
            "PLAYER_NAME": edited.get("Jugador", pd.Series(dtype=str)).fillna("").astype(str),
            "MIN": pd.to_numeric(edited.get("Min", 0), errors="coerce").fillna(0),
            "PTS": pd.to_numeric(edited.get("PTS", 0), errors="coerce").fillna(0),
            "REB": pd.to_numeric(edited.get("REB", 0), errors="coerce").fillna(0),
            "AST": pd.to_numeric(edited.get("AST", 0), errors="coerce").fillna(0),
            "FG3M": pd.to_numeric(edited.get("3PM", 0), errors="coerce").fillna(0),
            "TOV": pd.to_numeric(edited.get("TOV", 0), errors="coerce").fillna(0),
            "BLK": pd.to_numeric(edited.get("BLK", 0), errors="coerce").fillna(0),
            "Status": edited.get("Status", pd.Series(["Activo"] * len(edited))).fillna("Activo"),
        })
        manual = manual.loc[manual["PLAYER_NAME"].str.strip() != ""].reset_index(drop=True)
        manual["TEAM_ABBREVIATION"] = normalize_team_abbreviation(team_abbr)
        manual["HAS_HISTORY"] = True
        manual["Motivo"] = ""
        manual["USAGE_PROXY"] = 0.0
        return manual

    visible = table[["PLAYER_NAME", "MIN", "PTS", "REB", "AST", "FG3M", "TOV", "BLK",
                     "USAGE_PROXY", "HAS_HISTORY", "Motivo", "Status"]].copy()
    visible["Datos"] = np.where(visible.pop("HAS_HISTORY").fillna(False).astype(bool),
                               "Historial", "Sin historial")
    visible["Motivo"] = visible["Motivo"].fillna("")
    visible = visible.round(1)
    visible = visible.rename(columns={"PLAYER_NAME": "Jugador", "MIN": "Min", "PTS": "PTS", "REB": "REB",
                                      "AST": "AST", "FG3M": "3PM", "TOV": "TOV", "BLK": "BLK",
                                      "USAGE_PROXY": "Uso proxy"})
    edited = st.data_editor(
        visible, key=key, hide_index=True, use_container_width=True, num_rows="fixed",
        column_config={
            "Jugador": st.column_config.TextColumn(disabled=True),
            "Min": st.column_config.NumberColumn(format="%.1f", disabled=True),
            "Uso proxy": st.column_config.NumberColumn(format="%.1f", disabled=True),
            "Datos": st.column_config.TextColumn(disabled=True),
            "Motivo": st.column_config.TextColumn(disabled=True),
            "Status": st.column_config.SelectboxColumn(options=["Activo", "OUT", "GTD"], required=True),
        },
    )
    merged = table.copy()
    merged["TEAM_ABBREVIATION"] = normalize_team_abbreviation(team_abbr)
    status_by_name = {
        normalize_player_name(name): status
        for name, status in zip(edited["Jugador"], edited["Status"])
    }
    merged["Status"] = merged["PLAYER_NAME"].map(
        lambda name: status_by_name.get(normalize_player_name(name), "Activo")
    )
    return merged


def _is_pregame_status(status: Any) -> bool:
    text = str(status or "").strip().lower()
    if not text:
        return True
    if any(token in text for token in ["final", "in progress", "halftime", "half time", "end of"]):
        return False
    if re.search(r"\bq[1-4]\b|\bot\d*\b", text):
        return False
    return True


def build_best_picks_by_game(predictions: List[dict]) -> Dict[str, List[dict]]:
    """Devuelve el mejor candidato disponible de cada mercado dentro de cada partido.

    Las líneas son referencias calculadas por el modelo; no son cuotas ni líneas
    publicadas por una casa de apuestas.
    """
    result: Dict[str, List[dict]] = {}
    player_market_categories = {
        "Puntos": "Puntos de jugador",
        "Asistencias": "Asistencias de jugador",
        "Rebotes": "Rebotes de jugador",
        "Tapones": "Tapones de jugador",
        "Robos": "Robos de jugador",
        "Dobles anotados": "Dobles anotados por jugador",
        "Triples anotados": "Triples de jugador",
        "Tiros de campo anotados": "Tiros de campo de jugador",
        "Tiros libres anotados": "Tiros libres de jugador",
        "Pérdidas": "Pérdidas de jugador",
        "Rebotes ofensivos": "Rebotes ofensivos de jugador",
        "Rebotes defensivos": "Rebotes defensivos de jugador",
        "Puntos + Rebotes + Asistencias": "PRA de jugador",
        "Puntos + Rebotes": "Puntos + Rebotes de jugador",
        "Puntos + Asistencias": "Puntos + Asistencias de jugador",
        "Rebotes + Asistencias": "Rebotes + Asistencias de jugador",
        "Robos + Tapones": "Robos + Tapones de jugador",
    }
    team_category = {
        "PTS": "Puntos de equipo",
        "REB": "Rebotes de equipo",
        "OREB": "Rebotes ofensivos de equipo",
        "DREB": "Rebotes defensivos de equipo",
        "AST": "Asistencias de equipo",
        "FG3M": "Triples de equipo",
        "TOV": "Pérdidas de equipo",
        "BLK": "Tapones de equipo",
        "FTM": "Tiros libres de equipo",
        "FGM": "Tiros de campo de equipo",
        "PF": "Faltas de equipo",
    }
    for prediction in predictions:
        matchup = f"{prediction['home_name']} vs. {prediction['away_name']}"
        candidates: Dict[str, dict] = {}

        def add_candidate(category: str, selection: str, line: str, probability: float,
                          basis: str, calibrated: bool = False,
                          adjustment_validated: bool = False) -> None:
            if not np.isfinite(probability):
                return
            row = {
                "Mercado": category,
                "Selección": selection,
                "Línea modelo": line,
                "Probabilidad (%)": float(probability) * 100.0,
                "Base": basis,
                "Estado": (
                    "Candidato destacado · calibrado" if calibrated and probability >= 0.58
                    else "Candidato destacado · ajuste validado" if adjustment_validated and probability >= 0.58
                    else "Sin ventaja clara" if calibrated or adjustment_validated
                    else "Exploratorio · sin ajuste validado"
                ),
            }
            current = candidates.get(category)
            if current is None or row["Probabilidad (%)"] > current["Probabilidad (%)"]:
                candidates[category] = row

        # Ganador final (la NBA no liquida un empate).
        home_probability = float(prediction.get("home_win_prob", 0.5))
        away_probability = float(prediction.get("away_win_prob", 1.0 - home_probability))
        winner = prediction["home_name"] if home_probability >= away_probability else prediction["away_name"]
        winner_calibrated = "margin" in prediction.get("probability_calibrators", {})
        winner_adjustment_validated = "margin" in set(prediction.get("probability_shrink_keys", []))
        winner_basis = (
            "Probabilidad calibrada y validada en backtest" if winner_calibrated
            else "Ajuste conservador validado en backtest" if winner_adjustment_validated
            else "Probabilidad simulada sin ajuste validado"
        )
        add_candidate(
            "Ganador del partido", winner, "Ganador final",
            max(home_probability, away_probability), winner_basis,
            calibrated=winner_calibrated,
            adjustment_validated=winner_adjustment_validated,
        )

        # Hándicap del modelo: línea justa en .5 y frecuencia de cobertura simulada.
        try:
            home_line_text, away_line_text = format_matchup_handicap_lines(
                float(prediction["home_prediction"]["PTS"]) - float(prediction["away_prediction"]["PTS"])
            )
            margin = np.asarray(prediction["simulations"]["margin"], dtype=float)
            home_cover_raw = float(np.mean(margin + float(home_line_text) > 0))
            away_cover_raw = float(np.mean(-margin + float(away_line_text) > 0))
            calibrators = prediction.get("probability_calibrators", {})
            sample_size = _effective_probability_sample(prediction, "margin")
            home_cover, _, _ = calibrate_settlement_probabilities(
                calibrators, "margin", home_cover_raw, 0.0, 1.0 - home_cover_raw,
                higher_is_win=True, effective_sample_size=sample_size,
            )
            away_cover, _, _ = calibrate_settlement_probabilities(
                calibrators, "margin", away_cover_raw, 0.0, 1.0 - away_cover_raw,
                higher_is_win=False, effective_sample_size=sample_size,
            )
            handicap_options = [
                (prediction["home_name"], float(home_line_text), home_cover),
                (prediction["away_name"], float(away_line_text), away_cover),
            ]
            best_handicap = max(handicap_options, key=lambda item: item[2])
            handicap_calibrated = "margin" in calibrators
            handicap_adjustment_validated = "margin" in set(prediction.get("probability_shrink_keys", []))
            add_candidate(
                "Hándicap", f"{best_handicap[0]} {best_handicap[1]:+.1f}",
                f"{best_handicap[1]:+.1f}", best_handicap[2],
                "Cobertura calibrada" if handicap_calibrated
                else "Cobertura con ajuste conservador validado" if handicap_adjustment_validated
                else "Cobertura simulada sin ajuste validado",
                calibrated=handicap_calibrated,
                adjustment_validated=handicap_adjustment_validated,
            )
        except (KeyError, TypeError, ValueError):
            pass

        # Mercados de equipo: total del partido, puntos por lado y estadísticas.
        market_specs = [
            ("Total de puntos del partido", "total", prediction["simulations"]["total_points"],
             prediction["total_prediction"]["PTS"], "total_pts", "PTS"),
            ("Puntos de equipo", "home", prediction["simulations"]["home"]["PTS"],
             prediction["home_prediction"]["PTS"], "team_pts", "PTS"),
            ("Puntos de equipo", "away", prediction["simulations"]["away"]["PTS"],
             prediction["away_prediction"]["PTS"], "team_pts", "PTS"),
        ]
        for stat, category in team_category.items():
            if stat == "PTS":
                continue
            for scope, team_name in (("total", "Ambos equipos"), ("home", prediction["home_name"]),
                                     ("away", prediction["away_name"])):
                sim_scope = "total" if scope == "total" else scope
                values = prediction["simulations"].get(sim_scope, {}).get(stat)
                projected = prediction["total_prediction" if scope == "total" else f"{scope}_prediction"].get(stat)
                if values is None or projected is None:
                    continue
                market_key = f"stat_total_{stat}" if scope == "total" else f"stat_team_{stat}"
                market_specs.append((
                    f"{category} · {team_name}", scope, values, projected, market_key, stat
                ))

        for category, scope, values, projected, calibration_key, stat in market_specs:
            try:
                pick = best_over_under_pick(
                    values, float(projected),
                    prediction.get("probability_calibrators", {}), calibration_key,
                    effective_sample_size=_effective_probability_sample(prediction, calibration_key),
                )
                if category == "Total de puntos del partido":
                    selection = f"{pick['label']} total"
                elif category == "Puntos de equipo":
                    team_name = prediction["home_name"] if scope == "home" else prediction["away_name"]
                    selection = f"{pick['label']} {team_name}"
                else:
                    selection = f"{pick['label']} · {category.split(' · ')[-1]}"
                add_candidate(
                    category, selection, f"{float(pick['line']):.1f}",
                    float(pick["p_win"]),
                    "Calibración histórica validada" if calibration_key in prediction.get("probability_calibrators", {})
                    else "Ajuste conservador validado" if calibration_key in set(prediction.get("probability_shrink_keys", []))
                    else "Simulación sin ajuste validado",
                    calibrated=calibration_key in prediction.get("probability_calibrators", {}),
                    adjustment_validated=calibration_key in set(prediction.get("probability_shrink_keys", [])),
                )
            except (KeyError, TypeError, ValueError):
                continue

        # Mejor línea de jugador por cada tipo de estadística, dentro del partido.
        player_lines = prediction.get("player_prop_lines")
        if player_lines is not None and not player_lines.empty:
            for stat_label, category in player_market_categories.items():
                rows = player_lines.loc[player_lines["Estadística"].eq(stat_label)].copy()
                if rows.empty:
                    continue
                # La selección automática exige al menos cinco apariciones recientes
                # y excluye GTD; los demás mercados siguen visibles en la tabla completa.
                rows["Muestra (PJ)"] = pd.to_numeric(rows["Muestra (PJ)"], errors="coerce")
                rows = rows.loc[
                    rows["Muestra (PJ)"].ge(5)
                    & ~rows["Estado"].astype(str).str.contains("GTD", case=False, na=False)
                ].copy()
                if rows.empty:
                    continue
                # Comparar jugadores en la línea central del modelo, no en la línea
                # extrema con el porcentaje más alto (que suele ser trivial).
                rows["__target_line"] = rows["Proyección"].map(half_point_line)
                rows["__line_distance"] = (rows["Línea"] - rows["__target_line"]).abs()
                rows["__best_probability"] = rows[["Más (%)", "Menos (%)"]].max(axis=1)
                rows["__side"] = np.where(rows["Más (%)"] >= rows["Menos (%)"], "MÁS", "MENOS")
                best = rows.sort_values(
                    ["__line_distance", "__best_probability"], ascending=[True, False]
                ).iloc[0]
                selection = (
                    f"{best['__side']} · {best['Jugador']} ({best['Equipo']})"
                )
                status = str(best.get("Estado", "Activo"))
                is_gtd = "GTD" in status.upper()
                if is_gtd:
                    selection += " · GTD"
                calibrated = "Histórica" in str(best.get("Calibración", ""))
                add_candidate(
                    category, selection, f"{float(best['Línea']):.1f}",
                    float(best["__best_probability"]) / 100.0,
                    "Prop individual calibrada con historial" if calibrated
                    else "Prop individual con ajuste conservador",
                    calibrated=calibrated,
                )

        result[matchup] = sorted(
            candidates.values(), key=lambda item: item["Mercado"].casefold()
        )
    return result


def _prediction_table(preds: List[dict]) -> pd.DataFrame:
    records = []
    for p in preds:
        h, a, t = p["home_prediction"], p["away_prediction"], p["total_prediction"]
        records.append({
            "Partido": f"{p['home_name']} vs {p['away_name']}",
            "P(Local)": p["home_win_prob"], "P(Visita)": p["away_win_prob"],
            "Hándicap local · línea .5": format_matchup_handicap_lines(float(h["PTS"]) - float(a["PTS"]))[0],
            "Hándicap visitante · línea .5": format_matchup_handicap_lines(float(h["PTS"]) - float(a["PTS"]))[1],
            "Puntos local": h["PTS"], "Puntos visita": a["PTS"], "Total puntos": t["PTS"],
            "REB local": h["REB"], "REB visita": a["REB"],
            "AST local": h["AST"], "AST visita": a["AST"],
            "3PM local": h["FG3M"], "3PM visita": a["FG3M"],
            "TOV local": h["TOV"], "TOV visita": a["TOV"],
            "P(OT)": p["ot_probability"],
        })
    return pd.DataFrame(records)


def _market_metric_for_calculator(market: str, stat: str, team: str) -> str:
    if market == "moneyline": return "Moneyline"
    if market == "spread": return "Hándicap (línea 0)"
    if market in ("winner_total",): return "Total puntos"
    if market == "parity": return "Total puntos"
    if stat == "PTS": return "Total puntos" if team == "total" else "Puntos por equipo"
    return {"REB": "Rebotes", "AST": "Asistencias", "FG3M": "Triples", "TOV": "Pérdidas", "BLK": "Tapones"}.get(stat, "Total puntos")




# =============================================================================
# SELECCIÓN PRINCIPAL: UN SOLO PICK POR PARTIDO CON FILTRO DE CUOTA JUSTA
# =============================================================================

BEST_PICK_MIN_PROBABILITY = 0.65
BEST_PICK_MAX_PROBABILITY = 1.0 / 1.40
BEST_PICK_MIN_BOOK_ODDS = 1.40


def _best_pick_candidate(
    candidates: list[dict],
    matchup: str,
    market: str,
    selection: str,
    model_line: str,
    probability: float,
    basis: str,
    sample_size: float = 0.0,
    validated: bool = False,
) -> None:
    """Agrega solo picks cuya cuota justa matemática sea >= 1.40."""
    try:
        p = float(probability)
    except (TypeError, ValueError):
        return
    if not np.isfinite(p) or not (
        BEST_PICK_MIN_PROBABILITY <= p <= BEST_PICK_MAX_PROBABILITY
    ):
        return
    fair_odds = 1.0 / p
    # Para que el precio ofrecido tenga al menos 5% de EV estimado,
    # debe superar la cuota justa por un margen del 5%.
    minimum_odds = max(BEST_PICK_MIN_BOOK_ODDS, fair_odds * 1.05)
    candidates.append({
        "Partido": matchup,
        "Mercado": market,
        "Selección": selection,
        "Línea modelo": model_line,
        "Probabilidad (%)": p * 100.0,
        "Cuota justa modelo": fair_odds,
        "Cuota mínima a buscar": minimum_odds,
        "Base estadística": basis,
        "Muestra": float(sample_size) if np.isfinite(float(sample_size or 0)) else 0.0,
        "__validated": bool(validated),
    })


def _candidate_half_point_lines(values: np.ndarray) -> np.ndarray:
    """Líneas .5 en la zona central de la distribución, sin extremos triviales."""
    samples = np.asarray(values, dtype=float).reshape(-1)
    samples = samples[np.isfinite(samples)]
    if len(samples) < 500:
        return np.asarray([], dtype=float)
    q25, q75 = np.quantile(samples, [0.25, 0.75])
    first = np.floor(float(q25) * 2.0) / 2.0
    last = np.ceil(float(q75) * 2.0) / 2.0
    if last < first:
        return np.asarray([], dtype=float)
    return np.arange(first, last + 0.251, 0.5, dtype=float)


def build_best_pick_per_game(predictions: List[dict]) -> Dict[str, Optional[dict]]:
    """Selecciona un único pick por partido entre mercados de equipo y jugador.

    El filtro evita picks con cuota justa inferior a 1.40. La cuota justa es
    1 / probabilidad del modelo; nunca se presenta como una cuota real de Ganamos VIP.
    """
    output: Dict[str, Optional[dict]] = {}
    team_stats = ["REB", "OREB", "DREB", "AST", "FG3M", "TOV", "BLK", "FTM", "FGM", "PF"]
    team_stat_labels = {
        "REB": "Rebotes", "OREB": "Rebotes ofensivos", "DREB": "Rebotes defensivos",
        "AST": "Asistencias", "FG3M": "Triples", "TOV": "Pérdidas",
        "BLK": "Tapones", "FTM": "Tiros libres", "FGM": "Tiros de campo",
        "PF": "Faltas",
    }

    for prediction in predictions:
        home_name = prediction["home_name"]
        away_name = prediction["away_name"]
        matchup = f"{home_name} vs. {away_name}"
        candidates: list[dict] = []
        calibrators = prediction.get("probability_calibrators", {})
        shrink_keys = set(prediction.get("probability_shrink_keys", []))

        # Ganador final: solo entra si su probabilidad y cuota justa están en rango.
        home_win = float(prediction.get("home_win_prob", 0.5))
        away_win = float(prediction.get("away_win_prob", 1.0 - home_win))
        winner_calibrated = "margin" in calibrators
        winner_adjusted = "margin" in shrink_keys
        for team_name, probability in ((home_name, home_win), (away_name, away_win)):
            _best_pick_candidate(
                candidates, matchup, "Ganador final", team_name, "Ganador",
                probability,
                "Calibración histórica" if winner_calibrated
                else "Ajuste conservador validado" if winner_adjusted
                else "Simulación sin ajuste validado",
                prediction.get("backtest_games", 0),
                winner_calibrated or winner_adjusted,
            )

        # Resultado a 48 minutos: empate significa empate reglamentario, no final.
        result_options = [
            (f"Gana {home_name} (48 min)", prediction.get("regulation_home_win_prob", 0.0)),
            ("Empate a 48 minutos", prediction.get("regulation_draw_prob", 0.0)),
            (f"Gana {away_name} (48 min)", prediction.get("regulation_away_win_prob", 0.0)),
        ]
        for selection, probability in result_options:
            _best_pick_candidate(
                candidates, matchup, "Resultado a 48 minutos", selection, "3 vías",
                float(probability),
                str(prediction.get("regulation_result_method", "Simulación reglamentaria")),
                prediction.get("regulation_result_sample_size", 0),
                bool(prediction.get("regulation_result_calibrated", False)),
            )

        # Hándicap alternativo: recorre líneas .5 alrededor del margen simulado.
        try:
            margin = np.asarray(prediction["simulations"]["margin"], dtype=float)
            margin = margin[np.isfinite(margin)]
            margin_lines = _candidate_half_point_lines(margin)
            margin_n = _effective_probability_sample(prediction, "margin")
            margin_validated = "margin" in calibrators or "margin" in shrink_keys
            for home_handicap in margin_lines:
                raw_home = float(np.mean(margin + home_handicap > 0))
                raw_away = float(np.mean(-margin - home_handicap > 0))
                p_home, _, p_away = calibrate_settlement_probabilities(
                    calibrators, "margin", raw_home, 0.0, raw_away,
                    higher_is_win=True, effective_sample_size=margin_n,
                )
                _best_pick_candidate(
                    candidates, matchup, "Hándicap",
                    f"{home_name} {home_handicap:+.1f}",
                    f"{home_handicap:+.1f}", p_home,
                    "Cobertura de margen calibrada" if "margin" in calibrators
                    else "Cobertura simulada; ajuste validado" if "margin" in shrink_keys
                    else "Cobertura simulada sin ajuste validado",
                    margin_n, margin_validated,
                )
                _best_pick_candidate(
                    candidates, matchup, "Hándicap",
                    f"{away_name} {-home_handicap:+.1f}",
                    f"{-home_handicap:+.1f}", p_away,
                    "Cobertura de margen calibrada" if "margin" in calibrators
                    else "Cobertura simulada; ajuste validado" if "margin" in shrink_keys
                    else "Cobertura simulada sin ajuste validado",
                    margin_n, margin_validated,
                )
        except (KeyError, TypeError, ValueError):
            pass

        # Mercados de puntos, total del partido y estadísticas de ambos equipos.
        market_specs: list[tuple[str, np.ndarray, float, str, float]] = []
        sims = prediction.get("simulations", {})
        home_sims = sims.get("home", {})
        away_sims = sims.get("away", {})
        total_sims = sims.get("total", {})
        if sims.get("total_points") is not None:
            market_specs.append((
                "Total de puntos del partido",
                np.asarray(sims["total_points"], dtype=float),
                float(prediction["total_prediction"]["PTS"]),
                "total_pts", _effective_probability_sample(prediction, "total_pts"),
            ))
        for scope, team_name, scope_sims, projection_key in (
            ("home", home_name, home_sims, "home_prediction"),
            ("away", away_name, away_sims, "away_prediction"),
        ):
            if scope_sims.get("PTS") is not None:
                market_specs.append((
                    f"Puntos de {team_name}", np.asarray(scope_sims["PTS"], dtype=float),
                    float(prediction[projection_key]["PTS"]), "team_pts",
                    _effective_probability_sample(prediction, "team_pts"),
                ))
        for stat in team_stats:
            for scope, team_name, scope_sims, projection_key in (
                ("total", "Ambos equipos", total_sims, "total_prediction"),
                ("home", home_name, home_sims, "home_prediction"),
                ("away", away_name, away_sims, "away_prediction"),
            ):
                values = scope_sims.get(stat)
                projected = prediction.get(projection_key, {}).get(stat)
                if values is None or projected is None:
                    continue
                key = f"stat_total_{stat}" if scope == "total" else f"stat_team_{stat}"
                label = team_stat_labels.get(stat, stat)
                market_specs.append((
                    f"{label} · {team_name}", np.asarray(values, dtype=float),
                    float(projected), key, _effective_probability_sample(prediction, key),
                ))

        for market, values, projected, calibration_key, effective_n in market_specs:
            lines = _candidate_half_point_lines(values)
            if not len(lines):
                continue
            validated = calibration_key in calibrators or calibration_key in shrink_keys
            for line in lines:
                samples = np.asarray(values, dtype=float)
                samples = samples[np.isfinite(samples)]
                raw_over = float(np.mean(samples > line))
                raw_push = float(np.mean(np.isclose(samples, line)))
                raw_under = float(np.mean(samples < line))
                p_over, _, p_under = calibrate_settlement_probabilities(
                    calibrators, calibration_key, raw_over, raw_push, raw_under,
                    higher_is_win=True, effective_sample_size=effective_n,
                )
                basis = (
                    "Calibración histórica validada" if calibration_key in calibrators
                    else "Ajuste conservador validado" if calibration_key in shrink_keys
                    else "Simulación sin ajuste validado"
                )
                _best_pick_candidate(
                    candidates, matchup, market, "MÁS", f"{line:.1f}",
                    p_over, basis, effective_n, validated,
                )
                _best_pick_candidate(
                    candidates, matchup, market, "MENOS", f"{line:.1f}",
                    p_under, basis, effective_n, validated,
                )

        # Todos los mercados individuales disponibles: cada jugador, estadística y línea.
        player_lines = prediction.get("player_prop_lines")
        if player_lines is not None and not player_lines.empty:
            player_rows = player_lines.copy()
            for numeric_col in ("Muestra (PJ)", "Muestra efectiva", "Más (%)", "Menos (%)", "Línea"):
                player_rows[numeric_col] = pd.to_numeric(player_rows[numeric_col], errors="coerce")
            player_rows = player_rows.loc[
                player_rows["Muestra (PJ)"].ge(5)
                & player_rows["Muestra efectiva"].ge(3.5)
                & ~player_rows["Estado"].astype(str).str.contains(r"\bGTD\b|\bOUT\b", case=False, na=False)
            ]
            for _, row in player_rows.iterrows():
                stat_label = str(row.get("Estadística", "Estadística"))
                player_name = str(row.get("Jugador", ""))
                team_code = str(row.get("Equipo", ""))
                calibrated = "Histórica" in str(row.get("Calibración", ""))
                basis = (
                    "Prop individual con calibración histórica"
                    if calibrated else "Prop individual con ajuste conservador"
                )
                for side, column in (("MÁS", "Más (%)"), ("MENOS", "Menos (%)")):
                    _best_pick_candidate(
                        candidates, matchup, f"{stat_label} · jugador",
                        f"{side} · {player_name} ({team_code})",
                        f"{float(row['Línea']):.1f}",
                        float(row[column]) / 100.0,
                        basis, float(row["Muestra efectiva"]), calibrated,
                    )

        if not candidates:
            output[matchup] = None
            continue

        candidates.sort(
            key=lambda item: (
                item["Probabilidad (%)"],
                item["__validated"],
                item["Muestra"],
            ),
            reverse=True,
        )
        best = dict(candidates[0])
        best.pop("__validated", None)
        output[matchup] = best

    return output


# =============================================================================
# REGISTRO PERSISTENTE DE PICKS Y RENDIMIENTO REAL
# =============================================================================

PICK_COLUMNS = ["created_at_art", "game_date_et", "matchup", "market", "selection", "line",
                "odds", "p_win", "p_push", "ev_percent", "grade", "stake", "stake_percent", "result", "profit"]


def load_pick_history() -> pd.DataFrame:
    if not PICKS_FILE.exists():
        return pd.DataFrame(columns=PICK_COLUMNS)
    try:
        df = pd.read_csv(PICKS_FILE)
        for col in PICK_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan
        return df[PICK_COLUMNS]
    except Exception as exc:
        LOGGER.warning("No se pudo leer el registro de picks: %s", exc)
        return pd.DataFrame(columns=PICK_COLUMNS)


def append_pick_record(record: dict) -> None:
    df = load_pick_history()
    row = {c: record.get(c, np.nan) for c in PICK_COLUMNS}
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(PICKS_FILE, index=False)


def settle_pick(index: int, result: str) -> pd.DataFrame:
    df = load_pick_history()
    if index < 0 or index >= len(df):
        raise IndexError("Pick no encontrado.")
    row = df.iloc[index]
    stake = float(row.get("stake", 0) or 0)
    odds = float(row.get("odds", 0) or 0)
    if result == "Ganada":
        profit = stake * (odds - 1.0)
    elif result == "Perdida":
        profit = -stake
    elif result == "Push":
        profit = 0.0
    else:
        raise ValueError("Resultado no válido.")
    df.loc[index, "result"] = result
    df.loc[index, "profit"] = profit
    df.to_csv(PICKS_FILE, index=False)
    return df


# Sidebar configuration
with st.sidebar:
    st.markdown("### CONTROL DEL MODELO")
    app_day = st.date_input("Fecha NBA (ET)", value=nba_default_date(), key="app_day")
    simulations = st.select_slider("Simulaciones Monte Carlo", options=[25_000, 40_000, 60_000, 100_000], value=25_000)
    bankroll = st.number_input("Bankroll", min_value=0.0, value=10000.0, step=500.0)
    refresh = st.button("Actualizar datos NBA", use_container_width=True)
    st.markdown("<div class='section-kicker'>MOTOR CUANTITATIVO</div>", unsafe_allow_html=True)
    st.caption("Datos gratuitos: NBA.com Stats y reporte oficial NBA. Las cuotas se cargan manualmente.")

# Comprobar snapshots locales antes de intentar la carga online/fallback.
_current_season = nba_season_for_day(app_day)
_required_cache_files = [
    _season_cache_file(prefix, season)
    for prefix in ("team_gamelog", "player_gamelog")
    for season in (previous_season(_current_season), _current_season)
]
_missing_cache_files = [path.name for path in _required_cache_files if not path.exists() or path.stat().st_size == 0]
if _missing_cache_files:
    st.warning(
        "CACHÉ NBA LOCAL INCOMPLETA: faltan " + ", ".join(_missing_cache_files) +
        ". La app intentará consultar las fuentes online; verificá el historial cargado antes de usar proyecciones."
    )

# Initialize data bundle
with st.spinner("Descargando/leyendo historiales oficiales y calendario..."):
    try:
        rows, player_rows, schedule_df, injury_url, injury_message, injury_report = _load_day_data(app_day, force=refresh)
        engine = cached_engine(rows, app_day.isoformat())
        data_ready = True
    except Exception as exc:
        data_ready = False
        st.error(f"No se pudo preparar el motor: {exc}")
        if _missing_cache_files:
            st.error(
                "PROYECCIONES BLOQUEADAS: no se pudo construir el motor y faltan snapshots NBA locales. "
                "Ejecutá el workflow 'Update NBA data cache' y confirmá que termine en verde antes de volver a calcular."
            )
        else:
            st.info("La caché local está presente, pero el motor no pudo validarla. Revisá el detalle del error y actualizá los datos NBA.")

if data_ready:
    st.caption(
        f"Historial: {len(rows):,} registros de equipo · {rows['TEAM_ABBREVIATION'].nunique()} equipos · "
        f"Backtest: {engine.backtest_games} partidos en el bloque final reservado · "
        f"Simulaciones: {simulations:,} · Fecha NBA: {app_day.isoformat()}"
    )
    # Transparencia de antigüedad: muestra edad de cachés NBA y zona horaria local.
    cache_status = []
    for label, prefix, season in [("Equipos", "team_gamelog", previous_season(nba_season_for_day(app_day))),
                                  ("Equipos", "team_gamelog", nba_season_for_day(app_day)),
                                  ("Jugadores", "player_gamelog", previous_season(nba_season_for_day(app_day))),
                                  ("Jugadores", "player_gamelog", nba_season_for_day(app_day))]:
        cp = _season_cache_file(prefix, season)
        if cp.exists():
            age = (time.time() - cp.stat().st_mtime) / 3600
            cache_status.append(f"{label} {season}: {age:.1f} h")
    data_min = pd.to_datetime(rows.get("GAME_DATE", pd.Series(dtype=str)), errors="coerce").min()
    data_max = pd.to_datetime(rows.get("GAME_DATE", pd.Series(dtype=str)), errors="coerce").max()
    coverage = f"Cobertura de partidos: {data_min:%d/%m/%Y}–{data_max:%d/%m/%Y}" if pd.notna(data_min) and pd.notna(data_max) else "Cobertura de partidos: sin fechas identificables"
    manifest_path = CACHE_DIR / "manifest.json"
    source_notes = []
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for season_key, meta in sorted(manifest.items()):
                source_notes.append(f"{season_key}: {meta.get('source', 'fuente no identificada')}")
        except Exception:
            source_notes = []
    st.caption("Antigüedad de datos: " + (" · ".join(cache_status) if cache_status else "sin caché local") +
               f" · {coverage} · Fuente: {'; '.join(source_notes) if source_notes else 'no declarada en manifest'} · "
               f"Consulta ART: {datetime.now(ZoneInfo(LOCAL_TZ)).strftime('%d/%m/%Y %H:%M:%S')}")
    st.info("Zonas horarias: la fecha del calendario y del reporte NBA se interpreta en Eastern Time (ET). La hora de consulta y el registro de picks se muestran en Argentina (ART, UTC−3). Verificá siempre la fecha ET cuando un partido sea cerca de la medianoche argentina.")
    pts_ensemble = engine.models.get("PTS")
    if pts_ensemble is not None:
        st.markdown("<div class='section-kicker'>ESTADO DEL MOTOR · ENSEMBLE / CALIBRACIÓN</div>", unsafe_allow_html=True)
        q1, q2, q3 = st.columns(3)
        q1.metric("Modelos independientes", "03")
        q2.metric("Familias calibradas", str(len(engine.calibrator)))
        q3.metric("Partidos de validación", str(engine.backtest_games))
        composition = " · ".join(
            f"{name}: {weight:.0%}" for name, weight in zip(pts_ensemble.names, pts_ensemble.weights)
        )
        st.caption("Ponderación del ensemble para la proyección de puntos: " + composition +
                   ". Los pesos se aprenden en el bloque de calibración y se aplican al modelo de producción.")
    if injury_message:
        if injury_url:
            st.markdown(f"<span class='small-muted'>Lesiones: {injury_message} · <a href='{injury_url}' target='_blank'>Abrir PDF oficial</a></span>", unsafe_allow_html=True)
        else:
            st.warning(injury_message + " Se puede continuar usando el editor manual por equipo.")

    tab_board, tab_value, tab_audit = st.tabs([
        "01 · Pizarra & Top Picks", "02 · Calculadora +EV", "03 · Auditoría & Backtest"
    ])

    # -------------------------------------------------------------------------
    # TAB 1 — PIZARRA DEL DÍA
    # -------------------------------------------------------------------------
    with tab_board:
        left, right = st.columns([1.4, 1])
        with left:
            st.subheader("Partidos de la fecha")
            st.write(f"Se encontraron **{len(schedule_df)}** partidos en el calendario de NBA.com.")
        with right:
            if st.button("Volver a descargar calendario", key="reload_schedule"):
                cached_schedule.clear()
                st.rerun()
        if not schedule_df.empty:
            st.dataframe(schedule_df.rename(columns={"HOME": "Local", "AWAY": "Visitante", "STATUS": "Estado"}),
                         hide_index=True, use_container_width=True)
        else:
            st.info("No se encontraron partidos programados para esta fecha NBA. Podés seleccionar un partido manualmente.")

        # Manual matchup entry remains available even if Scoreboard fails or returns no games.
        all_teams = sorted([t["full_name"] for t in TEAM_LIST])
        with st.expander("Agregar un partido manualmente", expanded=schedule_df.empty):
            mc1, mc2 = st.columns(2)
            manual_home = mc1.selectbox("Equipo local", all_teams, key="manual_home")
            manual_away = mc2.selectbox("Equipo visitante", all_teams, index=1, key="manual_away")
            if st.button("Agregar partido", key="add_manual_match"):
                if manual_home == manual_away:
                    st.error("Elegí dos equipos distintos.")
                else:
                    st.session_state.setdefault("manual_matchups", [])
                    item = (manual_home, manual_away)
                    if item not in st.session_state["manual_matchups"]:
                        st.session_state["manual_matchups"].append(item)
                    st.success("Partido agregado a la pizarra. Recalculá las proyecciones.")

        matchups: List[Tuple[str, str]] = []
        if not schedule_df.empty:
            pregame_rows = schedule_df.loc[schedule_df["STATUS"].map(_is_pregame_status)]
            skipped_live = len(schedule_df) - len(pregame_rows)
            if skipped_live:
                st.warning(f"Se omitieron {skipped_live} partido(s) que ya comenzaron o finalizaron; la pizarra de picks es prepartido.")
            matchups.extend([(r["HOME"], r["AWAY"]) for _, r in pregame_rows.iterrows()])
        matchups.extend(st.session_state.get("manual_matchups", []))
        # remove duplicates preserving order
        matchups = list(dict.fromkeys(matchups))

        edited_injuries: Dict[str, pd.DataFrame] = {}
        if matchups:
            st.subheader("Lesiones y rotación · ajuste antes de simular")
            st.caption("Los estados del PDF oficial se cargan como sugerencia inicial. Podés corregir el estado de cada jugador en la columna Status: OUT = ausencia segura; GTD = 50% de probabilidad de ausencia; Activo = sin penalización.")
            if injury_report.empty:
                st.warning("No se pudo importar el reporte oficial de lesiones. Las plantillas se completan desde los CSV locales cuando hay historial; marcá OUT/GTD directamente en la tabla de cada equipo. Si falta un jugador, agregalo en la fila manual.")
            for match_idx, (home_name, away_name) in enumerate(matchups):
                ht = resolve_team(home_name); at = resolve_team(away_name)
                with st.expander(f"{home_name} vs. {away_name} · estado de plantillas", expanded=False):
                    col_h, col_a = st.columns(2)
                    with col_h:
                        st.markdown(f"**LOCAL · {home_name}**")
                        edited_injuries[f"{match_idx}_H"] = _prepare_injury_editor(
                            player_rows, injury_report, ht["abbreviation"], f"inj_{app_day}_{match_idx}_home"
                        )
                    with col_a:
                        st.markdown(f"**VISITANTE · {away_name}**")
                        edited_injuries[f"{match_idx}_A"] = _prepare_injury_editor(
                            player_rows, injury_report, at["abbreviation"], f"inj_{app_day}_{match_idx}_away"
                        )

            # El resumen muestra un solo cruce a la vez; no mezcla bajas de
            # otros partidos de la pizarra.
            selected_matchup_index = st.selectbox(
                "Partido para revisar el resumen OUT/GTD",
                options=list(range(len(matchups))),
                format_func=lambda idx: f"{matchups[idx][0]} vs. {matchups[idx][1]}",
                key=f"injury_summary_matchup_{app_day}",
            )
            status_df = build_matchup_status_rows(
                edited_injuries, matchups, selected_matchup_index
            )
            if not status_df.empty:
                st.warning("Jugadores OUT/GTD del partido seleccionado:")
                st.dataframe(status_df.round(1), hide_index=True, use_container_width=True)
            else:
                st.info("No hay jugadores OUT/GTD en el partido seleccionado.")
            go = st.button("CALCULAR PROYECCIONES Y TOP CANDIDATOS", type="primary", use_container_width=True)
            if go:
                predictions = []
                with st.spinner(f"Entrenando/ejecutando {simulations:,} simulaciones conjuntas por partido..."):
                    for i, (home_name, away_name) in enumerate(matchups):
                        try:
                            p = predict_match(
                                engine, home_name, away_name, n_simulations=simulations,
                                seed=RANDOM_SEED + i * 101,
                                injury_home=edited_injuries.get(f"{i}_H"),
                                injury_away=edited_injuries.get(f"{i}_A"),
                            )
                            home_props, home_out, home_missing = build_player_prop_lines(
                                player_rows, ht_abbr := resolve_team(home_name)["abbreviation"],
                                app_day, status_rows=edited_injuries.get(f"{i}_H"),
                                n_simulations=min(int(simulations), 12000),
                                seed=RANDOM_SEED + i * 101 + 17,
                                opponent_factors=_player_opponent_factors(engine, resolve_team(away_name)["abbreviation"], ht_abbr),
                            )
                            away_props, away_out, away_missing = build_player_prop_lines(
                                player_rows, resolve_team(away_name)["abbreviation"],
                                app_day, status_rows=edited_injuries.get(f"{i}_A"),
                                n_simulations=min(int(simulations), 12000),
                                seed=RANDOM_SEED + i * 101 + 53,
                                opponent_factors=_player_opponent_factors(engine, ht_abbr, resolve_team(away_name)["abbreviation"]),
                            )
                            p["player_prop_lines"] = pd.concat([home_props, away_props], ignore_index=True)
                            p["player_prop_excluded"] = pd.concat([home_out, away_out], ignore_index=True)
                            p["player_prop_no_data"] = pd.concat([home_missing, away_missing], ignore_index=True)
                            predictions.append(p)
                        except Exception as exc:
                            st.error(f"{home_name} vs {away_name}: {exc}")
                st.session_state["predictions"] = predictions
                st.session_state["prediction_date"] = app_day.isoformat()
                st.session_state["injury_tables"] = edited_injuries
                if predictions:
                    st.success(f"Proyecciones terminadas para {len(predictions)} partido(s).")

        predictions = st.session_state.get("predictions", []) if st.session_state.get("prediction_date") == app_day.isoformat() else []
        if predictions:
            st.divider()
            st.subheader("Top Picks de alta confianza")
            # Sin línea/cuota de la casa no existe un +EV demostrable. Se destacan favoritos-modelo,
            # pero no se etiquetan como apuestas aprobadas.
            candidate_rows = []
            for p in predictions:
                favourite = "Local" if p["home_win_prob"] >= p["away_win_prob"] else "Visitante"
                probability = max(p["home_win_prob"], p["away_win_prob"])
                candidate_rows.append({"Partido": f"{p['home_name']} vs {p['away_name']}",
                                       "Lado favorito del modelo": favourite,
                                       "Probabilidad (%)": probability * 100.0,
                                       "P(OT) (%)": p["ot_probability"] * 100.0,
                                       "Total proyectado": p["total_prediction"]["PTS"],
                                       "Línea total sugerida (.5)": format_recommended_total_line(p["total_prediction"]["PTS"]),
                                       "Estado": "Candidato · falta cuota/línea"})
            candidates = pd.DataFrame(candidate_rows).sort_values("Probabilidad (%)", ascending=False)
            high = candidates.loc[candidates["Probabilidad (%)"] > 58.0]
            if high.empty:
                st.info("No hay favoritos por encima del 58%. El modelo no fuerza picks.")
            else:
                st.dataframe(high, hide_index=True, use_container_width=True,
                             column_config={"Probabilidad (%)": st.column_config.NumberColumn(format="%.1f%%"),
                                            "P(OT) (%)": st.column_config.NumberColumn(format="%.1f%%")})
            st.caption("Los favoritos son candidatos del modelo, no picks +EV aprobados. Sin la cuota y línea reales de tu casa no se puede demostrar valor esperado.")

            st.subheader("Top Picks de estadísticas · Más / Menos")
            stat_pick_rows = []
            for p in predictions:
                market_specs = [
                    ("Puntos totales", "total", p["simulations"]["total_points"], p["total_prediction"]["PTS"], "total_pts", "PTS"),
                    (f"Puntos · {p['home_name']}", "home", p["simulations"]["home"]["PTS"], p["home_prediction"]["PTS"], "team_pts", "PTS"),
                    (f"Puntos · {p['away_name']}", "away", p["simulations"]["away"]["PTS"], p["away_prediction"]["PTS"], "team_pts", "PTS"),
                ]
                for stat in ["REB", "OREB", "DREB", "AST", "FG3M", "TOV", "BLK", "FTM", "FGM", "PF"]:
                    market_specs.extend([
                        (f"{STAT_LABELS.get(stat, stat)} · ambos equipos", "total",
                         p["simulations"]["total"][stat], p["total_prediction"][stat],
                         f"stat_total_{stat}", stat),
                        (f"{STAT_LABELS.get(stat, stat)} · {p['home_name']}", "home",
                         p["simulations"]["home"][stat], p["home_prediction"][stat],
                         f"stat_team_{stat}", stat),
                        (f"{STAT_LABELS.get(stat, stat)} · {p['away_name']}", "away",
                         p["simulations"]["away"][stat], p["away_prediction"][stat],
                         f"stat_team_{stat}", stat),
                    ])
                for market_name, scope, values, projected_mean, calibration_key, stat in market_specs:
                    try:
                        recommendation = best_over_under_pick(
                            values, float(projected_mean),
                            p.get("probability_calibrators", {}), calibration_key,
                            effective_sample_size=_effective_probability_sample(p, calibration_key),
                        )
                    except Exception as pick_error:
                        LOGGER.warning("No se pudo generar Más/Menos para %s: %s", market_name, pick_error)
                        continue
                    probability = float(recommendation["p_win"])
                    calibrated = calibration_key in p.get("probability_calibrators", {})
                    shrink_validated = calibration_key in set(p.get("probability_shrink_keys", []))
                    has_validated_adjustment = calibrated or shrink_validated
                    status = (
                        "Candidato · falta línea/cuota"
                        if has_validated_adjustment and probability >= 0.58
                        else "Sin ventaja clara" if has_validated_adjustment
                        else "Exploratorio · sin ajuste validado"
                    )
                    adjustment_label = (
                        "Calibración histórica" if calibrated
                        else "Ajuste conservador validado" if shrink_validated
                        else "Sin ajuste validado"
                    )
                    stat_pick_rows.append({
                        "Partido": f"{p['home_name']} vs. {p['away_name']}",
                        "Mercado": market_name,
                        "Selección": recommendation["label"],
                        "Línea modelo (.5)": float(recommendation["line"]),
                        "Probabilidad estimada (%)": probability * 100.0,
                        "Ajuste": adjustment_label,
                        "Estado": status,
                    })
            if stat_pick_rows:
                stat_picks = pd.DataFrame(stat_pick_rows).sort_values(
                    "Probabilidad estimada (%)", ascending=False
                )
                st.dataframe(
                    stat_picks.head(45), hide_index=True, use_container_width=True,
                    column_config={
                        "Línea modelo (.5)": st.column_config.NumberColumn(format="%.1f"),
                        "Probabilidad estimada (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    },
                )
            else:
                st.info("No se pudieron calcular selecciones Más/Menos con las simulaciones disponibles.")
            st.caption(
                "El análisis ahora genera candidatos para puntos, rebotes, rebotes ofensivos/defensivos, asistencias, "
                "triples, pérdidas, tapones, tiros libres, tiros de campo y faltas. Las líneas son referencias del modelo, "
                "no líneas de GanamosVIP/Azar247. Un candidato solo se marca como tal cuando la calibración histórica o el ajuste conservador mejora el Brier en el bloque reservado "
                "y la probabilidad estimada alcanza el umbral interno; para demostrar valor hay que introducir la línea y cuota reales "
                "en la Calculadora +EV."
            )

            st.subheader("Mercados individuales · jugadores")
            st.caption(
                "Distribuciones basadas en hasta los últimos 15 partidos del jugador y minutos recientes. Cada estadística usa su propia muestra efectiva; las combinadas se limitan al componente con menos datos. "
                "La calibración histórica se pondera por la mejora de Brier y la evidencia del jugador; sin calibrador válido, el porcentaje se contrae conservadoramente hacia 50%. "
                "Se muestran la muestra efectiva, el método y el peso del ajuste. Las líneas .5 son referencias del modelo, no líneas de una casa. "
                "GTD = porcentaje condicionado a que el jugador participe; OUT no recibe mercados. Ningún porcentaje garantiza acierto ni demuestra valor +EV."
            )
            player_market_names = ["Resultado", "Puntos", "Asistencias", "Rebotes", "Tapones", "Robos", "Dobles anotados", "Triples anotados", "Tiros de campo anotados", "Tiros libres anotados", "Pérdidas", "Rebotes ofensivos", "Rebotes defensivos", "Puntos + Rebotes + Asistencias", "Puntos + Rebotes", "Puntos + Asistencias", "Rebotes + Asistencias", "Robos + Tapones"]
            player_market_tabs = st.tabs(player_market_names)
            for player_tab, stat_label in zip(
                player_market_tabs, player_market_names
            ):
                with player_tab:
                    has_player_data = False
                    if stat_label == "Resultado":
                        for p in predictions:
                            has_player_data = True
                            matchup_title = f"{p['home_name']} vs. {p['away_name']}"
                            with st.expander(matchup_title, expanded=True):
                                is_result_calibrated = bool(p.get("regulation_result_calibrated", False))
                                state_class = "valid" if is_result_calibrated else ""
                                state_label = p.get(
                                    "regulation_result_method",
                                    "Simulación original · sin calibración validada",
                                )
                                st.markdown(
                                    f"<div class='result-state {state_class}'><span class='result-state-dot'></span>"
                                    f"<strong>{html.escape(state_label)}</strong></div>",
                                    unsafe_allow_html=True,
                                )
                                result_items = [
                                    (f"Gana {p['home_name']}", float(p['regulation_home_win_prob'])),
                                    ("Empate · 48 minutos", float(p['regulation_draw_prob'])),
                                    (f"Gana {p['away_name']}", float(p['regulation_away_win_prob'])),
                                ]
                                result_cols = st.columns(3)
                                for result_col, (result_label, result_probability) in zip(result_cols, result_items):
                                    with result_col:
                                        st.markdown(
                                            f"<div class='result-outcome-label'>{html.escape(result_label)}</div>",
                                            unsafe_allow_html=True,
                                        )
                                        st.metric("Probabilidad", f"{result_probability:.1%}")
                                        st.progress(min(1.0, max(0.0, result_probability)))
                                if is_result_calibrated:
                                    st.caption(
                                        f"Calibración contrastada en {p.get('regulation_result_sample_size', 0)} partidos de entrenamiento "
                                        f"(incluyó {p.get('regulation_result_draw_count', 0)} juegos que llegaron a prórroga); "
                                        f"validación temporal: {p.get('backtest_games', 0)} partidos. "
                                        "Se conserva solo porque mejoró el Brier frente a la simulación original."
                                    )
                                else:
                                    st.caption(
                                        f"Se mantiene la simulación original: la calibración de 3 resultados no demostró una mejora "
                                        f"suficiente en el bloque temporal de prueba. Muestra de validación: {p.get('backtest_games', 0)} partidos."
                                    )
                                st.caption(
                                    "Empate significa igualdad al terminar los 48 minutos. En ese caso se juega prórroga; "
                                    "no existe empate como resultado final de un partido NBA."
                                )
                    else:
                        for p in predictions:
                            player_lines = p.get("player_prop_lines")
                            if player_lines is None or player_lines.empty:
                                continue
                            market_rows = player_lines.loc[
                                player_lines["Estadística"].eq(stat_label)
                            ].copy()
                            if market_rows.empty:
                                continue
                            has_player_data = True
                            matchup_title = f"{p['home_name']} vs. {p['away_name']}"
                            with st.expander(
                                f"{matchup_title} · {market_rows['Jugador'].nunique()} jugadores",
                                expanded=False,
                            ):
                                market_rows = market_rows.sort_values(
                                    ["Equipo", "Jugador", "Línea"]
                                )
                                st.dataframe(
                                    market_rows,
                                    hide_index=True,
                                    use_container_width=True,
                                    column_config={
                                        "Minutos proyectados": st.column_config.NumberColumn(format="%.1f"),
                                        "Proyección": st.column_config.NumberColumn(format="%.1f"),
                                        "Línea": st.column_config.NumberColumn(format="%.1f"),
                                        "Más (%)": st.column_config.NumberColumn(format="%.1f%%"),
                                        "Menos (%)": st.column_config.NumberColumn(format="%.1f%%"),
                                        "Ajuste rival (%)": st.column_config.NumberColumn(format="%.1f%%"),
                                        "Muestra efectiva": st.column_config.NumberColumn(format="%.1f"),
                                        "Peso del ajuste (%)": st.column_config.NumberColumn(format="%.1f%%"),
                                    },
                                )
                                st.caption(
                                    "El peso del ajuste (%) indica cuánto se mezcla la calibración histórica con la frecuencia empírica. "
                                    "No es la probabilidad de acierto; la muestra efectiva corresponde a esta estadística concreta."
                                )
                    if not has_player_data:
                        st.info(
                            "No hay datos suficientes para mostrar este apartado en los partidos seleccionados."
                        )

            st.subheader("MEJOR PICK POR PARTIDO")
            st.caption(
                "NBA EDGE compara ganador, hándicap, total, estadísticas de equipo y todos los mercados individuales "
                "con datos válidos. Solo considera probabilidades estimadas entre 65,0% y 71,4%, equivalentes a una "
                "cuota justa del modelo de al menos 1.40. Entre ellas elige una sola selección por partido; si ninguna "
                "cumple, indica SIN PICK y no fuerza una apuesta. GTD y muestras insuficientes quedan excluidos."
            )
            best_pick_by_game = build_best_pick_per_game(predictions)
            for matchup, pick in best_pick_by_game.items():
                with st.container(border=True):
                    st.markdown(f"#### {matchup}")
                    if not pick:
                        st.warning(
                            "SIN PICK RECOMENDADO · Ningún mercado alcanzó los filtros de probabilidad, "
                            "muestra y cuota justa mínima."
                        )
                        continue
                    st.markdown(f"**{pick['Mercado']} — {pick['Selección']}**")
                    if pick["Línea modelo"] not in ("Ganador", "3 vías"):
                        st.caption(f"Línea de referencia del modelo: {pick['Línea modelo']}")
                    col_prob, col_fair, col_min, col_sample = st.columns(4)
                    col_prob.metric("Probabilidad estimada", f"{pick['Probabilidad (%)']:.1f}%")
                    col_fair.metric("Cuota justa del modelo", f"{pick['Cuota justa modelo']:.2f}")
                    col_min.metric("Cuota mínima a buscar", f"{pick['Cuota mínima a buscar']:.2f}")
                    col_sample.metric("Muestra / respaldo", f"{pick['Muestra']:.1f}")
                    st.caption(
                        f"Base: {pick['Base estadística']}. La cuota justa se calcula como 1 / probabilidad. "
                        "La cuota mínima añade un margen estimado del 5% sobre la cuota justa."
                    )
            st.caption(
                "IMPORTANTE: las cuotas y líneas mostradas son referencias matemáticas del modelo, no ofertas "
                "consultadas en Ganamos VIP. Apostá solo si encontrás el mismo mercado y una cuota igual o superior "
                "a la mínima indicada. El modelo no garantiza aciertos ni ganancias."
            )

            for p in predictions:
                excluded_players = p.get("player_prop_excluded", pd.DataFrame())
                missing_players = p.get("player_prop_no_data", pd.DataFrame())
                if (excluded_players is not None and not excluded_players.empty) or (
                    missing_players is not None and not missing_players.empty
                ):
                    with st.expander(
                        f"Jugadores sin mercado individual · {p['home_name']} vs. {p['away_name']}",
                        expanded=False,
                    ):
                        if excluded_players is not None and not excluded_players.empty:
                            st.caption("OUT excluidos de los mercados:")
                            st.dataframe(excluded_players, hide_index=True, use_container_width=True)
                        if missing_players is not None and not missing_players.empty:
                            st.caption("Sin proyección por falta de historial individual reciente verificable:")
                            st.dataframe(missing_players, hide_index=True, use_container_width=True)

            st.subheader("Proyecciones por partido")
            table = _prediction_table(predictions)
            for pct_col in ["P(Local)", "P(Visita)", "P(OT)"]:
                table[pct_col] = table[pct_col] * 100.0
            pct_cols = ["P(Local)", "P(Visita)", "P(OT)"]
            table = table.round(1)
            st.dataframe(table, hide_index=True, use_container_width=True,
                         column_config={c: st.column_config.NumberColumn(format="%.1f%%") for c in pct_cols})
            for p in predictions:
                high_impact_rows = []
                for side_label, team_label, key in (
                    ("Local", p["home_name"], "home_injury_impacts"),
                    ("Visitante", p["away_name"], "away_injury_impacts"),
                ):
                    for item in p.get(key, []):
                        if item.get("Impacto") in {"Estrella/titular clave", "Rotación media"}:
                            high_impact_rows.append({
                                "Equipo": f"{team_label} ({side_label})",
                                "Jugador": item.get("Jugador", ""),
                                "Estado": item.get("Estado", ""),
                                "Impacto": item.get("Impacto", ""),
                                "Minutos": item.get("Minutos", 0.0),
                                "Ajuste esperado PTS": item.get("Ajuste esperado PTS", 0.0),
                                "Motivo": item.get("Motivo", ""),
                            })
                if high_impact_rows:
                    st.warning(f"Bajas de impacto que ajustan esta proyección · {p['home_name']} vs {p['away_name']}")
                    st.dataframe(pd.DataFrame(high_impact_rows).round(1), hide_index=True, use_container_width=True)
                with st.expander(f"Detalle estadístico · {p['home_name']} vs {p['away_name']}"):
                    stats = []
                    for stat in ["REB", "OREB", "DREB", "AST", "FG3M", "TOV", "BLK", "FG2M", "FTM", "PF"]:
                        label = STAT_LABELS.get(stat, stat)
                        local_value = round(float(p["home_prediction"].get(stat, 0)), 1)
                        away_value = round(float(p["away_prediction"].get(stat, 0)), 1)
                        stats.append({"Estadística": label, "Local": local_value,
                                      "Visitante": away_value,
                                      "Total": displayed_total_from_sides(local_value, away_value, 1)})
                    st.dataframe(pd.DataFrame(stats).round(1), hide_index=True, use_container_width=True)
                    context = p.get("context_summary", {})
                    context_rows = []
                    context_labels = [
                        ("REST_DAYS", "Días de descanso", "number"),
                        ("GAMES_LAST_7", "Partidos en últimos 7 días", "number"),
                        ("GAMES_LAST_14", "Partidos en últimos 14 días", "number"),
                        ("OWN_AST_RATE_L10", "Asistencias / tiros anotados", "percent"),
                        ("OWN_OREB_RATE_L10", "Rebote ofensivo / fallos propios", "percent"),
                        ("OWN_DREB_RATE_L10", "Rebote defensivo / fallos rivales", "percent"),
                        ("OWN_TOV_RATE_L10", "Pérdidas / posesiones", "percent"),
                        ("OWN_EFG_PCT_L10", "Efectividad de tiro (eFG%)", "percent"),
                        ("OWN_TS_PCT_PROXY_L10", "Eficiencia de tiro (TS% proxy)", "percent"),
                        ("OWN_ROTATION_SIZE_10_L10", "Jugadores con 10+ min (promedio)", "decimal"),
                        ("OWN_TOP5_MIN_SHARE_L10", "Minutos concentrados en top 5", "percent"),
                    ]
                    for side_key, side_name in [("home", p["home_name"]), ("away", p["away_name"])]:
                        side_context = context.get(side_key, {})
                        for key, label, value_type in context_labels:
                            value = side_context.get(key)
                            if value is None:
                                display = "No disponible"
                            elif value_type == "percent":
                                display = f"{float(value):.1%}"
                            elif value_type == "decimal":
                                display = f"{float(value):.1f}"
                            else:
                                display = f"{float(value):.0f}"
                            context_rows.append({"Equipo": side_name, "Indicador": label, "Valor": display})
                    with st.expander("Análisis contextual · oportunidades, eficiencia, descanso y rotación"):
                        st.caption(
                            f"Ritmo reciente estimado del cruce: {float(context.get('expected_pace', np.nan)):.1f} posesiones. "
                            "Las tasas de rebote son proxies de boxscore, no datos de tracking ni rebotes disputados oficiales. "
                            "Las variables de rotación solo aparecen cuando los totales individuales pasan el control de cobertura."
                        )
                        st.dataframe(pd.DataFrame(context_rows), hide_index=True, use_container_width=True)
                        summary_context = p.get("simulation_summary", {})
                        flow_cols = st.columns(3)
                        flow_cols[0].metric("Partido cerrado · margen ≤5", f"{summary_context.get('close_game_5', 0):.1%}")
                        flow_cols[1].metric("Local gana por 15+", f"{summary_context.get('home_blowout_15', 0):.1%}")
                        flow_cols[2].metric("Visitante gana por 15+", f"{summary_context.get('away_blowout_15', 0):.1%}")
                    # Líneas alternativas de Más/Menos derivadas de los escenarios conjuntos.
                    # Cada probabilidad es la frecuencia empírica de simulación para esa línea.
                    stats_for_lines = ["PTS", "REB", "OREB", "DREB", "AST", "FG3M", "FG2M", "FGM", "FTM", "TOV", "BLK", "PF"]
                    scope_specs = [
                        ("total", "Ambos equipos"),
                        ("home", p["home_name"]),
                        ("away", p["away_name"]),
                    ]
                    line_tables = {}
                    for stat in stats_for_lines:
                        rows_for_stat = []
                        for scope_key, scope_label in scope_specs:
                            if stat not in p["simulations"].get(scope_key, {}):
                                continue
                            values = np.asarray(p["simulations"][scope_key][stat], dtype=float)
                            values = values[np.isfinite(values)]
                            if values.size == 0:
                                continue
                            # Todas las líneas .5 consecutivas entre P10 y P90, sin saltos.
                            q10, q90 = np.quantile(values, [0.10, 0.90])
                            first_line = float(np.floor(q10) + 0.5)
                            last_line = float(np.ceil(q90) - 0.5)
                            if last_line < first_line:
                                last_line = first_line
                            lines = [round(float(x), 1) for x in np.arange(
                                first_line, last_line + 0.01, 1.0
                            )]
                            for market_line in lines:
                                p_over = float(np.mean(values > market_line))
                                p_under = float(np.mean(values < market_line))
                                rows_for_stat.append({
                                    "Equipo": scope_label,
                                    "Línea": market_line,
                                    "Más (%)": p_over * 100.0,
                                    "Menos (%)": p_under * 100.0,
                                })
                        line_tables[stat] = rows_for_stat
                    with st.expander("Probabilidades de Más/Menos · todas las estadísticas", expanded=True):
                        st.caption(
                            "Cada línea muestra qué porcentaje de las simulaciones queda por encima o por debajo. "
                            "Son probabilidades empíricas del modelo, no garantías ni porcentajes de una casa de apuestas. "
                            "Las líneas terminan en .5 para evitar empates (push)."
                        )
                        for stat in stats_for_lines:
                            rows_for_stat = line_tables.get(stat, [])
                            if not rows_for_stat:
                                continue
                            with st.expander(STAT_LABELS.get(stat, stat)):
                                st.dataframe(
                                    pd.DataFrame(rows_for_stat).round(1),
                                    hide_index=True, use_container_width=True,
                                    column_config={
                                        "Línea": st.column_config.NumberColumn(format="%.1f"),
                                        "Más (%)": st.column_config.NumberColumn(format="%.1f%%"),
                                        "Menos (%)": st.column_config.NumberColumn(format="%.1f%%"),
                                    },
                                )
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Puntos proyectados", f"{p['home_prediction']['PTS']:.1f} – {p['away_prediction']['PTS']:.1f}")
                    m2.metric("Total", f"{p['total_prediction']['PTS']:.1f}")
                    home_line, away_line = format_matchup_handicap_lines(float(p["home_prediction"]["PTS"]) - float(p["away_prediction"]["PTS"]))
                    m3.metric(f"Hándicap · {p['home_name']}", home_line)
                    st.caption(f"{p['away_name']}: {away_line} · Negativo = favorito; positivo = underdog.")
                    m4.metric("Probabilidad OT", f"{p['ot_probability']:.1%}")
                    summary = p.get("simulation_summary", {})
                    interval_cards = [
                        ("Margen del partido", summary.get("margin_p10", 0), summary.get("margin_p90", 0), True),
                        ("Total de puntos", summary.get("total_p10", 0), summary.get("total_p90", 0), False),
                        (f"Puntos · {p['home_name']}", summary.get("home_pts_p10", 0), summary.get("home_pts_p90", 0), False),
                        (f"Puntos · {p['away_name']}", summary.get("away_pts_p10", 0), summary.get("away_pts_p90", 0), False),
                    ]
                    cards_html = []
                    for title_text, low_value, high_value, signed in interval_cards:
                        low_text = f"{float(low_value):+.1f}" if signed else f"{float(low_value):.1f}"
                        high_text = f"{float(high_value):+.1f}" if signed else f"{float(high_value):.1f}"
                        cards_html.append(
                            f"<div class='sim-interval-card'><div class='sim-interval-title'>{title_text}</div>"
                            f"<div class='sim-interval-values'>"
                            f"<div class='sim-interval-value'><span class='sim-interval-tag'>P10</span><span class='sim-interval-number'>{low_text}</span></div>"
                            f"<div class='sim-interval-value'><span class='sim-interval-tag'>P90</span><span class='sim-interval-number'>{high_text}</span></div>"
                            f"</div></div>"
                        )
                    mc_ci_pp = float(summary.get("home_win_mcse", 0)) * 1.96 * 100.0
                    cards_html.append(
                        f"<div class='sim-interval-card'><div class='sim-interval-title'>Error de muestreo Monte Carlo · IC 95%</div>"
                        f"<div class='sim-interval-single'>±{mc_ci_pp:.2f} pp</div></div>"
                    )
                    st.markdown(
                        "<div class='sim-interval-grid'>" + "".join(cards_html) + "</div>",
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        f"Percentiles 10–90 de {int(summary.get('n', 0)):,} escenarios conjuntos. "
                        "El IC Monte Carlo mide solo el error numérico de la simulación; no es la probabilidad de acierto ni el error real del pronóstico."
                    )
                    with st.expander("Ver pesos aprendidos y errores de validación de los modelos"):
                        weight_rows = []
                        all_weights = p.get("model_weights", {})
                        all_mae = p.get("model_validation_mae", {})
                        for target_stat, model_map in all_weights.items():
                            for model_name, weight in model_map.items():
                                mae = all_mae.get(target_stat, {}).get(model_name, np.nan)
                                weight_rows.append({
                                    "Variable": STAT_LABELS.get(target_stat, target_stat),
                                    "Modelo": model_name,
                                    "Peso aprendido (%)": float(weight) * 100.0,
                                    "MAE en calibración": float(mae) if np.isfinite(mae) else np.nan,
                                })
                        if weight_rows:
                            weights_df = pd.DataFrame(weight_rows)
                            st.dataframe(
                                weights_df, hide_index=True, use_container_width=True,
                                column_config={
                                    "Peso aprendido (%)": st.column_config.NumberColumn(format="%.1f%%"),
                                    "MAE en calibración": st.column_config.NumberColumn(format="%.2f"),
                                },
                            )
                        else:
                            st.info("No se almacenaron diagnósticos de ponderación para este modelo.")

    # -------------------------------------------------------------------------
    # TAB 2 — CALCULADORA DE VALOR Y COMBINADAS
    # -------------------------------------------------------------------------
    with tab_value:
        st.subheader("Calculadora de valor esperado (+EV)")
        predictions = st.session_state.get("predictions", []) if st.session_state.get("prediction_date") == app_day.isoformat() else []
        if not predictions:
            st.info("Primero calculá las proyecciones en la pestaña Pizarra & Top Picks.")
        else:
            match_labels = [f"{p['home_name']} vs. {p['away_name']}" for p in predictions]
            selected_idx = st.selectbox("Partido", range(len(match_labels)), format_func=lambda i: match_labels[i])
            pred = predictions[selected_idx]
            market_label = st.selectbox("Mercado", [
                "Ganador (ML)", "Hándicap partido", "Total / puntos por equipo", "Estadística de equipo Más/Menos",
                "Ganador + Total", "Margen de victoria", "Par / Impar",
            ])
            market_map = {
                "Ganador (ML)": "moneyline", "Hándicap partido": "spread",
                "Total / puntos por equipo": "over_under", "Estadística de equipo Más/Menos": "over_under",
                "Ganador + Total": "winner_total", "Margen de victoria": "margin", "Par / Impar": "parity",
            }
            market = market_map[market_label]
            side = "home"
            line: Optional[float] = None
            stat = "PTS"
            scope = "total"
            combo = False
            c1, c2, c3 = st.columns(3)
            if market == "moneyline":
                side = c1.selectbox("Selección", ["home", "away"], format_func=lambda x: pred["home_name"] if x == "home" else pred["away_name"])
            elif market == "spread":
                side = c1.selectbox("Equipo", ["home", "away"], format_func=lambda x: pred["home_name"] if x == "home" else pred["away_name"])
                line = c2.number_input("Hándicap con signo", value=-3.5, step=0.5, format="%.1f")
                st.caption("Ejemplo: -4.5 significa que el equipo seleccionado debe ganar por 5 o más; +4.5 permite perder por hasta 4.")
            elif market == "over_under":
                stat_choices = ["PTS", "REB", "OREB", "DREB", "AST", "FG3M", "TOV", "BLK", "FG2M", "FTM", "PF"]
                stat = c1.selectbox("Estadística", stat_choices, format_func=lambda x: STAT_LABELS.get(x, x))
                scope = c2.selectbox("Alcance", ["total", "home", "away"], format_func=lambda x: {"total": "Ambos equipos", "home": pred["home_name"], "away": pred["away_name"]}[x])
                side = c3.selectbox("Lado", ["over", "under"], format_func=lambda x: "Más" if x == "over" else "Menos")
                default_line = float(pred["total_prediction" if scope == "total" else f"{scope}_prediction"].get(stat, 1.0))
                line = st.number_input("Línea de tu casa (.5)", value=half_point_line(default_line), step=0.5)
                st.caption(f"Proyección base: {default_line:.1f}. La línea de apuesta se expresa en .5 para evitar push; la proyección no se modifica.")
            elif market == "winner_total":
                side = c1.selectbox("Ganador + total", ["home_over", "home_under", "away_over", "away_under"],
                                    format_func=lambda x: f"{pred['home_name'] if x.startswith('home') else pred['away_name']} + {'Más' if x.endswith('over') else 'Menos'}")
                base_total = float(pred["total_prediction"]["PTS"])
                line = c2.number_input("Línea total de puntos (.5)", value=half_point_line(base_total), step=0.5)
                st.caption(f"Total proyectado base: {base_total:.1f}. Línea de apuesta .5 separada de la proyección.")
                combo = True
                st.caption("Supuesto para línea exacta: push si el ganador acierta y el total cae exactamente en la línea. Revisá la liquidación específica del combo en tu casa.")
            elif market == "margin":
                margins = ["home_1_5", "home_6_10", "home_11_15", "home_16_plus", "away_1_5", "away_6_10", "away_11_15", "away_16_plus"]
                labels = {"home_1_5": f"{pred['home_name']} gana 1–5", "home_6_10": f"{pred['home_name']} gana 6–10",
                          "home_11_15": f"{pred['home_name']} gana 11–15", "home_16_plus": f"{pred['home_name']} gana 16+",
                          "away_1_5": f"{pred['away_name']} gana 1–5", "away_6_10": f"{pred['away_name']} gana 6–10",
                          "away_11_15": f"{pred['away_name']} gana 11–15", "away_16_plus": f"{pred['away_name']} gana 16+"}
                side = c1.selectbox("Margen", margins, format_func=lambda x: labels[x])
            elif market == "parity":
                side = c1.selectbox("Selección", ["even", "odd"], format_func=lambda x: "Par" if x == "even" else "Impar")

            c4, c5 = st.columns(2)
            odds = c4.number_input("Cuota decimal de tu casa", min_value=1.01, value=1.90, step=0.01, format="%.2f")
            user_bankroll = c5.number_input("Bankroll para este cálculo", min_value=0.0, value=float(bankroll), step=500.0)
            if st.button("CALCULAR VALOR Y CALIFICACIÓN", type="primary", use_container_width=True):
                try:
                    ev = evaluate_value(pred, market, odds, side, line=line, stat=stat, team=scope, bankroll=user_bankroll)
                    if market in ("moneyline",):
                        metric_name = "Moneyline"
                    elif market == "spread":
                        metric_name = "Hándicap (línea 0)"
                    elif market in ("winner_total", "parity"):
                        metric_name = "Total puntos"
                    else:
                        metric_name = _market_metric_for_calculator(market, stat, scope)
                    grade, explanation = grade_pick(pred, ev, metric_name, is_combo=combo)
                    st.session_state["last_ev"] = {"prediction": pred, "ev": ev, "grade": grade,
                                                   "explanation": explanation, "metric": metric_name,
                                                   "market": market_label, "side": side, "line": line}
                except Exception as exc:
                    st.error(str(exc))

            last = st.session_state.get("last_ev")
            if last and last["prediction"] is pred:
                ev = last["ev"]
                st.divider()
                good = ev["positive_ev"] and ev["ev_per_unit"] > 0.05
                c = "good" if good else "bad"
                st.markdown(f"### Veredicto: <span class='{c}'>{'VALOR POSITIVO' if good else 'PASAR / SIN VALOR SUFICIENTE'}</span>", unsafe_allow_html=True)
                st.markdown(f"**Grado histórico:** `{last['grade']}` · {last['explanation']}")
                a, b, c, d = st.columns(4)
                a.metric("Probabilidad de ganar", f"{ev['p_win']:.1%}")
                b.metric("Cuota justa", f"{ev['fair_odds']:.2f}")
                c.metric("EV por unidad", f"{ev['ev_per_unit']:+.1%}")
                d.metric("Prob. push", f"{ev['p_push']:.1%}")
                e, f, g = st.columns(3)
                e.metric("Stake ¼ Kelly", f"{ev['stake']:.2f}")
                f.metric("Bankroll", f"{ev['stake_percent']:.2f}%")
                g.metric("Kelly completo", f"{ev['full_kelly_percent']:.2f}%")
                st.caption(f"Probabilidad de perder: {ev['p_loss']:.1%}. Kelly limitado a ¼ Kelly y máximo 2% del bankroll. El cálculo no incorpora límites, promociones ni reglas especiales de liquidación de la casa.")
                if st.button("Guardar este pick en el historial", key="save_evaluated_pick"):
                    selected_label = match_labels[selected_idx]
                    selection_label = str(side)
                    append_pick_record({
                        "created_at_art": datetime.now(ZoneInfo(LOCAL_TZ)).isoformat(timespec="seconds"),
                        "game_date_et": app_day.isoformat(), "matchup": selected_label,
                        "market": market_label, "selection": selection_label,
                        "line": line if line is not None else np.nan, "odds": odds,
                        "p_win": ev["p_win"], "p_push": ev["p_push"], "ev_percent": ev["ev_percent"],
                        "grade": last["grade"], "stake": ev["stake"],
                        "stake_percent": ev["stake_percent"], "result": "Pendiente", "profit": 0.0,
                    })
                    st.success("Pick guardado en el historial local.")

    # -------------------------------------------------------------------------
    # TAB 3 — AUDITORÍA Y BACKTEST
    # -------------------------------------------------------------------------
    with tab_audit:
        st.subheader("Auditoría temporal fuera de muestra")
        st.markdown("El historial se ordena cronológicamente: 70% inicial para entrenar, 10% siguiente para calibrar residuos y estimar OT, y último 20% reservado sin participar en el entrenamiento. Ese bloque se usa para elegir entre calibración, ajuste conservador o probabilidad original; sus métricas sirven para seleccionar el método, no equivalen a una auditoría externa completamente independiente.")
        bt = engine.backtest
        if bt.empty:
            st.warning("No se pudo construir el backtest. Se necesita una muestra temporal más amplia.")
        else:
            st.caption(f"Partidos completos evaluados: {engine.backtest_games} · Filas de boxscore usadas en test: el último bloque cronológico.")
            display_bt = bt.copy()
            st.dataframe(display_bt, hide_index=True, use_container_width=True,
                         column_config={
                             "MAE": st.column_config.NumberColumn(format="%.2f"),
                             "RMSE": st.column_config.NumberColumn(format="%.2f"),
                             "Brier": st.column_config.NumberColumn(format="%.3f"),
                             "Brier sin calibrar": st.column_config.NumberColumn(format="%.3f"),
                             "Brier ajustado": st.column_config.NumberColumn(format="%.3f"),
                             "Log-Loss": st.column_config.NumberColumn(format="%.3f"),
                         })
            st.caption(
                "Se muestra el Brier del porcentaje final utilizado por la app: calibración histórica cuando mejora "
                "fuera de muestra; en mercados sin calibrador válido, ajuste conservador hacia 50% según el tamaño "
                "del conjunto de residuos históricos. Menor Brier indica mejor calidad probabilística."
            )
            chart_df = bt.melt(id_vars="Mercado", value_vars=["MAE", "RMSE"], var_name="Métrica", value_name="Error")
            fig = px.bar(chart_df, x="Mercado", y="Error", color="Métrica", barmode="group",
                         title="Error predictivo por mercado (menor es mejor)", template="plotly_dark")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", xaxis_tickangle=-25)
            st.plotly_chart(fig, use_container_width=True)
            prob_df = bt.melt(id_vars="Mercado", value_vars=["Brier", "Log-Loss"], var_name="Métrica", value_name="Pérdida")
            fig2 = px.bar(prob_df, x="Mercado", y="Pérdida", color="Métrica", barmode="group",
                          title="Calidad probabilística (Brier / Log-Loss; menor es mejor)", template="plotly_dark")
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", xaxis_tickangle=-25)
            st.plotly_chart(fig2, use_container_width=True)
            best = bt.sort_values("RMSE").iloc[0]
            st.success(f"Menor RMSE en esta validación: {best['Mercado']} ({best['RMSE']:.2f}). Esto no demuestra rentabilidad; solo identifica menor error relativo dentro de esta muestra.")
            with st.expander("Interpretación y límites del backtest"):
                st.markdown("""
- **MAE/RMSE:** error de proyección en unidades del mercado.
- **Brier/Log-Loss:** comparan la probabilidad original, la calibración y el ajuste conservador en el bloque cronológico reservado. Se selecciona el método con mejor Brier; ese bloque participa en la selección y no debe considerarse una auditoría externa definitiva.
- **Resultado (48 minutos):** usa tres clases (local, empate reglamentario y visitante). Su Brier se normaliza por clase; una prórroga se etiqueta como empate al terminar el tiempo regular, no como victoria final.
- **Hándicap:** se evalúa el margen a línea 0 como proxy. No se dispone de líneas históricas de mercado para medir CLV ni rentabilidad real de spreads.
- **OT:** las estadísticas de partidos con prórroga se separan aproximadamente por minutos de equipo (240 frente a 265, 290, etc.). No equivale a reconstruir cada evento de los periodos extra.
- **Lesiones históricas:** este backtest no reconstruye reportes históricos de lesiones prepartido; los ajustes de lesiones solo se aplican en la predicción actual.
- **No hay garantía de acierto ni beneficio.** Para medir rentabilidad de verdad se necesitan líneas y cuotas históricas archivadas, liquidación exacta y control de closing line value.
                """)

        st.divider()
        st.subheader("Historial de picks evaluados · resultados reales")
        pick_history = load_pick_history()
        if pick_history.empty:
            st.info("Todavía no hay picks guardados. Guardá una evaluación desde la calculadora para iniciar el registro.")
        else:
            settled = pick_history.loc[pick_history["result"].isin(["Ganada", "Perdida", "Push"])].copy()
            if not settled.empty:
                total_staked = pd.to_numeric(settled["stake"], errors="coerce").fillna(0).sum()
                net_profit = pd.to_numeric(settled["profit"], errors="coerce").fillna(0).sum()
                wins_n = int((settled["result"] == "Ganada").sum())
                losses_n = int((settled["result"] == "Perdida").sum())
                pushes_n = int((settled["result"] == "Push").sum())
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Beneficio neto", f"{net_profit:+.2f}")
                k2.metric("Yield sobre stake", f"{(net_profit / total_staked * 100):+.2f}%" if total_staked else "—")
                k3.metric("Ganadas / Perdidas", f"{wins_n} / {losses_n}")
                k4.metric("Push", str(pushes_n))
            st.dataframe(pick_history, hide_index=True, use_container_width=True)
            pending_idx = pick_history.index[pick_history["result"] == "Pendiente"].tolist()
            if pending_idx:
                chosen_idx = st.selectbox("Pick pendiente para liquidar", pending_idx,
                    format_func=lambda i: f"{pick_history.loc[i, 'matchup']} · {pick_history.loc[i, 'market']} · {pick_history.loc[i, 'selection']}")
                outcome = st.selectbox("Resultado final", ["Ganada", "Perdida", "Push"])
                if st.button("Registrar resultado real"):
                    settle_pick(int(chosen_idx), outcome)
                    st.success("Resultado guardado y rendimiento actualizado.")
                    st.rerun()
            csv_bytes = pick_history.to_csv(index=False).encode("utf-8-sig")
            json_bytes = pick_history.to_json(orient="records", force_ascii=False, indent=2).encode("utf-8")
            d1, d2 = st.columns(2)
            d1.download_button("Exportar CSV", data=csv_bytes, file_name="nba_edge_picks.csv", mime="text/csv", use_container_width=True)
            d2.download_button("Exportar JSON", data=json_bytes, file_name="nba_edge_picks.json", mime="application/json", use_container_width=True)

        st.subheader("Respaldo estadístico por mercado")
        st.markdown("**Más estables (en términos relativos):** puntos de equipo, total de puntos, rebotes y asistencias, siempre sujetos a muestra y error de backtest. **Más sensibles a varianza:** tapones, pérdidas, faltas, par/impar, márgenes y combinadas. Estos últimos requieren umbrales más estrictos y no deben recibir automáticamente el mismo grado de confianza.")

else:
    st.warning("El motor todavía no tiene un historial suficiente para entrenar. La interfaz permanece disponible; no se generan picks con datos incompletos.")
    st.markdown("**Fuentes de recuperación:** CSV versionados en `nba_data_cache/`, fallback público ESPN y consulta manual posterior a NBA.com Stats. Si los archivos aún no están en el repositorio, ejecutá el workflow **Update NBA data** en GitHub y luego reiniciá la app.")
    retry_col, info_col = st.columns(2)
    with retry_col:
        if st.button("Reintentar carga de datos", type="primary", use_container_width=True):
            cached_team_history.clear(); cached_player_history.clear(); cached_schedule.clear(); cached_injury_report.clear(); cached_engine.clear()
            st.rerun()
    with info_col:
        st.caption("La aplicación no utiliza estadísticas inventadas ni crea picks cuando no puede validar el historial.")
    empty_tabs = st.tabs(["01 · Pizarra & Top Picks", "02 · Calculadora +EV", "03 · Auditoría & Backtest"])
    with empty_tabs[0]:
        st.subheader("Pizarra del día")
        st.info("Las proyecciones aparecerán cuando el historial pase los controles mínimos. No se fuerza una predicción sin datos.")
        team_names = sorted(t["full_name"] for t in TEAM_LIST)
        c1, c2 = st.columns(2)
        c1.selectbox("Equipo local", team_names, key="fallback_home")
        c2.selectbox("Equipo visitante", team_names, index=1, key="fallback_away")
        st.caption("Los equipos se pueden seleccionar como preparación, pero no se habilita el cálculo hasta entrenar el modelo.")
    with empty_tabs[1]:
        st.subheader("Calculadora +EV")
        st.info("Requiere una simulación válida. No se calculará EV a partir de probabilidades estimadas sin motor entrenado.")
    with empty_tabs[2]:
        st.subheader("Auditoría y backtest")
        st.info("Las métricas históricas aparecerán después de cargar un conjunto de partidos suficiente.")

st.markdown("<div class='small-muted' style='margin-top:22px;border-top:1px solid #203449;padding-top:12px'>NBA EDGE · Modelo experimental · No constituye asesoramiento financiero ni garantiza resultados.</div>", unsafe_allow_html=True)
