#!/usr/bin/env python3
"""Pre-genera snapshots NBA para Streamlit Community Cloud.

Uso:
  python scripts/update_data.py --games-per-team 20

Orden: nba_api (timeout acotado) -> ESPN público sin clave. Nunca reemplaza un CSV
válido por un archivo vacío o claramente incompleto.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "nba_data_cache"
CACHE.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("nba_data_update")


def season_for_today() -> str:
    day = datetime.now(ZoneInfo("America/New_York")).date()
    start = day.year if day.month >= 7 else day.year - 1
    return f"{start}-{str(start + 1)[-2:]}"


def season_before(season: str) -> str:
    y = int(season[:4]) - 1
    return f"{y}-{str(y + 1)[-2:]}"


def _stats_api(season: str, timeout: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    from nba_api.stats.endpoints import leaguegamelog
    from nba_api.stats.static import teams  # noqa: F401 - verifies nba_api installation
    frames = {}
    for kind in ("T", "P"):
        LOG.info("Consultando NBA.com %s %s (timeout=%ss)", season, kind, timeout)
        ep = leaguegamelog.LeagueGameLog(
            counter=0, direction="ASC", league_id="00",
            player_or_team_abbreviation=kind, season=season,
            season_type_all_star="Regular Season", sorter="DATE",
            timeout=timeout,
            headers={
                "Host": "stats.nba.com",
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/125 Safari/537.36",
                "Referer": "https://www.nba.com/", "Origin": "https://www.nba.com",
                "Accept": "application/json, text/plain, */*",
            },
        )
        df = ep.league_game_log.get_data_frame()
        if df is None or df.empty:
            raise RuntimeError(f"NBA.com no devolvió datos ({kind}).")
        if "GAME_ID" in df:
            df["GAME_ID"] = df["GAME_ID"].astype(str).str.zfill(10)
        frames[kind] = df
    return frames["T"], frames["P"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games-per-team", type=int, default=int(os.getenv("GAMES_PER_TEAM", "25")) )
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--nba-timeout", type=int, default=12)
    parser.add_argument("--force-espn", action="store_true")
    args = parser.parse_args()

    current = season_for_today()
    seasons = [season_before(current), current]
    try:
        from nba_data_provider import fetch_espn_season_logs
    except ImportError:
        from sys import path
        path.insert(0, str(ROOT))
        from nba_data_provider import fetch_espn_season_logs

    manifest_path = CACHE / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    except Exception:
        manifest = {}

    failures = []
    for season in seasons:
        team_file = CACHE / f"team_gamelog_{season.replace('-', '_')}.csv"
        player_file = CACHE / f"player_gamelog_{season.replace('-', '_')}.csv"
        try:
            if not args.force_espn:
                try:
                    team_df, player_df = _stats_api(season, args.nba_timeout)
                    source = "NBA.com Stats"
                except Exception as nba_error:
                    LOG.warning("NBA.com no respondió para %s: %s. Cambiando a ESPN.", season, nba_error)
                    team_df, player_df, espn_meta = fetch_espn_season_logs(
                        season, CACHE, games_per_team=args.games_per_team,
                        workers=args.workers, timeout=7.0,
                    )
                    source = "ESPN public Site API"
            else:
                team_df, player_df, espn_meta = fetch_espn_season_logs(
                    season, CACHE, games_per_team=args.games_per_team,
                    workers=args.workers, timeout=7.0,
                )
                source = "ESPN public Site API"

            if team_df is None or len(team_df) < 500:
                raise RuntimeError(f"Snapshot de equipos insuficiente: {0 if team_df is None else len(team_df)} filas.")
            if player_df is None or player_df.empty:
                LOG.warning("La fuente no devolvió historial de jugadores para %s; se conserva una copia anterior si existe.", season)
                if not player_file.exists():
                    player_df = pd.DataFrame()
                else:
                    player_df = pd.read_csv(player_file, dtype={"GAME_ID": str, "PLAYER_ID": str})

            team_df.to_csv(team_file, index=False)
            if player_df is not None and not player_df.empty:
                player_df.to_csv(player_file, index=False)
            meta = {
                "source": source,
                "updated_at_utc": datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds"),
                "team_rows": int(len(team_df)), "player_rows": int(len(player_df)),
                "games": int(team_df["GAME_ID"].nunique()) if "GAME_ID" in team_df else 0,
                "teams": int(team_df["TEAM_ABBREVIATION"].nunique()) if "TEAM_ABBREVIATION" in team_df else 0,
            }
            if source.startswith("ESPN"):
                meta.update({k: v for k, v in espn_meta.items() if k not in {"season", "source", "updated_at_utc"}})
            manifest[season] = meta
            LOG.info("%s: %s, %s filas equipo, %s filas jugador, %s partidos", season, source, len(team_df), len(player_df), meta["games"])
        except Exception as exc:
            failures.append(f"{season}: {exc}")
            LOG.exception("No se pudo actualizar %s", season)

    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if failures:
        LOG.error("Temporadas con errores: %s", " | ".join(failures))
    # No informar éxito si alguna de las dos temporadas falló: evita dejar una caché
    # parcialmente actualizada y un workflow verde por la mera existencia de CSV antiguos.
    if failures:
        return 1
    expected = [
        CACHE / f"team_gamelog_{s.replace('-', '_')}.csv"
        for s in seasons
    ]
    if not all(path.exists() and path.stat().st_size > 0 for path in expected):
        LOG.error("Faltan archivos de caché válidos para una o más temporadas.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
