"""Robust parser for NBA's tabular official injury-report PDF text."""
from __future__ import annotations

import re
from typing import Iterable


STATUS_RE = re.compile(r"\b(Questionable|Doubtful|Probable|Available|Out)\b", re.I)
DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b")
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b\s*(?:\(ET\)|ET)?", re.I)
MATCHUP_RE = re.compile(r"\b[A-Z]{2,3}\s*@\s*[A-Z]{2,3}\b", re.I)
NOT_SUBMITTED_RE = re.compile(r"NOT\s+YET\s+SUBMITTED", re.I)


def _clean_cell_text(value: str) -> str:
    value = DATE_RE.sub(" ", value)
    value = TIME_RE.sub(" ", value)
    value = re.sub(r"\(ET\)", " ", value, flags=re.I)
    value = MATCHUP_RE.sub(" ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip(" \t-|·:")


def parse_injury_report_text(text: str, team_aliases: Iterable[tuple[str, str]]) -> list[dict]:
    """Parse both row-oriented and split-cell pypdf text extraction layouts."""
    aliases = sorted(
        [(str(name), str(abbr).upper()) for name, abbr in team_aliases if name],
        key=lambda item: len(item[0]),
        reverse=True,
    )
    records: list[dict] = []
    current_team: str | None = None
    pending_player = ""

    for raw_line in (text or "").splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line or NOT_SUBMITTED_RE.search(line):
            pending_player = ""
            continue

        # Team name can appear in the same row as the player or in its own cell.
        for team_name, team_abbr in aliases:
            match = re.search(re.escape(team_name), line, re.I)
            if match:
                if current_team != team_abbr:
                    pending_player = ""
                current_team = team_abbr
                line = (line[:match.start()] + " " + line[match.end():]).strip()
                break

        cleaned = _clean_cell_text(line)
        status_match = STATUS_RE.search(cleaned)
        if status_match:
            if current_team is None:
                pending_player = ""
                continue
            player_name = _clean_cell_text(cleaned[:status_match.start()])
            # If pypdf placed the player and status in separate text rows, pair
            # the status cell with the immediately preceding player-name cell.
            if not player_name:
                player_name = pending_player
            pending_player = ""
            player_name = player_name.strip(" -|·:")
            if not player_name:
                continue
            if len(player_name) > 70 or re.search(r"\d{1,2}:\d{2}|@", player_name):
                continue
            status_word = status_match.group(1).lower()
            if status_word == "out":
                status = "OUT"
            elif status_word in {"questionable", "doubtful"}:
                status = "GTD"
            else:
                status = "Activo"
            records.append({
                "TEAM_ABBREVIATION": current_team,
                "PLAYER_NAME": player_name,
                "Status": status,
            })
            continue

        # Keep a candidate player cell for the following status cell. Ignore
        # report headers, dates, game times, and reason/column labels.
        candidate = _clean_cell_text(line)
        if (
            current_team
            and candidate
            and len(candidate) <= 70
            and not DATE_RE.search(candidate)
            and not TIME_RE.search(candidate)
            and not MATCHUP_RE.search(candidate)
            and not re.search(r"\b(team|player name|current status|reason|game date|game time)\b", candidate, re.I)
        ):
            pending_player = candidate

    # Preserve last occurrence if the PDF repeats a player across pages.
    deduped: dict[tuple[str, str], dict] = {}
    for row in records:
        key = (row["TEAM_ABBREVIATION"], re.sub(r"[^a-z0-9]", "", row["PLAYER_NAME"].lower()))
        deduped[key] = row
    return list(deduped.values())
