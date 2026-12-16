"""Robust parser for NBA's tabular official injury-report PDF text."""
from __future__ import annotations

import re
from typing import Iterable


PRIMARY_STATUS_RE = re.compile(r"\b(not\s+available|out|questionable|doubtful|probable|available|active)\b", re.I)
ABSENCE_REASON_RE = re.compile(
    r"\b(suspended|suspension|inactive|ineligible|not\s+with\s+team|away\s+from\s+team|"
    r"personal\s+reasons|injury\s+management|rest|g[\s-]*league|on\s+assignment)\b",
    re.I,
)
DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b")
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b\s*(?:\(ET\)|ET)?", re.I)
MATCHUP_RE = re.compile(r"\b[A-Z]{2,3}\s*@\s*[A-Z]{2,3}\b", re.I)
NOT_SUBMITTED_RE = re.compile(r"NOT\s+YET\s+SUBMITTED", re.I)

from nba_roster import classify_injury_status, normalize_player_name


def _find_status_marker(value: str):
    primary = PRIMARY_STATUS_RE.search(value)
    if primary:
        trailing_reason = value[primary.end():]
        absence_reason = ABSENCE_REASON_RE.search(trailing_reason)
        if absence_reason:
            return primary, "OUT"
        return primary, classify_injury_status(primary.group(1))
    reason = ABSENCE_REASON_RE.search(value)
    if reason:
        return reason, "OUT"
    return None, None


def _is_reason_continuation(value: str) -> bool:
    return bool(re.search(
        r"\b(injury|illness|management|rest|suspension|assignment|g[\s-]*league|"
        r"hamstring|knee|ankle|foot|back|shoulder|hip|wrist|elbow|calf|groin|personal)\b",
        value, re.I,
    ))

def _clean_cell_text(value: str) -> str:
    value = DATE_RE.sub(" ", value)
    value = TIME_RE.sub(" ", value)
    value = re.sub(r"\(ET\)", " ", value, flags=re.I)
    value = MATCHUP_RE.sub(" ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip(" \t-|·:")


def parse_injury_report_text(text: str, team_aliases: Iterable[tuple[str, str]]) -> list[dict]:
    """Parse row-oriented and split-cell NBA reports, retaining status and reason."""
    aliases = sorted(
        [(str(name), str(abbr).upper()) for name, abbr in team_aliases if name],
        key=lambda item: len(item[0]),
        reverse=True,
    )
    records: list[dict] = []
    current_team: str | None = None
    pending_player = ""
    last_record_index: int | None = None

    for raw_line in (text or "").splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line or NOT_SUBMITTED_RE.search(line):
            pending_player = ""
            last_record_index = None
            continue

        for team_name, team_abbr in aliases:
            match = re.search(re.escape(team_name), line, re.I)
            if match:
                if current_team != team_abbr:
                    pending_player = ""
                    last_record_index = None
                current_team = team_abbr
                line = (line[:match.start()] + " " + line[match.end():]).strip()
                break

        cleaned = _clean_cell_text(line)
        if not cleaned:
            continue
        marker, status = _find_status_marker(cleaned)
        if marker is not None and status is not None:
            marker_prefix = _clean_cell_text(cleaned[:marker.start()])
            if (
                not marker_prefix and last_record_index is not None
                and _is_reason_continuation(cleaned)
            ):
                existing = records[last_record_index].get("Motivo", "")
                records[last_record_index]["Motivo"] = " ".join(
                    part for part in (existing, cleaned) if part
                ).strip()
                continue
            player_name = marker_prefix or pending_player
            reason = _clean_cell_text(cleaned[marker.end():])
            pending_player = ""
            if current_team is None or not player_name:
                last_record_index = None
                continue
            player_name = player_name.strip(" -|·:")
            name_parts = [part for part in re.split(r"[\s,]+", player_name) if part]
            if (
                len(player_name) > 70 or len(name_parts) < 2
                or re.search(r"\d{1,2}:\d{2}|@", player_name)
            ):
                last_record_index = None
                continue
            records.append({
                "TEAM_ABBREVIATION": current_team,
                "PLAYER_NAME": player_name,
                "Status": status,
                "Motivo": reason,
            })
            last_record_index = len(records) - 1
            continue

        # PDF extraction sometimes places the reason in its own text row after
        # the player/status pair. Preserve it without treating it as a player.
        if last_record_index is not None and _is_reason_continuation(cleaned):
            existing = records[last_record_index].get("Motivo", "")
            records[last_record_index]["Motivo"] = " ".join(x for x in (existing, cleaned) if x).strip()
            continue

        candidate = _clean_cell_text(line)
        if (
            current_team
            and candidate
            and len(candidate) <= 70
            and len([part for part in re.split(r"[\s,]+", candidate) if part]) >= 2
            and not DATE_RE.search(candidate)
            and not TIME_RE.search(candidate)
            and not MATCHUP_RE.search(candidate)
            and not re.search(
                r"\b(team|player name|current status|reason|game date|game time|player)\b",
                candidate, re.I,
            )
        ):
            pending_player = candidate
            last_record_index = None

    # Different PDF extractors can duplicate a row. Prefer the most restrictive status.
    severity = {"Activo": 0, "GTD": 1, "OUT": 2}
    deduped: dict[tuple[str, str], dict] = {}
    for row in records:
        key = (row["TEAM_ABBREVIATION"], normalize_player_name(row["PLAYER_NAME"]))
        if not key[1]:
            continue
        previous = deduped.get(key)
        if previous is None or severity.get(row["Status"], 0) >= severity.get(previous["Status"], 0):
            deduped[key] = row
        elif not previous.get("Motivo") and row.get("Motivo"):
            previous["Motivo"] = row["Motivo"]
    return list(deduped.values())
