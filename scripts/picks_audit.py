import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, List, Mapping, Sequence, Set, Tuple, Union


def _normalize_day(day: str | None, kickoff: str | None) -> str | None:
    if day:
        return day
    if kickoff and len(kickoff) >= 10:
        return kickoff[:10]
    return None


def audit_match_picks(
    league: str,
    day: str | None,
    match_label: str,
    kickoff_utc: str | None,
    picks: Sequence[Mapping[str, Any]],
    saved_keys: Iterable[Tuple[Any, Any, Any, Any]],
    note: str | None = None,
    log_path: Union[str, Path] | None = None,
) -> None:
    """
    Registra cada partido con los picks generados, incluso si no llegan a guardarse.
    El log se escribe en ./out/<league>/picks_audit.log por defecto.
    """
    if not picks:
        return

    day_value = _normalize_day(day, kickoff_utc)
    log_dir = Path(log_path or f"./out/{league}")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "picks_audit.log"

    saved = {tuple(key) for key in saved_keys}
    entries: List[Mapping[str, Any]] = []
    for pick in picks:
        key = (
            pick.get("market"),
            pick.get("pick"),
            pick.get("line"),
            pick.get("odds"),
        )
        entries.append(
            {
                "market": pick.get("market"),
                "pick": pick.get("pick"),
                "line": pick.get("line"),
                "odds": pick.get("odds"),
                "ev": pick.get("ev"),
                "decision": pick.get("decision"),
                "flags": pick.get("flags") or [],
                "saved": key in saved,
            }
        )

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "day": day_value,
        "match": match_label,
        "kickoff_utc": kickoff_utc,
        "note": note,
        "picks": entries,
    }
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
