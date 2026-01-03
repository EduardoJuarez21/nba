import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from nba_utils import NBA_LEAGUE_ID, api_get, resolve_season, versioned_path

LEAGUE = os.getenv("LEAGUE", "nba")
DAY = os.getenv("DAY", "").strip()
if not DAY:
    raise SystemExit("Falta DAY en .env (YYYY-MM-DD)")

SEASON = resolve_season(DAY)

DEFAULT_PATH = versioned_path(LEAGUE, "fixtures", "fixtures", DAY)
OUT_PATH = os.getenv("FIXTURES_PATH", DEFAULT_PATH)


def _kickoff_utc(item: Dict[str, Any]) -> str:
    ts = item.get("timestamp")
    if ts:
        dt = datetime.fromtimestamp(int(ts), tz=timezone.utc)
        return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    date_str = item.get("date")
    time_str = item.get("time") or "00:00"
    if date_str:
        dt = datetime.fromisoformat(f"{date_str}T{time_str}:00").replace(tzinfo=timezone.utc)
        return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return ""


def main() -> None:
    attempts = []
    base = {"date": DAY}
    if SEASON:
        attempts.append({"date": DAY, "league": NBA_LEAGUE_ID, "season": SEASON})
    attempts.append({"date": DAY, "league": NBA_LEAGUE_ID})
    attempts.append(base)

    payload = None
    for params in attempts:
        print(f"[nba] fixtures params: {params}")
        payload, _ = api_get("games", params)
        results = (payload or {}).get("results")
        if results is not None:
            print(f"[nba] fixtures results={results}")
        if results is None or results > 0:
            break

    fixtures: List[Dict[str, Any]] = []
    for g in (payload or {}).get("response") or []:
        league = g.get("league") or {}
        league_id = league.get("id")
        if league_id is not None and int(league_id) != NBA_LEAGUE_ID:
            continue
        teams = g.get("teams") or {}
        home = (teams.get("home") or {})
        away = (teams.get("away") or {})
        fixtures.append(
            {
                "game_id": g.get("id"),
                "utc_kickoff": _kickoff_utc(g),
                "status": (g.get("status") or {}).get("short"),
                "league": league.get("name"),
                "season": league.get("season"),
                "home_team_id": home.get("id"),
                "away_team_id": away.get("id"),
                "home": home.get("name"),
                "away": away.get("name"),
            }
        )

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PATH).write_text(json.dumps(fixtures, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK -> {OUT_PATH} (items={len(fixtures)})")


if __name__ == "__main__":
    main()
