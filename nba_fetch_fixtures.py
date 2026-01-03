import json
import os
from pathlib import Path
from typing import Any, Dict, List

from nba_api.stats.endpoints import scoreboardv2

from nba_utils import versioned_path

LEAGUE = os.getenv("LEAGUE", "nba")
DAY = os.getenv("DAY", "").strip()
if not DAY:
    raise SystemExit("Falta DAY en .env (YYYY-MM-DD)")

DEFAULT_PATH = versioned_path(LEAGUE, "fixtures", "fixtures", DAY)
OUT_PATH = os.getenv("FIXTURES_PATH", DEFAULT_PATH)


def _team_name(team: Dict[str, Any]) -> str:
    city = team.get("TEAM_CITY_NAME") or ""
    name = team.get("TEAM_NICKNAME") or ""
    if city and name:
        return f"{city} {name}".strip()
    return team.get("TEAM_NAME") or team.get("TEAM_ABBREVIATION") or ""

def _kickoff_utc(game_date: str | None) -> str:
    if not game_date:
        return ""
    raw = str(game_date)
    if "T" in raw:
        if raw.endswith("Z"):
            return raw
        return f"{raw}Z"
    return f"{raw}T00:00:00Z"

def main() -> None:
    data = scoreboardv2.ScoreboardV2(game_date=DAY).get_dict()
    result_sets = data.get("resultSets") or []
    sets_by_name = {rs.get("name"): rs for rs in result_sets if isinstance(rs, dict)}
    game_header = sets_by_name.get("GameHeader") or {}
    line_score = sets_by_name.get("LineScore") or {}

    gh_headers = game_header.get("headers") or []
    gh_rows = game_header.get("rowSet") or []
    ls_headers = line_score.get("headers") or []
    ls_rows = line_score.get("rowSet") or []

    teams_by_id: Dict[int, Dict[str, Any]] = {}
    for row in ls_rows:
        row_map = {ls_headers[i]: row[i] for i in range(len(ls_headers))}
        tid = row_map.get("TEAM_ID")
        if tid is not None:
            teams_by_id[int(tid)] = row_map

    fixtures: List[Dict[str, Any]] = []
    for row in gh_rows:
        g = {gh_headers[i]: row[i] for i in range(len(gh_headers))}
        home_id = g.get("HOME_TEAM_ID")
        away_id = g.get("VISITOR_TEAM_ID")
        home = teams_by_id.get(int(home_id)) if home_id is not None else {}
        away = teams_by_id.get(int(away_id)) if away_id is not None else {}
        game_date = g.get("GAME_DATE_EST") or DAY
        fixtures.append(
            {
                "game_id": g.get("GAME_ID"),
                "utc_kickoff": _kickoff_utc(game_date),
                "status": g.get("GAME_STATUS_TEXT") or g.get("GAME_STATUS_ID"),
                "league": "NBA",
                "season": g.get("SEASON") or "",
                "home_team_id": home_id,
                "away_team_id": away_id,
                "home": _team_name(home),
                "away": _team_name(away),
            }
        )

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PATH).write_text(json.dumps(fixtures, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK -> {OUT_PATH} (items={len(fixtures)})")


if __name__ == "__main__":
    main()
