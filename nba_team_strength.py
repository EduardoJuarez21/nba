import json
import os
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

from nba_api.stats.endpoints import leaguedashteamstats

from nba_utils import resolve_nba_season, versioned_path

LEAGUE = os.getenv("LEAGUE", "nba")
DAY = os.getenv("DAY", "").strip()
if not DAY:
    raise SystemExit("Falta DAY en .env (YYYY-MM-DD)")

SEASON = resolve_nba_season(DAY)

FIXTURES_PATH = os.getenv("FIXTURES_PATH", versioned_path(LEAGUE, "fixtures", "fixtures", DAY))
DEFAULT_PATH = versioned_path(LEAGUE, "team_strength", "team_strength", DAY)
OUT_PATH = os.getenv("OUT_PATH_TEAM_STRENGTH", DEFAULT_PATH)


def _read_fixtures(path: str) -> List[Dict[str, Any]]:
    if not Path(path).is_file():
        return []
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    fixtures = _read_fixtures(FIXTURES_PATH)
    team_ids = set()
    team_names: Dict[int, str] = {}
    for fx in fixtures:
        hid = fx.get("home_team_id")
        aid = fx.get("away_team_id")
        if hid:
            team_ids.add(int(hid))
            team_names[int(hid)] = fx.get("home") or ""
        if aid:
            team_ids.add(int(aid))
            team_names[int(aid)] = fx.get("away") or ""

    stats = leaguedashteamstats.LeagueDashTeamStats(
        season=SEASON,
        per_mode_detailed="PerGame",
    ).get_dict()
    result = (stats.get("resultSets") or [])[0] if stats else {}
    headers = result.get("headers") or []
    rows = result.get("rowSet") or []

    by_team: Dict[int, Dict[str, Any]] = {}
    row_maps: List[Dict[str, Any]] = []
    for row in rows:
        row_map = {headers[i]: row[i] for i in range(len(headers))}
        row_maps.append(row_map)
        team_id = row_map.get("TEAM_ID")
        if team_id is None:
            continue
        by_team[int(team_id)] = row_map

    # Debug: imprime headers y todas las filas con keys legibles.
    print(json.dumps({"headers": headers, "rows": row_maps}, ensure_ascii=False, indent=2))

    out: List[Dict[str, Any]] = []
    for tid in sorted(team_ids):
        row = by_team.get(tid, {})
        out.append(
            {
                "team_id": tid,
                "team": team_names.get(tid) or row.get("TEAM_NAME", ""),
                "games": row.get("GP"),
                "pf_pg": row.get("PTS"),
                "pa_pg": row.get("OPP_PTS"),
                "ortg": row.get("OFF_RATING"),
                "drtg": row.get("DEF_RATING"),
                "pace": row.get("PACE"),
                "recent_games": [],
                "stats_unknown": not bool(row),
                "as_of": date.fromisoformat(DAY).isoformat(),
            }
        )

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PATH).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK -> {OUT_PATH} (items={len(out)})")


if __name__ == "__main__":
    main()
