import json
import os
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

from nba_utils import NBA_LEAGUE_ID, api_get, resolve_season, versioned_path

LEAGUE = os.getenv("LEAGUE", "nba")
DAY = os.getenv("DAY", "").strip()
if not DAY:
    raise SystemExit("Falta DAY en .env (YYYY-MM-DD)")

SEASON = resolve_season(DAY)
LAST_N = int(os.getenv("NBA_LAST_N", "5"))

FIXTURES_PATH = os.getenv("FIXTURES_PATH", versioned_path(LEAGUE, "fixtures", "fixtures", DAY))
DEFAULT_PATH = versioned_path(LEAGUE, "team_strength", "team_strength", DAY)
OUT_PATH = os.getenv("OUT_PATH_TEAM_STRENGTH", DEFAULT_PATH)


def _read_fixtures(path: str) -> List[Dict[str, Any]]:
    if not Path(path).is_file():
        return []
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _points_total(score_block: Dict[str, Any] | None) -> int | None:
    if not score_block:
        return None
    for key in ("total", "points", "score"):
        val = score_block.get(key)
        if isinstance(val, (int, float)):
            return int(val)
    return None


def _extract_points(game: Dict[str, Any], team_id: int) -> tuple[int | None, int | None]:
    teams = game.get("teams") or {}
    home = teams.get("home") or {}
    away = teams.get("away") or {}
    scores = game.get("scores") or {}
    home_score = _points_total(scores.get("home") or {})
    away_score = _points_total(scores.get("away") or {})

    if home.get("id") == team_id:
        return home_score, away_score
    if away.get("id") == team_id:
        return away_score, home_score
    return None, None


def _recent_games(team_id: int) -> List[Dict[str, Any]]:
    payload, _ = api_get(
        "games",
        {"team": team_id, "league": NBA_LEAGUE_ID, "season": SEASON, "last": LAST_N},
        cache_ttl=12 * 3600,
    )
    return (payload or {}).get("response") or []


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

    out: List[Dict[str, Any]] = []
    for tid in sorted(team_ids):
        games = _recent_games(tid)
        recent = []
        pf = []
        pa = []
        for g in games:
            gid = g.get("id")
            gdate = g.get("date")
            pf_i, pa_i = _extract_points(g, tid)
            if pf_i is not None:
                pf.append(pf_i)
            if pa_i is not None:
                pa.append(pa_i)
            recent.append(
                {
                    "game_id": gid,
                    "date": gdate,
                    "points_for": pf_i,
                    "points_against": pa_i,
                }
            )

        games_n = len([x for x in pf if x is not None])
        pf_pg = (sum(pf) / len(pf)) if pf else None
        pa_pg = (sum(pa) / len(pa)) if pa else None

        out.append(
            {
                "team_id": tid,
                "team": team_names.get(tid) or "",
                "games": games_n,
                "pf_pg": pf_pg,
                "pa_pg": pa_pg,
                "recent_games": recent,
                "stats_unknown": games_n == 0,
                "as_of": date.fromisoformat(DAY).isoformat(),
            }
        )

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PATH).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK -> {OUT_PATH} (items={len(out)})")


if __name__ == "__main__":
    main()
