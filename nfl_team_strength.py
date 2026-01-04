import json
import os
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

import nflreadpy
import polars as pl

from nfl_utils import NFL_TEAM_NAMES, resolve_nfl_season, team_abbr, versioned_path

LEAGUE = os.getenv("LEAGUE", "nfl")
DAY = os.getenv("DAY", "").strip()
if not DAY:
    raise SystemExit("Falta DAY en .env (YYYY-MM-DD)")

SEASON = resolve_nfl_season(DAY)
LAST_N = int(os.getenv("NFL_LAST_N", "5"))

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
    for fx in fixtures:
        if fx.get("home"):
            abbr = team_abbr(fx["home"])
            if abbr:
                team_ids.add(abbr)
        if fx.get("away"):
            abbr = team_abbr(fx["away"])
            if abbr:
                team_ids.add(abbr)

    df = nflreadpy.load_schedules(seasons=[SEASON])
    df = df.filter(pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null())
    rows = df.select(
        [
            "week",
            "gameday",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
        ]
    ).to_dicts()

    out: List[Dict[str, Any]] = []
    for abbr in sorted(team_ids):
        games = []
        for r in rows:
            if r.get("home_team") == abbr:
                games.append(
                    {
                        "week": r.get("week"),
                        "date": r.get("gameday"),
                        "points_for": r.get("home_score"),
                        "points_against": r.get("away_score"),
                    }
                )
            elif r.get("away_team") == abbr:
                games.append(
                    {
                        "week": r.get("week"),
                        "date": r.get("gameday"),
                        "points_for": r.get("away_score"),
                        "points_against": r.get("home_score"),
                    }
                )

        games = sorted(
            games,
            key=lambda g: (g.get("date") or "", g.get("week") or 0),
        )
        recent = games[-LAST_N:] if games else []
        pf_vals = [g["points_for"] for g in recent if g.get("points_for") is not None]
        pa_vals = [g["points_against"] for g in recent if g.get("points_against") is not None]
        games_n = len(pf_vals)
        pf_pg = sum(pf_vals) / games_n if games_n else None
        pa_pg = sum(pa_vals) / games_n if games_n else None

        out.append(
            {
                "team": NFL_TEAM_NAMES.get(abbr, abbr),
                "team_abbr": abbr,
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
