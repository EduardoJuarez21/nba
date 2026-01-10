import json
import os
from pathlib import Path
from typing import Any, Dict, List

from nfl_utils import NFL_TEAM_NAMES, team_abbr, versioned_path

LEAGUE = os.getenv("LEAGUE", "nfl")
DAY = os.getenv("DAY", "").strip()
if not DAY:
    raise SystemExit("Falta DAY en .env (YYYY-MM-DD)")

FIXTURES_PATH = os.getenv("FIXTURES_PATH", versioned_path(LEAGUE, "fixtures", "fixtures", DAY))
ODDS_PATH = os.getenv("OUT_PATH_ODDS", versioned_path(LEAGUE, "odds", "odds", DAY))
STRENGTH_PATH = os.getenv("OUT_PATH_TEAM_STRENGTH", versioned_path(LEAGUE, "team_strength", "team_strength", DAY))
INJURIES_PATH = os.getenv("OUT_PATH_INJURIES", versioned_path(LEAGUE, "injuries", "injuries", DAY))
DEFAULT_PATH = versioned_path(LEAGUE, "features", "ready_context", DAY)
OUT_PATH = os.getenv("OUT_PATH_FEATURES", DEFAULT_PATH)


def _read_json(path: str) -> Any:
    if not Path(path).is_file():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _injury_flags(injuries: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {"QB": 0, "SKILL": 0}
    for item in injuries or []:
        pos = (item.get("position") or "").upper()
        if pos == "QB":
            out["QB"] += 1
        elif pos in ("RB", "WR", "TE"):
            out["SKILL"] += 1
    return out


def main() -> None:
    fixtures = _read_json(FIXTURES_PATH) or []
    odds = _read_json(ODDS_PATH) or []
    strength = _read_json(STRENGTH_PATH) or []
    injuries = _read_json(INJURIES_PATH) or {}

    odds_by_game = {str(o.get("game_id")): o for o in odds}
    strength_by_abbr = {s.get("team_abbr"): s for s in strength}
    injuries_by_team = (injuries.get("teams") or {}) if isinstance(injuries, dict) else {}
    injuries_unknown = bool(injuries.get("injuries_unknown")) if isinstance(injuries, dict) else True

    out: List[Dict[str, Any]] = []
    for fx in fixtures:
        home = fx.get("home") or ""
        away = fx.get("away") or ""
        home_abbr = fx.get("home_abbr") or team_abbr(home)
        away_abbr = fx.get("away_abbr") or team_abbr(away)

        home_strength = strength_by_abbr.get(home_abbr, {})
        away_strength = strength_by_abbr.get(away_abbr, {})

        home_inj = injuries_by_team.get(NFL_TEAM_NAMES.get(home_abbr, home_abbr), [])
        away_inj = injuries_by_team.get(NFL_TEAM_NAMES.get(away_abbr, away_abbr), [])

        context = {
            "home_strength": home_strength,
            "away_strength": away_strength,
            "injuries_unknown": injuries_unknown,
            "home_injuries": home_inj,
            "away_injuries": away_inj,
            "home_injury_flags": _injury_flags(home_inj),
            "away_injury_flags": _injury_flags(away_inj),
        }

        out.append(
            {
                "match": fx,
                "odds": odds_by_game.get(str(fx.get("event_id") or fx.get("game_id"))),
                "context": context,
            }
        )

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PATH).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK -> {OUT_PATH} (items={len(out)})")


if __name__ == "__main__":
    main()
