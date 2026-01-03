import json
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List

from nba_utils import versioned_path

LEAGUE = os.getenv("LEAGUE", "nba")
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


def _days_between(day_a: str, day_b: str) -> int | None:
    try:
        a = date.fromisoformat(day_a[:10])
        b = date.fromisoformat(day_b[:10])
    except Exception:
        return None
    return (a - b).days


def _rest_flags(recent_games: List[Dict[str, Any]]) -> Dict[str, Any]:
    today = date.fromisoformat(DAY)
    past = []
    for g in recent_games:
        gd = g.get("date")
        if not gd:
            continue
        try:
            d = date.fromisoformat(gd[:10])
        except Exception:
            continue
        if d <= today:
            past.append(d)
    past = sorted(past, reverse=True)
    last_game = past[0] if past else None
    rest_days = (today - last_game).days if last_game else None
    recent_4 = [d for d in past if (today - d).days <= 3]
    return {
        "rest_days": rest_days,
        "b2b": rest_days is not None and rest_days <= 1,
        "three_in_four": len(recent_4) >= 3,
    }


def _injury_flags(injuries: Dict[str, Any]) -> Dict[str, Any]:
    counts = {k: 0 for k in ("OUT", "DOUBTFUL", "QUESTIONABLE", "PROBABLE", "AVAILABLE")}
    for item in injuries or []:
        st = (item.get("status") or "").upper()
        if st in counts:
            counts[st] += 1
    return {
        "counts": counts,
        "has_out_or_doubtful": counts["OUT"] > 0 or counts["DOUBTFUL"] > 0,
    }


def main() -> None:
    fixtures = _read_json(FIXTURES_PATH) or []
    odds = _read_json(ODDS_PATH) or []
    strength = _read_json(STRENGTH_PATH) or []
    injuries = _read_json(INJURIES_PATH) or {}

    odds_by_game = {str(o.get("game_id")): o for o in odds}
    strength_by_team = {str(s.get("team_id")): s for s in strength}
    injuries_by_team = (injuries.get("teams") or {}) if isinstance(injuries, dict) else {}
    injuries_unknown = bool(injuries.get("injuries_unknown")) if isinstance(injuries, dict) else True

    out: List[Dict[str, Any]] = []
    for fx in fixtures:
        home_id = str(fx.get("home_team_id") or "")
        away_id = str(fx.get("away_team_id") or "")
        home_strength = strength_by_team.get(home_id, {})
        away_strength = strength_by_team.get(away_id, {})

        home_rest = _rest_flags(home_strength.get("recent_games") or [])
        away_rest = _rest_flags(away_strength.get("recent_games") or [])

        home_inj = injuries_by_team.get(fx.get("home") or "", [])
        away_inj = injuries_by_team.get(fx.get("away") or "", [])

        context = {
            "home_strength": home_strength,
            "away_strength": away_strength,
            "home_rest": home_rest,
            "away_rest": away_rest,
            "injuries_unknown": injuries_unknown,
            "home_injuries": home_inj,
            "away_injuries": away_inj,
            "home_injury_flags": _injury_flags(home_inj),
            "away_injury_flags": _injury_flags(away_inj),
        }

        out.append(
            {
                "match": fx,
                "odds": odds_by_game.get(str(fx.get("game_id"))),
                "context": context,
            }
        )

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PATH).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK -> {OUT_PATH} (items={len(out)})")


if __name__ == "__main__":
    main()
