import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import requests
from dotenv import load_dotenv

from nfl_utils import NFL_TEAM_NAMES, team_abbr, versioned_path

ENV_PATH = Path(os.getenv("ENV_PATH", ".env"))
if ENV_PATH.is_file():
    load_dotenv(ENV_PATH, override=False)

LEAGUE = os.getenv("LEAGUE", "nfl")
DATA_DIR = os.getenv("DATA_DIR", "data")
DAY = os.getenv("DAY", "").strip()
if not DAY:
    raise SystemExit("Falta DAY en .env (YYYY-MM-DD)")

FIXTURES_PATH = os.getenv("FIXTURES_PATH", versioned_path(LEAGUE, "fixtures", "fixtures", DAY))
DEFAULT_PATH = versioned_path(LEAGUE, "injuries", "injuries", DAY)
OUT_PATH = os.getenv("OUT_PATH_INJURIES", DEFAULT_PATH)

CACHE_DIR = Path(os.getenv("NFL_INJURY_CACHE_DIR", f"./{DATA_DIR}/cache/nfl_injuries"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_TTL_SECONDS = int(os.getenv("NFL_INJURY_CACHE_TTL_SECONDS", "86400"))
FORCE_REFRESH = os.getenv("FORCE_REFRESH", "false").lower() == "true"

SLEEPER_URL = "https://api.sleeper.app/v1/players/nfl"
SKILL_POS = {"QB", "RB", "WR", "TE"}


def _read_fixtures(path: str) -> List[Dict[str, Any]]:
    if not Path(path).is_file():
        return []
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _get_sleeper_players() -> Dict[str, Any]:
    fp = CACHE_DIR / "players_nfl.json"
    if not FORCE_REFRESH and fp.exists():
        age = time.time() - fp.stat().st_mtime
        if age <= CACHE_TTL_SECONDS:
            return json.loads(fp.read_text(encoding="utf-8"))
    r = requests.get(SLEEPER_URL, timeout=30)
    if r.status_code >= 400:
        raise SystemExit(f"Error Sleeper: {r.status_code} {r.text[:200]}")
    fp.write_text(r.text, encoding="utf-8")
    return r.json()


def main() -> None:
    fixtures = _read_fixtures(FIXTURES_PATH)
    teams = set()
    for fx in fixtures:
        if fx.get("home"):
            teams.add(team_abbr(fx["home"]) or "")
        if fx.get("away"):
            teams.add(team_abbr(fx["away"]) or "")
    teams.discard("")

    injuries_unknown = False
    try:
        players = _get_sleeper_players()
    except Exception:
        players = {}
        injuries_unknown = True

    by_team: Dict[str, List[Dict[str, Any]]] = {t: [] for t in teams}
    for p in (players or {}).values():
        team = p.get("team")
        if not team or team not in teams:
            continue
        pos = p.get("position")
        if pos not in SKILL_POS:
            continue
        status = p.get("injury_status") or p.get("status")
        if not status:
            continue
        by_team[team].append(
            {
                "player": p.get("full_name") or p.get("first_name"),
                "position": pos,
                "status": status,
                "body_part": p.get("injury_body_part"),
                "notes": p.get("injury_notes"),
            }
        )

    out = {
        "injuries_unknown": injuries_unknown,
        "teams": {
            NFL_TEAM_NAMES.get(t, t): items for t, items in by_team.items()
        },
    }

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PATH).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK -> {OUT_PATH} (teams={len(by_team)})")


if __name__ == "__main__":
    main()
