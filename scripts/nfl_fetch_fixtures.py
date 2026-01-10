import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import requests
from dotenv import load_dotenv

from nfl_utils import team_abbr, versioned_path

ENV_PATH = Path(os.getenv("ENV_PATH", ".env"))
if ENV_PATH.is_file():
    load_dotenv(ENV_PATH, override=False)

API_KEY = os.getenv("ODDS_API_KEY")
if not API_KEY:
    raise SystemExit("Falta ODDS_API_KEY en .env")

LEAGUE = os.getenv("LEAGUE", "nfl")
DATA_DIR = os.getenv("DATA_DIR", "data")
DAY = os.getenv("DAY", "").strip()
if not DAY:
    raise SystemExit("Falta DAY en .env (YYYY-MM-DD)")

SPORT = os.getenv("NFL_ODDS_SPORT", "americanfootball_nfl")
REGIONS = os.getenv("NFL_ODDS_REGIONS", os.getenv("ODDS_REGIONS", "us"))
ODDS_FORMAT = os.getenv("ODDS_FORMAT", "decimal")
MARKETS = os.getenv("NFL_ODDS_MARKETS", "h2h,totals,spreads")

ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"

DEFAULT_PATH = versioned_path(LEAGUE, "fixtures", "fixtures", DAY)
OUT_PATH = os.getenv("FIXTURES_PATH", DEFAULT_PATH)

CACHE_DIR = Path(os.getenv("CACHE_DIR", f"./{DATA_DIR}/cache/oddsapi"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "43200"))
FORCE_REFRESH = os.getenv("FORCE_REFRESH", "false").lower() == "true"


def _cache_key(url: str, params: Dict[str, Any], salt: str = "") -> str:
    items = "&".join(f"{k}={params[k]}" for k in sorted(params.keys()))
    raw = f"{url}?{items}|{salt}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _get_json_cached(url: str, params: Dict[str, Any], cache_salt: str = "") -> Any:
    key = _cache_key(url, params, cache_salt)
    fp = CACHE_DIR / f"{key}.json"

    if not FORCE_REFRESH and fp.exists():
        age = time.time() - fp.stat().st_mtime
        if age <= CACHE_TTL_SECONDS:
            return json.loads(fp.read_text(encoding="utf-8"))

    r = requests.get(url, params=params, timeout=30)
    if r.status_code >= 400:
        raise SystemExit(f"Error consultando Odds API: {r.status_code} {r.text[:800]}")
    fp.write_text(r.text, encoding="utf-8")
    return r.json()


def _to_utc_iso(dt_str: str) -> str:
    dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00")).astimezone(timezone.utc)
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _from_odds_api() -> List[Dict[str, Any]]:
    url = f"https://api.the-odds-api.com/v4/sports/{SPORT}/odds"
    params = {
        "apiKey": API_KEY,
        "regions": REGIONS,
        "markets": MARKETS,
        "oddsFormat": ODDS_FORMAT,
        "dateFormat": "iso",
    }
    data = _get_json_cached(url, params, cache_salt=f"DAY={DAY}")
    fixtures: List[Dict[str, Any]] = []
    for ev in data or []:
        ko = ev.get("commence_time")
        if not ko:
            continue
        kickoff_utc = _to_utc_iso(ko)
        if kickoff_utc[:10] != DAY:
            continue
        home = ev.get("home_team") or ""
        away = ev.get("away_team") or ""
        fixtures.append(
            {
                "event_id": ev.get("id"),
                "utc_kickoff": kickoff_utc,
                "home": home,
                "away": away,
                "home_abbr": team_abbr(home),
                "away_abbr": team_abbr(away),
            }
        )
    return fixtures


def _from_espn() -> List[Dict[str, Any]]:
    dates = DAY.replace("-", "")
    r = requests.get(ESPN_SCOREBOARD, params={"dates": dates}, timeout=30)
    if r.status_code >= 400:
        raise SystemExit(f"Error ESPN scoreboard: {r.status_code} {r.text[:200]}")
    data = r.json()
    fixtures = []
    for ev in data.get("events") or []:
        kickoff = ev.get("date")
        comps = ev.get("competitions") or []
        if not kickoff or not comps:
            continue
        comp = comps[0]
        competitors = comp.get("competitors") or []
        home = next((c for c in competitors if c.get("homeAway") == "home"), {})
        away = next((c for c in competitors if c.get("homeAway") == "away"), {})
        home_team = (home.get("team") or {}).get("displayName") or ""
        away_team = (away.get("team") or {}).get("displayName") or ""
        fixtures.append(
            {
                "event_id": ev.get("id"),
                "utc_kickoff": kickoff,
                "home": home_team,
                "away": away_team,
                "home_abbr": team_abbr(home_team),
                "away_abbr": team_abbr(away_team),
            }
        )
    return fixtures


def main() -> None:
    fixtures = _from_odds_api()
    if not fixtures:
        fixtures = _from_espn()

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PATH).write_text(json.dumps(fixtures, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK -> {OUT_PATH} (items={len(fixtures)})")


if __name__ == "__main__":
    main()
