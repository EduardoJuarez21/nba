import hashlib
import json
import os
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import requests
from dotenv import load_dotenv

from nfl_utils import normalize_team, versioned_path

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
ODDS_FORMAT = os.getenv("ODDS_FORMAT", "decimal").lower()
MARKETS = os.getenv("NFL_ODDS_MARKETS", "h2h,totals,spreads")

FIXTURES_PATH = os.getenv("FIXTURES_PATH", versioned_path(LEAGUE, "fixtures", "fixtures", DAY))
DEFAULT_PATH = versioned_path(LEAGUE, "odds", "odds", DAY)
OUT_PATH = os.getenv("OUT_PATH_ODDS", DEFAULT_PATH)

CACHE_DIR = Path(os.getenv("CACHE_DIR", f"./{DATA_DIR}/cache/oddsapi"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "43200"))
FORCE_REFRESH = os.getenv("FORCE_REFRESH", "false").lower() == "true"

TOTAL_MIN = float(os.getenv("NFL_TOTAL_MIN", "30"))
TOTAL_MAX = float(os.getenv("NFL_TOTAL_MAX", "70"))
SPREAD_MAX = float(os.getenv("NFL_SPREAD_MAX", "21"))
LOG_UNMATCHED = os.getenv("NFL_LOG_UNMATCHED", "true").lower() == "true"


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


def _read_fixtures(path: str) -> List[Dict[str, Any]]:
    if not Path(path).is_file():
        return []
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _to_utc_iso(dt_str: str) -> str:
    dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00")).astimezone(timezone.utc)
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _to_decimal(price: float) -> float:
    if ODDS_FORMAT == "american":
        if price > 0:
            return 1.0 + (price / 100.0)
        return 1.0 + (100.0 / abs(price))
    return float(price)


def _best_price_h2h(bookmakers: List[Dict[str, Any]], home: str, away: str) -> Dict[str, Any]:
    home_n = normalize_team(home)
    away_n = normalize_team(away)
    best = {"HOME": None, "AWAY": None}
    for b in bookmakers or []:
        bkey = b.get("key")
        for m in b.get("markets") or []:
            if m.get("key") != "h2h":
                continue
            for o in m.get("outcomes") or []:
                name = normalize_team(o.get("name", ""))
                price = o.get("price")
                if not isinstance(price, (int, float)):
                    continue
                dec_price = _to_decimal(float(price))
                if name == home_n:
                    cur = best["HOME"]
                    if cur is None or dec_price > cur["odds"]:
                        best["HOME"] = {"odds": dec_price, "book": bkey}
                elif name == away_n:
                    cur = best["AWAY"]
                    if cur is None or dec_price > cur["odds"]:
                        best["AWAY"] = {"odds": dec_price, "book": bkey}
    return best


def _best_price_totals(bookmakers: List[Dict[str, Any]]) -> Dict[str, Any]:
    lines: Dict[str, Dict[str, Any]] = {}
    for b in bookmakers or []:
        bkey = b.get("key")
        for m in b.get("markets") or []:
            if m.get("key") != "totals":
                continue
            for o in m.get("outcomes") or []:
                side = normalize_team(o.get("name", ""))
                point = o.get("point")
                price = o.get("price")
                if side not in ("over", "under"):
                    continue
                if not isinstance(point, (int, float)) or not isinstance(price, (int, float)):
                    continue
                if point < TOTAL_MIN or point > TOTAL_MAX:
                    continue
                dec_price = _to_decimal(float(price))
                line_key = str(float(point))
                if line_key not in lines:
                    lines[line_key] = {"over": None, "under": None}
                cur = lines[line_key][side]
                if cur is None or dec_price > cur["odds"]:
                    lines[line_key][side] = {"odds": dec_price, "book": bkey}
    return lines


def _best_price_spreads(bookmakers: List[Dict[str, Any]], home: str, away: str) -> Dict[str, Any]:
    lines: Dict[str, Dict[str, Any]] = {}
    home_n = normalize_team(home)
    away_n = normalize_team(away)
    for b in bookmakers or []:
        bkey = b.get("key")
        for m in b.get("markets") or []:
            if m.get("key") != "spreads":
                continue
            for o in m.get("outcomes") or []:
                name = normalize_team(o.get("name", ""))
                point = o.get("point")
                price = o.get("price")
                if not isinstance(point, (int, float)) or not isinstance(price, (int, float)):
                    continue
                if abs(point) > SPREAD_MAX:
                    continue
                dec_price = _to_decimal(float(price))
                if name == home_n:
                    side = "home"
                elif name == away_n:
                    side = "away"
                else:
                    continue
                line_key = str(abs(float(point)))
                if line_key not in lines:
                    lines[line_key] = {"home": None, "away": None}
                cur = lines[line_key][side]
                if cur is None or dec_price > cur["odds"]:
                    lines[line_key][side] = {"odds": dec_price, "book": bkey, "line": float(point)}
    return lines


def main() -> None:
    fixtures = _read_fixtures(FIXTURES_PATH)
    if not fixtures:
        Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
        Path(OUT_PATH).write_text(json.dumps([], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"OK -> {OUT_PATH} (items=0)")
        return

    url = f"https://api.the-odds-api.com/v4/sports/{SPORT}/odds"
    params = {
        "apiKey": API_KEY,
        "regions": REGIONS,
        "markets": MARKETS,
        "oddsFormat": ODDS_FORMAT,
        "dateFormat": "iso",
    }
    data = _get_json_cached(url, params, cache_salt=f"DAY={DAY}")
    odds_events = []
    for ev in data or []:
        ko = ev.get("commence_time")
        if not ko:
            continue
        kickoff_utc = _to_utc_iso(ko)
        odds_events.append(
            {
                "event_id": ev.get("id"),
                "kickoff_utc": kickoff_utc,
                "home": ev.get("home_team"),
                "away": ev.get("away_team"),
                "bookmakers": ev.get("bookmakers") or [],
            }
        )

    out: List[Dict[str, Any]] = []
    unmatched = []
    for fx in fixtures:
        ko = fx.get("utc_kickoff") or ""
        day = ko[:10]
        home = fx.get("home") or ""
        away = fx.get("away") or ""
        event_id = fx.get("event_id")

        best_event = None
        if event_id:
            best_event = next((ev for ev in odds_events if ev.get("event_id") == event_id), None)
        if not best_event:
            for ev in odds_events:
                if normalize_team(ev.get("home")) != normalize_team(home):
                    continue
                if normalize_team(ev.get("away")) != normalize_team(away):
                    continue
                ev_day = ev.get("kickoff_utc", "")[:10]
                if ev_day == day:
                    best_event = ev
                    break

        if not best_event:
            if LOG_UNMATCHED:
                unmatched.append(f"{home} vs {away} ({day})")
            continue

        bookmakers = best_event.get("bookmakers") or []
        best_ml = _best_price_h2h(bookmakers, home, away)
        best_totals = _best_price_totals(bookmakers)
        best_spreads = _best_price_spreads(bookmakers, home, away)

        out.append(
            {
                "game_id": fx.get("event_id") or fx.get("game_id"),
                "kickoff_utc": ko,
                "home": home,
                "away": away,
                "home_abbr": fx.get("home_abbr"),
                "away_abbr": fx.get("away_abbr"),
                "best": {
                    "ml": best_ml,
                    "totals_by_line": best_totals,
                    "spreads_by_line": best_spreads,
                },
            }
        )

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PATH).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK -> {OUT_PATH} (items={len(out)})")
    if LOG_UNMATCHED and unmatched:
        print(f"[nfl] odds unmatched fixtures={len(unmatched)}")
        for item in unmatched[:10]:
            print(f"[nfl] unmatched: {item}")


if __name__ == "__main__":
    main()
