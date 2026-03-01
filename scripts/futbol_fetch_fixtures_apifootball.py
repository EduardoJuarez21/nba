import hashlib
import json
import os
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict

import requests
from dotenv import load_dotenv

RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


def _to_utc_iso(dt_str: str) -> str:
    dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00")).astimezone(timezone.utc)
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _status_to_internal(short: str) -> str:
    short = (short or "").upper()
    if short in ("NS", "TBD"):
        return "SCHEDULED"
    if short in ("1H", "2H", "HT", "ET", "P", "BT", "LIVE"):
        return "TIMED"
    if short in ("FT", "AET", "PEN"):
        return "FINISHED"
    return short or "SCHEDULED"


def _cache_key(url: str, params: Dict[str, Any]) -> str:
    items = "&".join(f"{k}={params[k]}" for k in sorted(params.keys()))
    raw = f"{url}?{items}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _retry_delay_seconds(attempt: int, base_seconds: float, cap_seconds: float, retry_after: str | None) -> float:
    if retry_after:
        try:
            delay = float(retry_after)
            if delay > 0:
                return min(delay, cap_seconds)
        except ValueError:
            pass
    return min(cap_seconds, base_seconds * (2**attempt))


def _get_json_cached(
    url: str,
    params: Dict[str, Any],
    headers: Dict[str, str],
    cache_dir: str,
) -> Dict[str, Any]:
    retries = max(0, int(os.getenv("API_FOOTBALL_RETRIES", "3")))
    base_seconds = max(0.1, float(os.getenv("API_FOOTBALL_RETRY_BASE_SECONDS", "0.8")))
    cap_seconds = max(base_seconds, float(os.getenv("API_FOOTBALL_RETRY_MAX_SECONDS", "8.0")))
    timeout_seconds = max(1.0, float(os.getenv("API_FOOTBALL_TIMEOUT_SECONDS", "30")))
    last_error: str | None = None
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout_seconds)
        except requests.RequestException as exc:
            last_error = str(exc)
            if attempt >= retries:
                break
            delay = _retry_delay_seconds(attempt, base_seconds, cap_seconds, None)
            print(f"API-Football request failed ({exc}); retry in {delay:.1f}s [{attempt + 1}/{retries}]")
            time.sleep(delay)
            continue
        if r.status_code < 400:
            return r.json()
        if r.status_code in RETRYABLE_STATUSES and attempt < retries:
            delay = _retry_delay_seconds(
                attempt,
                base_seconds,
                cap_seconds,
                r.headers.get("Retry-After"),
            )
            print(f"API-Football temporary error {r.status_code}; retry in {delay:.1f}s [{attempt + 1}/{retries}]")
            time.sleep(delay)
            continue
        raise SystemExit(f"API-Football error {r.status_code}: {r.text[:800]}")
    raise SystemExit(f"API-Football request failed after retries: {last_error or 'unknown error'}")


def main() -> None:
    load_dotenv(override=False)

    api_key = os.getenv("API_FOOTBALL_KEY")
    if not api_key:
        raise SystemExit("Falta API_FOOTBALL_KEY en .env")

    DATA_DIR = os.getenv("DATA_DIR", "data")

    base = os.getenv("API_FOOTBALL_BASE", "https://v3.football.api-sports.io").rstrip("/")
    league = os.getenv("LEAGUE", "ligamx")
    league_env_key = f"{league.upper()}_LEAGUE_ID"
    league_id = os.getenv(league_env_key)
    if not league_id and league == "ligamx":
        league_id = os.getenv("API_FOOTBALL_LEAGUE_ID") or os.getenv("LIGAMX_LEAGUE_ID")
    if not league_id:
        raise SystemExit(f"Falta {league_env_key} en .env")

    day = os.getenv("DAY", date.today().isoformat())
    days_ahead = int(os.getenv("DAYS_AHEAD", "0"))
    season = os.getenv(f"{league.upper()}_SEASON") or os.getenv("API_FOOTBALL_SEASON") or os.getenv("LIGAMX_SEASON") or str(date.fromisoformat(day).year)
    timezone_param = os.getenv("API_FOOTBALL_TIMEZONE", "")

    default_path = f"./{DATA_DIR}/fuente/{league}/fixtures/fixtures_{day}.json"
    fixtures_path = os.getenv("FIXTURES_PATH", default_path)

    cache_dir = os.getenv("CACHE_DIR_API_FOOTBALL", f"./{DATA_DIR}/cache/api_football")
    sleep_seconds = float(os.getenv("SLEEP_SECONDS", "0.2"))

    base_day = date.fromisoformat(day)
    date_from = base_day.isoformat()
    date_to = (base_day + timedelta(days=days_ahead)).isoformat()

    url = f"{base}/fixtures"
    params = {"league": league_id, "season": season, "from": date_from, "to": date_to}
    if timezone_param:
        params["timezone"] = timezone_param
    headers = {"x-apisports-key": api_key}

    data = _get_json_cached(url, params, headers, cache_dir)
    if data.get("errors"):
        raise SystemExit(f"API-Football error payload: {data.get('errors')}")

    fixtures = []
    for item in data.get("response", []):
        fx = item.get("fixture") or {}
        teams = item.get("teams") or {}
        league_obj = item.get("league") or {}
        goals = item.get("goals") or {}
        status = fx.get("status") or {}

        home = (teams.get("home") or {}).get("name")
        away = (teams.get("away") or {}).get("name")
        home_id = (teams.get("home") or {}).get("id")
        away_id = (teams.get("away") or {}).get("id")
        kickoff = fx.get("date")
        if not fx.get("id") or not kickoff or not home or not away:
            continue

        fixtures.append(
            {
                "match_id": fx.get("id"),
                "utc_kickoff": _to_utc_iso(kickoff),
                "status": _status_to_internal(status.get("short")),
                "matchday": league_obj.get("round"),
                "home": home,
                "away": away,
                "home_id": home_id,
                "away_id": away_id,
                "score": {"home": goals.get("home"), "away": goals.get("away")},
            }
        )

    os.makedirs(os.path.dirname(fixtures_path) or ".", exist_ok=True)
    with open(fixtures_path, "w", encoding="utf-8") as f:
        json.dump(fixtures, f, ensure_ascii=False, indent=2)

    print(f"OK -> {fixtures_path} (items={len(fixtures)})")
    time.sleep(sleep_seconds)


if __name__ == "__main__":
    main()
