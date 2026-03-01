import hashlib
import json
import os
import time
from datetime import date
from typing import Any, Dict, Optional

import requests
from dotenv import load_dotenv

RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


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


def _get_json_cached(url: str, params: Dict[str, Any], headers: Dict[str, str], cache_dir: str) -> Dict[str, Any]:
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


def _get_team_stats(
    base: str,
    headers: Dict[str, str],
    cache_dir: str,
    league_id: str,
    season: str,
    team_id: Optional[int],
    memo: Dict[int, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not team_id:
        return None
    if team_id in memo:
        return memo[team_id]
    url = f"{base}/teams/statistics"
    params = {"league": league_id, "season": season, "team": team_id}
    data = _get_json_cached(url, params, headers, cache_dir)
    memo[team_id] = data
    return data


def main() -> None:
    load_dotenv(override=False)

    api_key = os.getenv("API_FOOTBALL_KEY")
    if not api_key:
        raise SystemExit("Falta API_FOOTBALL_KEY en .env")

    DATA_DIR = os.getenv("DATA_DIR", "data")

    league = os.getenv("LEAGUE", "ligamx")
    league_env_key = f"{league.upper()}_LEAGUE_ID"
    league_id = os.getenv(league_env_key)
    if not league_id and league == "ligamx":
        league_id = os.getenv("API_FOOTBALL_LEAGUE_ID") or os.getenv("LIGAMX_LEAGUE_ID")
    if not league_id:
        raise SystemExit(f"Falta {league_env_key} en .env")

    day = os.getenv("DAY", date.today().isoformat())
    season = os.getenv(f"{league.upper()}_SEASON") or os.getenv("API_FOOTBALL_SEASON") or os.getenv("LIGAMX_SEASON") or str(date.fromisoformat(day).year)
    base = os.getenv("API_FOOTBALL_BASE", "https://v3.football.api-sports.io").rstrip("/")
    headers = {"x-apisports-key": api_key}
    cache_dir = os.getenv("CACHE_DIR_API_FOOTBALL", f"./{DATA_DIR}/cache/api_football")

    default_fixtures = f"./{DATA_DIR}/fuente/{league}/fixtures/fixtures_{day}.json"
    fixtures_path = os.getenv("FIXTURES_PATH", default_fixtures)

    default_out = f"./{DATA_DIR}/fuente/{league}/enriched/enriched_{day}.json"
    out_path = os.getenv("OUT_PATH_ENRICHED", os.getenv("OUT_PATH", default_out))

    team_stats_path = os.getenv(
        "OUT_PATH_TEAM_STATS",
        f"./{DATA_DIR}/fuente/{league}/team_stats/team_stats_{day}.json",
    )
    standings_path = os.getenv(
        "OUT_PATH_STANDINGS",
        f"./{DATA_DIR}/fuente/{league}/standings/standings_{day}.json",
    )

    sleep_seconds = float(os.getenv("SLEEP_SECONDS", "0.2"))

    if not os.path.exists(fixtures_path):
        raise SystemExit(f"No existe FIXTURES_PATH: {fixtures_path}")

    with open(fixtures_path, "r", encoding="utf-8") as f:
        fixtures = json.load(f)

    if not fixtures:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump([], f, ensure_ascii=False, indent=2)
        print(f"OK -> {out_path} (items=0)")
        return

    standings_url = f"{base}/standings"
    standings = _get_json_cached(
        standings_url,
        {"league": league_id, "season": season},
        headers,
        cache_dir,
    )
    time.sleep(sleep_seconds)

    team_stats_memo: Dict[int, Dict[str, Any]] = {}
    enriched = []

    for i, fx in enumerate(fixtures, start=1):
        match_id = fx.get("match_id")
        home_id = fx.get("home_id")
        away_id = fx.get("away_id")
        if not match_id:
            continue

        url_lineups = f"{base}/fixtures/lineups"
        url_injuries = f"{base}/injuries"
        url_players = f"{base}/players"
        url_stats = f"{base}/fixtures/statistics"
        url_predictions = f"{base}/predictions"
        url_h2h = f"{base}/fixtures/headtohead"

        lineups = _get_json_cached(url_lineups, {"fixture": match_id}, headers, cache_dir)
        time.sleep(sleep_seconds)
        injuries = _get_json_cached(url_injuries, {"fixture": match_id}, headers, cache_dir)
        time.sleep(sleep_seconds)
        players = _get_json_cached(url_players, {"fixture": match_id}, headers, cache_dir)
        time.sleep(sleep_seconds)
        statistics = _get_json_cached(url_stats, {"fixture": match_id}, headers, cache_dir)
        time.sleep(sleep_seconds)
        predictions = _get_json_cached(url_predictions, {"fixture": match_id}, headers, cache_dir)
        time.sleep(sleep_seconds)

        h2h = None
        if home_id and away_id:
            h2h = _get_json_cached(url_h2h, {"h2h": f"{home_id}-{away_id}"}, headers, cache_dir)
            time.sleep(sleep_seconds)

        home_stats = _get_team_stats(base, headers, cache_dir, league_id, season, home_id, team_stats_memo)
        time.sleep(sleep_seconds)
        away_stats = _get_team_stats(base, headers, cache_dir, league_id, season, away_id, team_stats_memo)
        time.sleep(sleep_seconds)

        enriched.append(
            {
                "match_id": match_id,
                "match": fx,
                "lineups": lineups,
                "injuries": injuries,
                "players": players,
                "fixture_statistics": statistics,
                "predictions": predictions,
                "head2head": h2h,
                "teams_statistics": {"home": home_stats, "away": away_stats},
                "standings": standings,
            }
        )

        print(f"[{i}/{len(fixtures)}] OK match_id={match_id}")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(enriched, f, ensure_ascii=False, indent=2)

    os.makedirs(os.path.dirname(team_stats_path) or ".", exist_ok=True)
    with open(team_stats_path, "w", encoding="utf-8") as f:
        json.dump(team_stats_memo, f, ensure_ascii=False, indent=2)

    os.makedirs(os.path.dirname(standings_path) or ".", exist_ok=True)
    with open(standings_path, "w", encoding="utf-8") as f:
        json.dump(standings, f, ensure_ascii=False, indent=2)

    print(f"OK -> {out_path} (items={len(enriched)})")
    print(f"OK -> {team_stats_path} (teams={len(team_stats_memo)})")
    print(f"OK -> {standings_path}")


if __name__ == "__main__":
    main()
