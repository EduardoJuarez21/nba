import hashlib
import json
import os
import time
from datetime import date
from typing import Any, Dict, Optional

import requests
from dotenv import load_dotenv


def _cache_key(url: str, params: Dict[str, Any]) -> str:
    items = "&".join(f"{k}={params[k]}" for k in sorted(params.keys()))
    raw = f"{url}?{items}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _get_json_cached(url: str, params: Dict[str, Any], headers: Dict[str, str], cache_dir: str) -> Dict[str, Any]:
    os.makedirs(cache_dir, exist_ok=True)
    key = _cache_key(url, params)
    path = os.path.join(cache_dir, f"{key}.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    r = requests.get(url, params=params, headers=headers, timeout=30)
    if r.status_code >= 400:
        raise SystemExit(f"API-Football error {r.status_code}: {r.text[:800]}")
    data = r.json()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data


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
    league_id = (
        os.getenv(f"{league.upper()}_LEAGUE_ID")
        or os.getenv("API_FOOTBALL_LEAGUE_ID")
        or os.getenv("LIGAMX_LEAGUE_ID")
    )
    if not league_id:
        raise SystemExit("Falta <LEAGUE>_LEAGUE_ID o API_FOOTBALL_LEAGUE_ID en .env")

    day = os.getenv("DAY", date.today().isoformat())
    season = os.getenv("API_FOOTBALL_SEASON") or os.getenv("LIGAMX_SEASON") or str(date.fromisoformat(day).year)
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
        url_h2h = f"{base}/fixtures/headtohead"

        lineups = _get_json_cached(url_lineups, {"fixture": match_id}, headers, cache_dir)
        time.sleep(sleep_seconds)
        injuries = _get_json_cached(url_injuries, {"fixture": match_id}, headers, cache_dir)
        time.sleep(sleep_seconds)
        players = _get_json_cached(url_players, {"fixture": match_id}, headers, cache_dir)
        time.sleep(sleep_seconds)
        statistics = _get_json_cached(url_stats, {"fixture": match_id}, headers, cache_dir)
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
