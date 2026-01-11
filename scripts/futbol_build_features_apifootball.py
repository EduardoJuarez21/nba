import json
import os
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict

import requests
from dotenv import load_dotenv


def _to_utc(dt_str: str) -> datetime:
    return datetime.fromisoformat(dt_str.replace("Z", "+00:00")).astimezone(timezone.utc)


def _build_form(matches, cutoff_dt: datetime, n: int) -> Dict[str, Any]:
    prior = [m for m in matches if m["utc"] < cutoff_dt]
    last = prior[-n:]
    if not last:
        return {"n": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0, "seq": []}

    w = sum(1 for m in last if m["res"] == "W")
    d = sum(1 for m in last if m["res"] == "D")
    l = sum(1 for m in last if m["res"] == "L")
    gf = sum(m["gf"] for m in last)
    ga = sum(m["ga"] for m in last)
    seq = [m["res"] for m in last]

    return {"n": len(last), "w": w, "d": d, "l": l, "gf": gf, "ga": ga, "seq": seq}


def _per_game(stats: dict) -> dict:
    games = stats.get("games", 0)
    if games <= 0:
        return {"games": 0, "gf_pg": None, "ga_pg": None}
    return {"games": games, "gf_pg": stats["gf"] / games, "ga_pg": stats["ga"] / games}


def _last_match_before(matches: list[dict], cutoff_dt: datetime) -> dict | None:
    for m in reversed(matches or []):
        if m.get("utc") and m["utc"] < cutoff_dt:
            return m
    return None


def _standings_map(standings_payload: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    league = (standings_payload.get("response") or [{}])[0].get("league") or {}
    rows = (league.get("standings") or [[]])[0]
    for row in rows or []:
        team = row.get("team") or {}
        tid = team.get("id")
        if tid is None:
            continue
        out[int(tid)] = row
    return out


def _extract_team_stats(stats_payload: Dict[str, Any]) -> Dict[str, Any]:
    if not stats_payload:
        return {}
    resp = stats_payload.get("response") or {}
    goals = resp.get("goals") or {}
    gf_avg = (goals.get("for") or {}).get("average") or {}
    ga_avg = (goals.get("against") or {}).get("average") or {}
    return {
        "goals_for_avg": gf_avg.get("total"),
        "goals_against_avg": ga_avg.get("total"),
        "clean_sheets": (resp.get("clean_sheet") or {}).get("total"),
        "failed_to_score": (resp.get("failed_to_score") or {}).get("total"),
    }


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
    days_ahead = int(os.getenv("DAYS_AHEAD", "0"))
    lookback_days = int(os.getenv("LOOKBACK_DAYS", "90"))
    form_n = int(os.getenv("FORM_N", "5"))
    season = os.getenv("API_FOOTBALL_SEASON") or os.getenv("LIGAMX_SEASON") or str(date.fromisoformat(day).year)
    base = os.getenv("API_FOOTBALL_BASE", "https://v3.football.api-sports.io").rstrip("/")
    headers = {"x-apisports-key": api_key}

    fixtures_path = os.getenv("FIXTURES_PATH", f"./{DATA_DIR}/fuente/{league}/fixtures/fixtures_{day}.json")
    out_path = os.getenv(
        "OUT_PATH_FEATURES",
        os.getenv("OUT_PATH", f"./{DATA_DIR}/fuente/{league}/features/ready_context_strong_{day}.json"),
    )

    standings_path = os.getenv("OUT_PATH_STANDINGS", f"./{DATA_DIR}/fuente/{league}/standings/standings_{day}.json")
    team_stats_path = os.getenv("OUT_PATH_TEAM_STATS", f"./{DATA_DIR}/fuente/{league}/team_stats/team_stats_{day}.json")

    if not os.path.exists(fixtures_path):
        raise SystemExit(f"No existe {fixtures_path}. Ejecuta el script de fixtures.")

    with open(fixtures_path, "r", encoding="utf-8") as f:
        fixtures = json.load(f)

    base_day = date.fromisoformat(day)
    fixtures_to = base_day + timedelta(days=days_ahead)

    history_from = (base_day - timedelta(days=lookback_days)).isoformat()
    history_to = fixtures_to.isoformat()

    status_param = os.getenv("API_FOOTBALL_FINISHED_STATUS", "FT")
    params = {
        "league": league_id,
        "season": season,
        "from": history_from,
        "to": history_to,
        "status": status_param,
    }
    url = f"{base}/fixtures"
    r = requests.get(url, params=params, headers=headers, timeout=30)
    if r.status_code >= 400:
        raise SystemExit(f"API-Football error {r.status_code}: {r.text[:800]}")
    history_payload = r.json()

    team_history = defaultdict(list)
    overall = defaultdict(lambda: {"games": 0, "gf": 0, "ga": 0})
    home_stats = defaultdict(lambda: {"games": 0, "gf": 0, "ga": 0})
    away_stats = defaultdict(lambda: {"games": 0, "gf": 0, "ga": 0})

    league_games = 0
    league_goals = 0
    league_home_goals = 0
    league_away_goals = 0

    for item in history_payload.get("response", []):
        fx = item.get("fixture") or {}
        teams = item.get("teams") or {}
        goals = item.get("goals") or {}
        home = (teams.get("home") or {}).get("name")
        away = (teams.get("away") or {}).get("name")
        hg = goals.get("home")
        ag = goals.get("away")
        utc_date = fx.get("date")
        if not home or not away or not isinstance(hg, int) or not isinstance(ag, int) or not utc_date:
            continue

        kickoff = _to_utc(utc_date)
        home_res = "W" if hg > ag else "L" if hg < ag else "D"
        away_res = "W" if ag > hg else "L" if ag < hg else "D"

        team_history[home].append({"utc": kickoff, "res": home_res, "gf": hg, "ga": ag})
        team_history[away].append({"utc": kickoff, "res": away_res, "gf": ag, "ga": hg})

        overall[home]["games"] += 1
        overall[home]["gf"] += hg
        overall[home]["ga"] += ag
        overall[away]["games"] += 1
        overall[away]["gf"] += ag
        overall[away]["ga"] += hg

        home_stats[home]["games"] += 1
        home_stats[home]["gf"] += hg
        home_stats[home]["ga"] += ag
        away_stats[away]["games"] += 1
        away_stats[away]["gf"] += ag
        away_stats[away]["ga"] += hg

        league_games += 1
        league_goals += hg + ag
        league_home_goals += hg
        league_away_goals += ag

    for team in team_history:
        team_history[team].sort(key=lambda x: x["utc"])

    league_gpg = (league_goals / league_games) if league_games else 0.0
    league_home_gpg = (league_home_goals / league_games) if league_games else 0.0
    league_away_gpg = (league_away_goals / league_games) if league_games else 0.0

    standings_map: Dict[int, Dict[str, Any]] = {}
    if os.path.exists(standings_path):
        with open(standings_path, "r", encoding="utf-8") as f:
            standings_map = _standings_map(json.load(f))

    team_stats_raw: Dict[str, Any] = {}
    if os.path.exists(team_stats_path):
        with open(team_stats_path, "r", encoding="utf-8") as f:
            team_stats_raw = json.load(f)

    ready = []
    for fx in fixtures:
        kickoff = _to_utc(fx["utc_kickoff"]) if fx.get("utc_kickoff") else None
        home = fx.get("home")
        away = fx.get("away")
        home_id = fx.get("home_id")
        away_id = fx.get("away_id")

        home_form = _build_form(team_history.get(home, []), kickoff, form_n) if kickoff and home else None
        away_form = _build_form(team_history.get(away, []), kickoff, form_n) if kickoff and away else None

        home_home = _per_game(home_stats.get(home, {})) if home else {"games": 0, "gf_pg": None, "ga_pg": None}
        away_away = _per_game(away_stats.get(away, {})) if away else {"games": 0, "gf_pg": None, "ga_pg": None}

        home_overall = _per_game(overall.get(home, {})) if home else {"games": 0, "gf_pg": None, "ga_pg": None}
        away_overall = _per_game(overall.get(away, {})) if away else {"games": 0, "gf_pg": None, "ga_pg": None}

        home_attack = (home_overall["gf_pg"] / league_gpg) if league_gpg and home_overall["gf_pg"] is not None else None
        home_defense = (home_overall["ga_pg"] / league_gpg) if league_gpg and home_overall["ga_pg"] is not None else None
        away_attack = (away_overall["gf_pg"] / league_gpg) if league_gpg and away_overall["gf_pg"] is not None else None
        away_defense = (away_overall["ga_pg"] / league_gpg) if league_gpg and away_overall["ga_pg"] is not None else None

        home_rank = standings_map.get(int(home_id), {}).get("rank") if home_id else None
        away_rank = standings_map.get(int(away_id), {}).get("rank") if away_id else None
        home_points = (standings_map.get(int(home_id), {}).get("points") if home_id else None)
        away_points = (standings_map.get(int(away_id), {}).get("points") if away_id else None)
        home_gd = (standings_map.get(int(home_id), {}).get("goalsDiff") if home_id else None)
        away_gd = (standings_map.get(int(away_id), {}).get("goalsDiff") if away_id else None)

        home_stats_payload = team_stats_raw.get(str(home_id)) or {}
        away_stats_payload = team_stats_raw.get(str(away_id)) or {}

        home_last = _last_match_before(team_history.get(home, []), kickoff) if kickoff and home else None
        away_last = _last_match_before(team_history.get(away, []), kickoff) if kickoff and away else None
        home_last_utc = home_last["utc"].isoformat().replace("+00:00", "Z") if home_last else None
        away_last_utc = away_last["utc"].isoformat().replace("+00:00", "Z") if away_last else None
        home_rest_days = (
            (kickoff - home_last["utc"]).total_seconds() / 86400.0 if kickoff and home_last else None
        )
        away_rest_days = (
            (kickoff - away_last["utc"]).total_seconds() / 86400.0 if kickoff and away_last else None
        )

        ready.append(
            {
                "match": fx,
                "context": {
                    "home_form": home_form,
                    "away_form": away_form,
                    "home_home_split": home_home,
                    "away_away_split": away_away,
                    "home_attack_strength": home_attack,
                    "home_defense_strength": home_defense,
                    "away_attack_strength": away_attack,
                    "away_defense_strength": away_defense,
                    "league_home_gpg": league_home_gpg or None,
                    "league_away_gpg": league_away_gpg or None,
                    "league_avg_total_goals": league_gpg or None,
                    "home_rank": home_rank,
                    "away_rank": away_rank,
                    "home_points": home_points,
                    "away_points": away_points,
                    "home_goal_diff": home_gd,
                    "away_goal_diff": away_gd,
                    "home_team_stats": _extract_team_stats(home_stats_payload),
                    "away_team_stats": _extract_team_stats(away_stats_payload),
                    "home_last_match_utc": home_last_utc,
                    "away_last_match_utc": away_last_utc,
                    "home_rest_days": home_rest_days,
                    "away_rest_days": away_rest_days,
                },
            }
        )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ready, f, ensure_ascii=False, indent=2)

    print(f"OK -> {out_path}")


if __name__ == "__main__":
    main()
