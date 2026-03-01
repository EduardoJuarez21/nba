import json
import os
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict

import requests
from dotenv import load_dotenv


def _to_utc(dt_str: str) -> datetime:
    return datetime.fromisoformat(dt_str.replace("Z", "+00:00")).astimezone(timezone.utc)


def _get_xg(stats_payload: list) -> float | None:
    """Extracts expected_goals from the list of statistics."""
    for stat in stats_payload:
        if stat.get("type") == "expected_goals":
            val = stat.get("value")
            if val is not None:
                try:
                    return float(val)
                except (ValueError, TypeError):
                    return None
    return None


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

    points_map = {"W": 3, "D": 1, "L": 0}
    
    # Weighted calculation (linear 1..n)
    weights = list(range(1, len(last) + 1))
    total_weight = sum(weights)
    
    weighted_pts_sum = sum(points_map[m["res"]] * w for m, w in zip(last, weights))
    w_ppg = weighted_pts_sum / total_weight if total_weight > 0 else 0.0

    return {
        "n": len(last), 
        "w": w, 
        "d": d, 
        "l": l, 
        "gf": gf, 
        "ga": ga, 
        "seq": seq,
        "weighted_ppg": w_ppg
    }


def _build_xg_stats(matches, cutoff_dt: datetime, n: int) -> Dict[str, float | None]:
    prior = [m for m in matches if m["utc"] < cutoff_dt and m.get("xg_for") is not None and m.get("xg_against") is not None]
    last = prior[-n:]
    if not last:
        return {"xg_for_pg": None, "xg_against_pg": None}
    
    xg_for_sum = sum(m["xg_for"] for m in last)
    xg_against_sum = sum(m["xg_against"] for m in last)
    games = len(last)
    
    # Weighted xG (linear 1..n)
    weights = list(range(1, games + 1))
    total_weight = sum(weights)
    
    w_xg_for = sum(m["xg_for"] * w for m, w in zip(last, weights))
    w_xg_ag = sum(m["xg_against"] * w for m, w in zip(last, weights))
    
    return {
        "xg_for_pg": xg_for_sum / games,
        "xg_against_pg": xg_against_sum / games,
        "weighted_xg_for_pg": w_xg_for / total_weight if total_weight > 0 else None,
        "weighted_xg_against_pg": w_xg_ag / total_weight if total_weight > 0 else None
    }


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


def _parse_stat_value(value: Any) -> float | int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return value
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("%"):
        try:
            return float(text.replace("%", "").strip())
        except ValueError:
            return None
    try:
        return float(text)
    except ValueError:
        return None


def _stats_by_team(statistics_payload: Dict[str, Any]) -> Dict[int, Dict[str, float | int | None]]:
    out: Dict[int, Dict[str, float | int | None]] = {}
    for entry in statistics_payload.get("response") or []:
        team = entry.get("team") or {}
        team_id = team.get("id")
        if team_id is None:
            continue
        stats_map: Dict[str, float | int | None] = {}
        for stat in entry.get("statistics") or []:
            stat_type = (stat.get("type") or "").strip()
            if not stat_type:
                continue
            stats_map[stat_type] = _parse_stat_value(stat.get("value"))
        out[int(team_id)] = stats_map
    return out


def _lineups_by_team(lineups_payload: Dict[str, Any]) -> Dict[int, Dict[str, int | None]]:
    out: Dict[int, Dict[str, int | None]] = {}
    for entry in lineups_payload.get("response") or []:
        team = entry.get("team") or {}
        team_id = team.get("id")
        if team_id is None:
            continue
        starters = len(entry.get("startXI") or [])
        subs = len(entry.get("substitutes") or [])
        out[int(team_id)] = {"starters": starters, "subs": subs}
    return out


def _injuries_count(injuries_payload: Dict[str, Any], team_id: int | None) -> int | None:
    if team_id is None:
        return None
    count = 0
    for entry in injuries_payload.get("response") or []:
        team = entry.get("team") or {}
        if team.get("id") == team_id:
            count += 1
    return count


def _h2h_summary(
    h2h_payload: Dict[str, Any],
    home_id: int | None,
    away_id: int | None,
    max_matches: int,
) -> Dict[str, int | None]:
    if home_id is None or away_id is None:
        return {
            "matches": 0,
            "home_wins": 0,
            "away_wins": 0,
            "draws": 0,
            "home_goals": 0,
            "away_goals": 0,
        }

    matches = h2h_payload.get("response") or []
    summary = {"matches": 0, "home_wins": 0, "away_wins": 0, "draws": 0, "home_goals": 0, "away_goals": 0}
    for item in matches[:max_matches]:
        teams = item.get("teams") or {}
        goals = item.get("goals") or {}
        home_team = teams.get("home") or {}
        away_team = teams.get("away") or {}
        home_team_id = home_team.get("id")
        away_team_id = away_team.get("id")
        home_goals = goals.get("home")
        away_goals = goals.get("away")
        if not isinstance(home_goals, int) or not isinstance(away_goals, int):
            continue
        summary["matches"] += 1
        if home_team_id == home_id and away_team_id == away_id:
            summary["home_goals"] += home_goals
            summary["away_goals"] += away_goals
            if home_goals > away_goals:
                summary["home_wins"] += 1
            elif away_goals > home_goals:
                summary["away_wins"] += 1
            else:
                summary["draws"] += 1
        elif home_team_id == away_id and away_team_id == home_id:
            summary["home_goals"] += away_goals
            summary["away_goals"] += home_goals
            if away_goals > home_goals:
                summary["home_wins"] += 1
            elif home_goals > away_goals:
                summary["away_wins"] += 1
            else:
                summary["draws"] += 1
    return summary


def _extract_api_predictions(predictions_payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parsea la respuesta de /predictions para extraer:
    - advice
    - winner_id (o win_or_draw)
    - prob_home, prob_draw, prob_away
    """
    if not predictions_payload:
        return {}

    # La respuesta es una lista, normalmente 1 elemento por fixture
    resp = predictions_payload.get("response") or []
    if not resp:
        return {}

    item = resp[0]
    preds = item.get("predictions") or {}
    winner = preds.get("winner") or {}
    
    # Probabilidades vienen como strings "45%"
    percent = preds.get("percent") or {}
    
    def _parse_pct(val):
        if not val or not isinstance(val, str):
            return None
        return float(val.replace("%", "")) / 100.0

    return {
        "api_advice": preds.get("advice"),
        "api_winner_id": winner.get("id"),
        "api_winner_name": winner.get("name"),
        "api_win_or_draw": True if "win or draw" in (winner.get("comment") or "").lower() else False,
        "api_prob_home": _parse_pct(percent.get("home")),
        "api_prob_draw": _parse_pct(percent.get("draw")),
        "api_prob_away": _parse_pct(percent.get("away")),
        "api_goals_home": _parse_stat_value(preds.get("goals", {}).get("home")),
        "api_goals_away": _parse_stat_value(preds.get("goals", {}).get("away")),
    }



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
    days_ahead = int(os.getenv("DAYS_AHEAD", "0"))
    lookback_days = int(os.getenv("LOOKBACK_DAYS", "90"))
    form_n = int(os.getenv("FORM_N", "5"))
    season = os.getenv(f"{league.upper()}_SEASON") or os.getenv("API_FOOTBALL_SEASON") or os.getenv("LIGAMX_SEASON") or str(date.fromisoformat(day).year)
    base = os.getenv("API_FOOTBALL_BASE", "https://v3.football.api-sports.io").rstrip("/")
    headers = {"x-apisports-key": api_key}

    fixtures_path = os.getenv("FIXTURES_PATH", f"./{DATA_DIR}/fuente/{league}/fixtures/fixtures_{day}.json")
    out_path = os.getenv(
        "OUT_PATH_FEATURES",
        os.getenv("OUT_PATH", f"./{DATA_DIR}/fuente/{league}/features/ready_context_strong_{day}.json"),
    )

    standings_path = os.getenv("OUT_PATH_STANDINGS", f"./{DATA_DIR}/fuente/{league}/standings/standings_{day}.json")
    team_stats_path = os.getenv("OUT_PATH_TEAM_STATS", f"./{DATA_DIR}/fuente/{league}/team_stats/team_stats_{day}.json")
    enriched_path = os.getenv("OUT_PATH_ENRICHED", f"./{DATA_DIR}/fuente/{league}/enriched/enriched_{day}.json")
    h2h_lookback = int(os.getenv("H2H_LOOKBACK", "5"))

    # Load ALL enriched files to build historical xG map BEFORE processing history
    enriched_dir = os.path.dirname(enriched_path)
    enriched_by_match: Dict[str, Dict[str, Any]] = {}
    
    if os.path.exists(enriched_dir):
        for fname in os.listdir(enriched_dir):
            if fname.startswith("enriched_") and fname.endswith(".json"):
                fpath = os.path.join(enriched_dir, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        for item in data or []:
                            mid = item.get("match_id") or item.get("id")
                            if mid:
                                if str(mid) not in enriched_by_match:
                                    enriched_by_match[str(mid)] = item
                except Exception:
                    pass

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

        # Try to find xG from enriched
        mid = str(item.get("fixture", {}).get("id"))
        xg_home = None
        xg_away = None
        
        if mid in enriched_by_match:
            stats_list = enriched_by_match[mid].get("fixture_statistics", {}).get("response", [])
            # usually 0 is home, 1 is away, but check team id
            home_id = (teams.get("home") or {}).get("id")
            away_id = (teams.get("away") or {}).get("id")
            
            for team_stat in stats_list:
                tid = (team_stat.get("team") or {}).get("id")
                stats_arr = team_stat.get("statistics") or []
                val = _get_xg(stats_arr)
                if tid == home_id:
                    xg_home = val
                elif tid == away_id:
                    xg_away = val

        team_history[home].append({
            "utc": kickoff, 
            "res": home_res, 
            "gf": hg, 
            "ga": ag,
            "xg_for": xg_home,
            "xg_against": xg_away
        })
        team_history[away].append({
            "utc": kickoff, 
            "res": away_res, 
            "gf": ag, 
            "ga": hg,
            "xg_for": xg_away,
            "xg_against": xg_home
        })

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
        match_id = fx.get("match_id")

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

        enriched_match = enriched_by_match.get(str(match_id), {})
        lineups_payload = enriched_match.get("lineups") or {}
        injuries_payload = enriched_match.get("injuries") or {}
        stats_payload = enriched_match.get("fixture_statistics") or {}
        predictions_payload = enriched_match.get("predictions") or {}
        h2h_payload = enriched_match.get("head2head") or {}

        lineups_map = _lineups_by_team(lineups_payload)
        stats_map = _stats_by_team(stats_payload)
        h2h_summary = _h2h_summary(h2h_payload, int(home_id) if home_id else None, int(away_id) if away_id else None, h2h_lookback)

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
                    "home_lineup_starters": lineups_map.get(int(home_id), {}).get("starters") if home_id else None,
                    "away_lineup_starters": lineups_map.get(int(away_id), {}).get("starters") if away_id else None,
                    "home_injuries": _injuries_count(injuries_payload, int(home_id)) if home_id else None,
                    "away_injuries": _injuries_count(injuries_payload, int(away_id)) if away_id else None,
                    "home_shots": stats_map.get(int(home_id), {}).get("Shots on Goal") if home_id else None,
                    "away_shots": stats_map.get(int(away_id), {}).get("Shots on Goal") if away_id else None,
                    "home_total_shots": stats_map.get(int(home_id), {}).get("Total Shots") if home_id else None,
                    "away_total_shots": stats_map.get(int(away_id), {}).get("Total Shots") if away_id else None,
                    "home_possession": stats_map.get(int(home_id), {}).get("Ball Possession") if home_id else None,
                    "away_possession": stats_map.get(int(away_id), {}).get("Ball Possession") if away_id else None,
                    "home_corners": stats_map.get(int(home_id), {}).get("Corner Kicks") if home_id else None,
                    "away_corners": stats_map.get(int(away_id), {}).get("Corner Kicks") if away_id else None,
                    "home_fouls": stats_map.get(int(home_id), {}).get("Fouls") if home_id else None,
                    "away_fouls": stats_map.get(int(away_id), {}).get("Fouls") if away_id else None,
                    "home_yellow_cards": stats_map.get(int(home_id), {}).get("Yellow Cards") if home_id else None,
                    "away_yellow_cards": stats_map.get(int(away_id), {}).get("Yellow Cards") if away_id else None,
                    "home_red_cards": stats_map.get(int(home_id), {}).get("Red Cards") if home_id else None,
                    "away_red_cards": stats_map.get(int(away_id), {}).get("Red Cards") if away_id else None,
                    "h2h_matches": h2h_summary["matches"],
                    "h2h_home_wins": h2h_summary["home_wins"],
                    "h2h_away_wins": h2h_summary["away_wins"],
                    "h2h_draws": h2h_summary["draws"],
                    "h2h_home_goals": h2h_summary["home_goals"],
                    "h2h_away_goals": h2h_summary["away_goals"],
                    "home_last_match_utc": home_last_utc,
                    "away_last_match_utc": away_last_utc,
                    "home_rest_days": home_rest_days,
                    "away_rest_days": away_rest_days,
                    "home_xg": _build_xg_stats(team_history.get(home, []), kickoff, form_n) if kickoff and home else None,
                    "away_xg": _build_xg_stats(team_history.get(away, []), kickoff, form_n) if kickoff and away else None,
                    "api_predictions": _extract_api_predictions(predictions_payload),
                },
            }
        )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ready, f, ensure_ascii=False, indent=2)

    print(f"OK -> {out_path}")


if __name__ == "__main__":
    main()
