import json
import os
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

import requests
from dotenv import load_dotenv


def parse_utc(utc_str: str) -> datetime:
    return datetime.fromisoformat(utc_str.replace("Z", "+00:00")).astimezone(timezone.utc)


def build_form(matches, cutoff_dt: datetime, n: int):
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


load_dotenv()

TOKEN = os.getenv("FOOTBALL_DATA_TOKEN")
if not TOKEN:
    raise SystemExit("Falta FOOTBALL_DATA_TOKEN en .env")

DAYS_AHEAD = int(os.getenv("DAYS_AHEAD", "0"))
DAY = os.getenv("DAY", date.today().isoformat())
LEAGUE = os.getenv("LEAGUE")
if not LEAGUE:
    raise SystemExit("Falta LEAGUE en .env")
COMP_CODE = os.getenv("COMPETITION_CODE")
if not COMP_CODE:
    raise SystemExit("Falta COMPETITION_CODE en .env")
LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "90"))
FORM_N = int(os.getenv("FORM_N", "5"))

FIXTURES_PATH = os.getenv("FIXTURES_PATH", "")
if not FIXTURES_PATH:
    day_suffix = DAY
    candidate = f"./fuente/{LEAGUE}/fixtures/fixtures_{day_suffix}.json"
    fallback = f"./out/{LEAGUE}_fixtures.json"
    FIXTURES_PATH = candidate if os.path.exists(candidate) else fallback
OUT_PATH = os.getenv(
    "OUT_PATH_FEATURES",
    os.getenv("OUT_PATH", f"./fuente/{LEAGUE}/features/ready_context_strong.json"),
)

base_day = date.fromisoformat(DAY)
fixtures_to = base_day + timedelta(days=DAYS_AHEAD)

if not os.path.exists(FIXTURES_PATH):
    raise SystemExit(f"No existe {FIXTURES_PATH}. Ejecuta el script de fixtures o define FIXTURES_PATH.")

fixtures = json.load(open(FIXTURES_PATH, "r", encoding="utf-8"))

BASE = "https://api.football-data.org/v4"
HEADERS = {"X-Auth-Token": TOKEN}

history_from = (base_day - timedelta(days=LOOKBACK_DAYS)).isoformat()
history_to = fixtures_to.isoformat()

r = requests.get(
    f"{BASE}/competitions/{COMP_CODE}/matches",
    headers=HEADERS,
    params={"dateFrom": history_from, "dateTo": history_to, "status": "FINISHED"},
    timeout=25,
)
r.raise_for_status()
history_payload = r.json()

team_history = defaultdict(list)
overall = defaultdict(lambda: {"games": 0, "gf": 0, "ga": 0})
home_stats = defaultdict(lambda: {"games": 0, "gf": 0, "ga": 0})
away_stats = defaultdict(lambda: {"games": 0, "gf": 0, "ga": 0})

league_games = 0
league_goals = 0
league_home_goals = 0
league_away_goals = 0

for m in history_payload.get("matches", []):
    home = (m.get("homeTeam") or {}).get("name")
    away = (m.get("awayTeam") or {}).get("name")
    ft = (m.get("score") or {}).get("fullTime") or {}
    hg = ft.get("home")
    ag = ft.get("away")
    utc_date = m.get("utcDate")
    if not home or not away or not isinstance(hg, int) or not isinstance(ag, int) or not utc_date:
        continue

    kickoff = parse_utc(utc_date)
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


def per_game(stats: dict) -> dict:
    games = stats.get("games", 0)
    if games <= 0:
        return {"games": 0, "gf_pg": None, "ga_pg": None}
    return {"games": games, "gf_pg": stats["gf"] / games, "ga_pg": stats["ga"] / games}


ready = []
for fx in fixtures:
    kickoff = parse_utc(fx["utc_kickoff"]) if fx.get("utc_kickoff") else None
    home = fx.get("home")
    away = fx.get("away")

    home_form = build_form(team_history.get(home, []), kickoff, FORM_N) if kickoff and home else None
    away_form = build_form(team_history.get(away, []), kickoff, FORM_N) if kickoff and away else None

    home_home = per_game(home_stats.get(home, {})) if home else {"games": 0, "gf_pg": None, "ga_pg": None}
    away_away = per_game(away_stats.get(away, {})) if away else {"games": 0, "gf_pg": None, "ga_pg": None}

    home_overall = per_game(overall.get(home, {})) if home else {"games": 0, "gf_pg": None, "ga_pg": None}
    away_overall = per_game(overall.get(away, {})) if away else {"games": 0, "gf_pg": None, "ga_pg": None}

    home_attack = (home_overall["gf_pg"] / league_gpg) if league_gpg and home_overall["gf_pg"] is not None else None
    home_defense = (home_overall["ga_pg"] / league_gpg) if league_gpg and home_overall["ga_pg"] is not None else None
    away_attack = (away_overall["gf_pg"] / league_gpg) if league_gpg and away_overall["gf_pg"] is not None else None
    away_defense = (away_overall["ga_pg"] / league_gpg) if league_gpg and away_overall["ga_pg"] is not None else None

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
            },
        }
    )

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(ready, f, ensure_ascii=False, indent=2)

print(f"OK -> {OUT_PATH}")
