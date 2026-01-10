import os, json
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
import requests
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.getenv("FOOTBALL_DATA_TOKEN")
ASOF = os.getenv("ASOF", "2026-01-01")  # fecha "corte" para forma
LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "90"))
N = int(os.getenv("FORM_N", "5"))
LEAGUE = os.getenv("LEAGUE", "epl")
DATA_DIR = os.getenv("DATA_DIR", "data")
COMP_CODE = os.getenv("COMPETITION_CODE", "PL")

if not TOKEN:
    raise SystemExit("Falta FOOTBALL_DATA_TOKEN en .env")

BASE = "https://api.football-data.org/v4"
HEADERS = {"X-Auth-Token": TOKEN}

asof_dt = datetime.fromisoformat(ASOF).replace(tzinfo=timezone.utc)
date_from = (asof_dt - timedelta(days=LOOKBACK_DAYS)).date().isoformat()
date_to = asof_dt.date().isoformat()

r = requests.get(
    f"{BASE}/competitions/{COMP_CODE}/matches",
    headers=HEADERS,
    params={"dateFrom": date_from, "dateTo": date_to, "status": "FINISHED"},
    timeout=25
)
r.raise_for_status()
data = r.json()

# guardaremos últimos N juegos de cada equipo (home+away)
games = defaultdict(lambda: deque(maxlen=N))

def add_game(team: str, gf: int, ga: int):
    if gf > ga:
        res = "W"
    elif gf < ga:
        res = "L"
    else:
        res = "D"
    games[team].append({"res": res, "gf": gf, "ga": ga})

matches = sorted(data.get("matches", []), key=lambda x: x.get("utcDate") or "")
for m in matches:
    home = (m.get("homeTeam") or {}).get("name")
    away = (m.get("awayTeam") or {}).get("name")
    ft = (m.get("score") or {}).get("fullTime") or {}
    hg = ft.get("home")
    ag = ft.get("away")
    if home and away and isinstance(hg, int) and isinstance(ag, int):
        add_game(home, hg, ag)
        add_game(away, ag, hg)

form = {}
for team, dq in games.items():
    w = sum(1 for g in dq if g["res"] == "W")
    d = sum(1 for g in dq if g["res"] == "D")
    l = sum(1 for g in dq if g["res"] == "L")
    gf = sum(g["gf"] for g in dq)
    ga = sum(g["ga"] for g in dq)
    form[team] = {"n": len(dq), "w": w, "d": d, "l": l, "gf": gf, "ga": ga, "seq": [g["res"] for g in dq]}

out_path = os.getenv("OUT_PATH_FORM", f"./{DATA_DIR}/fuente/{LEAGUE}/form/team_form_{ASOF}.json")
os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(form, f, ensure_ascii=False, indent=2)

print(f"OK form: {len(form)} equipos -> {out_path}")
