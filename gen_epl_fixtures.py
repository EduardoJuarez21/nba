import json
import os
from datetime import date, timedelta

import requests
from dotenv import load_dotenv

load_dotenv()

TOKEN = os.getenv("FOOTBALL_DATA_TOKEN")
if not TOKEN:
    raise SystemExit("Falta FOOTBALL_DATA_TOKEN en .env")

DAY = os.getenv("DAY", date.today().isoformat())
DAYS_AHEAD = int(os.getenv("DAYS_AHEAD", "0"))

base_day = date.fromisoformat(DAY)
date_from = base_day.isoformat()
date_to = (base_day + timedelta(days=DAYS_AHEAD)).isoformat()

BASE = "https://api.football-data.org/v4"
HEADERS = {"X-Auth-Token": TOKEN}

r = requests.get(
    f"{BASE}/competitions/PL/matches",
    headers=HEADERS,
    params={"dateFrom": date_from, "dateTo": date_to},
    timeout=25,
)
r.raise_for_status()
payload = r.json()

fixtures = []
for m in payload.get("matches", []):
    home = (m.get("homeTeam") or {}).get("name")
    away = (m.get("awayTeam") or {}).get("name")
    ft = (m.get("score") or {}).get("fullTime") or {}
    fixtures.append(
        {
            "match_id": m.get("id"),
            "utc_kickoff": m.get("utcDate"),
            "status": m.get("status"),
            "matchday": m.get("matchday"),
            "home": home,
            "away": away,
            "score": {"home": ft.get("home"), "away": ft.get("away")},
        }
    )

os.makedirs("./out", exist_ok=True)
with open("./out/epl_fixtures.json", "w", encoding="utf-8") as f:
    json.dump(fixtures, f, ensure_ascii=True, indent=2)

print("OK -> ./out/epl_fixtures.json")
