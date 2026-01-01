import os, time, json, requests
from dotenv import load_dotenv

load_dotenv()

BASE = "https://api.football-data.org/v4"
TOKEN = os.getenv("FOOTBALL_DATA_TOKEN")  # pon tu token en .env
DEFAULT_HEADERS = {"X-Auth-Token": TOKEN}

def get_json(path, params=None, extra_headers=None):
    headers = {**DEFAULT_HEADERS, **(extra_headers or {})}
    r = requests.get(f"{BASE}{path}", params=params, headers=headers, timeout=30)

    # Debug útil cuando hay 400/403/429
    if r.status_code >= 400:
        print("STATUS:", r.status_code)
        print("BODY:", r.text[:800])
        print("X-RequestsAvailable:", r.headers.get("X-RequestsAvailable"))
        print("X-RequestCounter-Reset:", r.headers.get("X-RequestCounter-Reset"))
        r.raise_for_status()

    return r.json()

def match_detail(match_id: int):
    return get_json(f"/matches/{match_id}")

def match_head2head(match_id: int):
    return get_json(f"/matches/{match_id}/head2head")

def team_recent(team_id: int, n: int = 5):
    return get_json(f"/teams/{team_id}/matches", params={"status": "FINISHED", "limit": n})

def competition_matches_pl(date_from: str, date_to: str, unfold=False):
    headers = {}
    if unfold:
        headers = {
            "X-Unfold-Goals": "true",
            "X-Unfold-Bookings": "true",
            "X-Unfold-Subs": "true",
            "X-Unfold-Lineups": "true",
        }
    return get_json("/competitions/PL/matches", params={"dateFrom": date_from, "dateTo": date_to}, extra_headers=headers)

if __name__ == "__main__":
    day = "2026-01-01"
    fixture = competition_matches_pl(day, day, unfold=True)  # si no quieres “unfold”, pon False

    # ejemplo: enriquecer solo el primer partido (para no quemar rate limit)
    first = fixture["matches"][0]
    mid = first["id"]

    # IMPORTANTE: Free plan = 10 req/min → mete sleeps si haces muchas calls
    detail = match_detail(mid)
    time.sleep(6)
    h2h = match_head2head(mid)

    out = {"fixture_item": first, "detail": detail, "head2head": h2h}
    print(json.dumps(out, ensure_ascii=False, indent=2))
