import json
import os
from datetime import date, timedelta

import requests
from dotenv import load_dotenv


def main() -> None:
    load_dotenv(override=False)

    token = os.getenv("FOOTBALL_DATA_TOKEN")
    if not token:
        raise SystemExit("Falta FOOTBALL_DATA_TOKEN en .env")

    day = os.getenv("DAY", date.today().isoformat())
    days_ahead = int(os.getenv("DAYS_AHEAD", "0"))
    league = os.getenv("LEAGUE", "epl")
    default_path = f"./fuente/{league}/fixtures/fixtures_{day}.json"
    fixtures_path = os.getenv("FIXTURES_PATH", default_path)

    base_day = date.fromisoformat(day)
    date_from = base_day.isoformat()
    date_to = (base_day + timedelta(days=days_ahead)).isoformat()

    comp = os.getenv("COMPETITION_CODE", "PL")
    base = "https://api.football-data.org/v4"
    headers = {"X-Auth-Token": token}

    r = requests.get(
        f"{base}/competitions/{comp}/matches",
        headers=headers,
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

    os.makedirs(os.path.dirname(fixtures_path) or ".", exist_ok=True)
    with open(fixtures_path, "w", encoding="utf-8") as f:
        json.dump(fixtures, f, ensure_ascii=True, indent=2)

    print(f"OK -> {fixtures_path} (items={len(fixtures)})")


if __name__ == "__main__":
    main()
