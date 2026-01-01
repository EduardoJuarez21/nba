import os, json
from datetime import date
import requests
from dotenv import load_dotenv

load_dotenv()

TOKEN = os.getenv("FOOTBALL_DATA_TOKEN")
DAY = os.getenv("DAY")  # YYYY-MM-DD (opcional)

if not TOKEN:
    raise SystemExit("Falta FOOTBALL_DATA_TOKEN en tu .env")

BASE = "https://api.football-data.org/v4"
HEADERS = {"X-Auth-Token": TOKEN}

def show_error(r: requests.Response, label: str):
    print(f"\n--- ERROR en {label} ---")
    print("Status:", r.status_code)
    print("URL:", r.url)
    try:
        print("Body (json):", json.dumps(r.json(), ensure_ascii=False, indent=2))
    except Exception:
        print("Body (text):", r.text[:2000])
    print("--- FIN ERROR ---\n")

def main():
    # 1) Ping / competencia (verifica token y que PL existe)
    r = requests.get(f"{BASE}/competitions/PL", headers=HEADERS, timeout=25)
    if not r.ok:
        show_error(r, "GET /competitions/PL")
        return
    comp = r.json()
    print("OK token. Competición:", comp.get("name"), " | Área:", (comp.get("area") or {}).get("name"))

    # 2) Fecha objetivo
    d = date.fromisoformat(DAY) if DAY else date.today()
    print("Consultando fixtures para:", d.isoformat())

    # 3) Matches por fecha (tu caso)
    params = {"dateFrom": d.isoformat(), "dateTo": d.isoformat()}
    r2 = requests.get(f"{BASE}/competitions/PL/matches", headers=HEADERS, params=params, timeout=25)
    if not r2.ok:
        show_error(r2, "GET /competitions/PL/matches con dateFrom/dateTo")

        # 4) Fallback: intenta SIN filtros de fecha (para ver si el endpoint en general responde)
        r3 = requests.get(f"{BASE}/competitions/PL/matches", headers=HEADERS, timeout=25)
        if not r3.ok:
            show_error(r3, "GET /competitions/PL/matches sin filtros")
            return

        data = r3.json()
        print("Fallback OK: matches sin filtros ->", len(data.get("matches", [])))
    else:
        data = r2.json()
        print("Matches recibidos:", len(data.get("matches", [])))

    # 5) Normaliza y guarda JSON
    fixtures = []
    for m in data.get("matches", []):
        fixtures.append({
            "match_id": m.get("id"),
            "utc_kickoff": m.get("utcDate"),
            "status": m.get("status"),
            "matchday": m.get("matchday"),
            "home": (m.get("homeTeam") or {}).get("name"),
            "away": (m.get("awayTeam") or {}).get("name"),
            "score": (m.get("score") or {}).get("fullTime"),
        })

    os.makedirs("./out", exist_ok=True)
    with open("./out/epl_fixtures.json", "w", encoding="utf-8") as f:
        json.dump(fixtures, f, ensure_ascii=False, indent=2)

    print(f"OK -> ./out/epl_fixtures.json ({len(fixtures)} items)")

if __name__ == "__main__":
    main()
