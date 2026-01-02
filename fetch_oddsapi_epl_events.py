import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List
from pathlib import Path
from dotenv import load_dotenv


import requests

# =========================
# Config / ENV
# =========================

ENV_PATH = Path(os.getenv("ENV_PATH", ".env"))

if not ENV_PATH.is_file():
    raise SystemExit(f"No se encontro el archivo .env en: {ENV_PATH.resolve()}")

load_dotenv(ENV_PATH)

API_KEY = os.getenv("ODDS_API_KEY")

def mask(v: str, keep: int = 3) -> str:
    v = (v or "").strip()
    if len(v) <= keep * 2:
        return "*" * len(v)
    return v[:keep] + "*" * (len(v) - keep * 2) + v[-keep:]

print("ODDS_API_KEY:", mask(API_KEY))
if not API_KEY:
    raise SystemExit("Falta ODDS_API_KEY en .env")
text = ENV_PATH.read_text(encoding="utf-8")
keys = []
for line in text.splitlines():
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        continue
    k = line.split("=", 1)[0].strip()
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
        keys.append(k)

print("Variables en .env:")
for k in keys:
    print(" -", k)



BASE = "https://api.the-odds-api.com/v4"
SPORT = os.getenv("ODDS_SPORT", "soccer_epl")

REGIONS = os.getenv("ODDS_REGIONS", "eu")
ODDS_FORMAT = os.getenv("ODDS_FORMAT", "decimal")

USE_ALTERNATE_TOTALS = os.getenv("USE_ALTERNATE_TOTALS", "true").lower() == "true"
MARKETS = os.getenv(
    "ODDS_MARKETS",
    "h2h,btts,alternate_totals" if USE_ALTERNATE_TOTALS else "h2h,btts,totals",
)

SLEEP_SECONDS = float(os.getenv("ODDS_SLEEP_SECONDS", "0.25"))
OUT_PATH = os.getenv("OUT_PATH", "./out/epl_odds_normalized.json")

# Filtro por día (UTC)
DAY = os.getenv("DAY", "").strip()  # ejemplo: 2026-01-01 (vacío = no filtra)

# =========================
# Team normalize
# =========================
STOPWORDS = {"fc", "afc", "cf", "sc", "ac", "the"}

ALIASES = {
    "manchester city": "man city",
    "manchester utd": "man united",
    "manchester united": "man united",
    "tottenham hotspur": "tottenham",
    "spurs": "tottenham",
    "wolverhampton wanderers": "wolves",
    "brighton and hove albion": "brighton",
    "nottingham forest": "nottingham forest",
}

def norm_team(name: str) -> str:
    s = (name or "").lower().strip()
    s = s.replace("&", "and")
    s = re.sub(r"[^\w\s]", " ", s)      # quita puntuación
    s = re.sub(r"\s+", " ", s).strip()  # compacta espacios
    parts = [p for p in s.split(" ") if p and p not in STOPWORDS]
    s = " ".join(parts)
    return ALIASES.get(s, s)

def to_utc_iso(dt_str: str) -> str:
    dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00")).astimezone(timezone.utc)
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")

# =========================
# HTTP helper
# =========================
def get_json(url: str, params: Dict[str, Any]) -> Any:
    r = requests.get(url, params=params, timeout=30)
    if r.status_code >= 400:
        print("STATUS:", r.status_code)
        print("URL:", url)
        print("BODY:", r.text[:800])
        # headers útiles cuando hay rate limit
        print("X-Requests-Remaining:", r.headers.get("x-requests-remaining"))
        print("X-Requests-Used:", r.headers.get("x-requests-used"))
        raise SystemExit("Error consultando Odds API")
    return r.json()

# =========================
# Parsers: best odds
# =========================
def best_price_h2h(
    bookmakers: List[Dict[str, Any]],
    home: str,
    away: str,
) -> Dict[str, Any]:
    """Mejor cuota decimal para HOME/DRAW/AWAY en h2h (soccer 3-way)."""
    home_n = norm_team(home)
    away_n = norm_team(away)

    best = {"HOME": None, "DRAW": None, "AWAY": None}

    for b in bookmakers or []:
        bkey = b.get("key")
        for m in b.get("markets") or []:
            if m.get("key") != "h2h":
                continue
            for o in m.get("outcomes") or []:
                name = norm_team(o.get("name", ""))
                price = o.get("price")
                if not isinstance(price, (int, float)):
                    continue

                if name == home_n:
                    cur = best["HOME"]
                    if cur is None or price > cur["odds"]:
                        best["HOME"] = {"odds": float(price), "book": bkey}
                elif name == away_n:
                    cur = best["AWAY"]
                    if cur is None or price > cur["odds"]:
                        best["AWAY"] = {"odds": float(price), "book": bkey}
                elif name in ("draw", "tie"):
                    cur = best["DRAW"]
                    if cur is None or price > cur["odds"]:
                        best["DRAW"] = {"odds": float(price), "book": bkey}

    return best

def best_price_btts(bookmakers: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Mejor cuota decimal para BTTS_YES / BTTS_NO."""
    best = {"BTTS_YES": None, "BTTS_NO": None}

    for b in bookmakers or []:
        bkey = b.get("key")
        for m in b.get("markets") or []:
            if m.get("key") != "btts":
                continue
            for o in m.get("outcomes") or []:
                name = norm_team(o.get("name", ""))
                price = o.get("price")
                if not isinstance(price, (int, float)):
                    continue

                if name in ("yes", "y", "true"):
                    cur = best["BTTS_YES"]
                    if cur is None or price > cur["odds"]:
                        best["BTTS_YES"] = {"odds": float(price), "book": bkey}
                elif name in ("no", "n", "false"):
                    cur = best["BTTS_NO"]
                    if cur is None or price > cur["odds"]:
                        best["BTTS_NO"] = {"odds": float(price), "book": bkey}

    return best

def best_price_totals(bookmakers: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    """
    totals/alternate_totals:
    outcomes: {name: "Over"/"Under", point: 2.5, price: X}
    Devuelve:
      { "2.5": {"over": {...}, "under": {...}}, "2.75": {...}, ... }
    """
    lines: Dict[str, Dict[str, Any]] = {}

    for b in bookmakers or []:
        bkey = b.get("key")
        for m in b.get("markets") or []:
            if m.get("key") != key:
                continue

            for o in m.get("outcomes") or []:
                side = norm_team(o.get("name", ""))  # over/under
                point = o.get("point")
                price = o.get("price")

                if side not in ("over", "under"):
                    continue
                if not isinstance(point, (int, float)) or not isinstance(price, (int, float)):
                    continue

                line_key = str(float(point))
                if line_key not in lines:
                    lines[line_key] = {"over": None, "under": None}

                cur = lines[line_key][side]
                if cur is None or float(price) > cur["odds"]:
                    lines[line_key][side] = {"odds": float(price), "book": bkey}

    return lines

# =========================
# Main
# =========================
def main() -> None:
    os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)

    # 1) eventos
    events_url = f"{BASE}/sports/{SPORT}/events"
    events = get_json(events_url, {"apiKey": API_KEY})
    print("Events total:", len(events))

    totals_key = "alternate_totals" if USE_ALTERNATE_TOTALS else "totals"
    out = []

    processed = 0
    kept = 0

    for ev in events:
        event_id = ev.get("id")
        home = ev.get("home_team")
        away = ev.get("away_team")
        commence = ev.get("commence_time")
        if not event_id or not home or not away or not commence:
            continue

        kickoff_utc = to_utc_iso(commence)

        # 2) filtro por fecha (UTC)
        if DAY and not kickoff_utc.startswith(DAY):
            continue

        kept += 1

        # 3) odds por evento
        odds_url = f"{BASE}/sports/{SPORT}/events/{event_id}/odds"
        odds = get_json(
            odds_url,
            {
                "apiKey": API_KEY,
                "regions": REGIONS,
                "markets": MARKETS,
                "oddsFormat": ODDS_FORMAT,
            },
        )

        bookmakers = odds.get("bookmakers") or []
        best_h2h = best_price_h2h(bookmakers, home, away)
        best_btts = best_price_btts(bookmakers)
        best_totals = best_price_totals(bookmakers, totals_key)

        out.append(
            {
                "event_id": event_id,
                "kickoff_utc": kickoff_utc,
                "home": home,
                "away": away,
                "home_norm": norm_team(home),
                "away_norm": norm_team(away),
                "regions": REGIONS,
                "markets": MARKETS,
                "best": {
                    "ml": best_h2h,
                    "btts": best_btts,
                    "totals_key": totals_key,
                    "totals_by_line": best_totals,
                },
            }
        )

        processed += 1
        if processed % 10 == 0:
            print(f"Processed odds {processed} events (kept day={kept})")

        time.sleep(SLEEP_SECONDS)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"OK -> {OUT_PATH} items={len(out)} (DAY={DAY or 'ALL'})")

if __name__ == "__main__":
    main()
