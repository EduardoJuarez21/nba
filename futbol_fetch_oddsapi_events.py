import hashlib
import json
import os
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests
from dotenv import load_dotenv

# =========================
# Config / ENV
# =========================
ENV_PATH = Path(os.getenv("ENV_PATH", ".env"))
if ENV_PATH.is_file():
    load_dotenv(ENV_PATH, override=False)

API_KEY = os.getenv("ODDS_API_KEY")
if not API_KEY:
    raise SystemExit("Falta ODDS_API_KEY en .env")

BASE = "https://api.the-odds-api.com/v4"
LEAGUE = os.getenv("LEAGUE")
if not LEAGUE:
    raise SystemExit("Falta LEAGUE en .env")
SPORT = os.getenv("ODDS_SPORT")
if not SPORT:
    raise SystemExit("Falta ODDS_SPORT en .env")
REGIONS = os.getenv("ODDS_REGIONS", "eu")
ODDS_FORMAT = os.getenv("ODDS_FORMAT", "decimal")

# SOLO ML + O/U
MARKETS = os.getenv("ODDS_MARKETS", "h2h,totals")

# Filtro por día (UTC) - obligatorio para tu caso
DAY = os.getenv("DAY", "").strip()  # ejemplo: 2026-01-01
if not DAY:
    raise SystemExit("Falta DAY en .env (YYYY-MM-DD). Ej: DAY=2026-01-01")

default_out = f"./fuente/{LEAGUE}/odds/odds_ml_ou_bulk_{DAY}.json"
OUT_PATH = Path(os.getenv("OUT_PATH_ODDS", os.getenv("OUT_PATH", default_out)))
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Cache
CACHE_DIR = Path(os.getenv("CACHE_DIR", "./cache/oddsapi"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "1209600"))  # 14 días
FORCE_REFRESH = os.getenv("FORCE_REFRESH", "false").lower() == "true"

# =========================
# Team normalize
# =========================
STOPWORDS = {"fc", "afc", "cf", "sc", "ac", "the"}

ALIASES_BY_LEAGUE = {
    "epl": {
        "manchester city": "man city",
        "manchester utd": "man united",
        "manchester united": "man united",
        "tottenham hotspur": "tottenham",
        "spurs": "tottenham",
        "wolverhampton wanderers": "wolves",
        "brighton and hove albion": "brighton",
        "nottingham forest": "nottingham forest",
    },
    "laliga": {
        "rc celta de vigo": "celta vigo",
        "sevilla fc": "sevilla",
        "levante ud": "levante",
        "real madrid cf": "real madrid",
        "real betis balompie": "real betis",
        "real betis balompié": "real betis",
        "deportivo alaves": "alaves",
        "deportivo alavés": "alaves",
        "real oviedo": "oviedo",
        "rcd mallorca": "mallorca",
        "girona fc": "girona",
        "real sociedad de futbol": "real sociedad",
        "real sociedad de fútbol": "real sociedad",
        "club atletico de madrid": "atletico madrid",
        "club atlético de madrid": "atletico madrid",
        "valencia cf": "valencia",
        "athletic club": "athletic bilbao",
        "rcd espanyol de barcelona": "espanyol",
        "fc barcelona": "barcelona",
    },
    "seriea": {
        "como 1907": "como",
        "udinese calcio": "udinese",
        "genoa cfc": "genoa",
        "ac pisa 1909": "pisa",
        "us sassuolo calcio": "sassuolo",
        "parma calcio 1913": "parma",
        "juventus fc": "juventus",
        "us lecce": "lecce",
        "ss lazio": "lazio",
        "ssc napoli": "napoli",
        "acf fiorentina": "fiorentina",
        "us cremonese": "cremonese",
        "internazionale milano": "inter milan",
        "fc internazionale milano": "inter milan",
        "bologna 1909": "bologna",
        "bologna fc 1909": "bologna",
        "hellas verona fc": "hellas verona",
        "torino fc": "torino",
    },
    "bundesliga": {
        "bayern munchen": "bayern munich",
        "bayern muenchen": "bayern munich",
        "borussia dortmund": "dortmund",
        "borussia monchengladbach": "monchengladbach",
        "borussia mgladbach": "monchengladbach",
        "bayer 04 leverkusen": "leverkusen",
        "bayer leverkusen": "leverkusen",
        "rb leipzig": "leipzig",
        "rasenballsport leipzig": "leipzig",
        "vfb stuttgart": "stuttgart",
        "sc freiburg": "freiburg",
        "eintracht frankfurt": "frankfurt",
        "sv werder bremen": "werder bremen",
        "vfl wolfsburg": "wolfsburg",
        "1 union berlin": "union berlin",
        "fsv mainz 05": "mainz",
        "mainz 05": "mainz",
        "tsg 1899 hoffenheim": "hoffenheim",
        "tsg hoffenheim": "hoffenheim",
        "fc augsburg": "augsburg",
        "vfl bochum 1848": "bochum",
        "vfl bochum": "bochum",
        "1 heidenheim": "heidenheim",
        "1 heidenheim 1846": "heidenheim",
        "heidenheim 1846": "heidenheim",
        "fc st pauli": "st pauli",
        "st pauli": "st pauli",
        "holstein kiel": "holstein kiel",
        "1 koln": "koln",
        "darmstadt 98": "darmstadt",
        "sv darmstadt 98": "darmstadt",
        "hertha bsc": "hertha berlin",
        "hertha berlin": "hertha berlin",
        "schalke 04": "schalke",
        "hamburger sv": "hamburg",
        "fortuna dusseldorf": "dusseldorf",
    },
    "ligue1": {
        "paris sg": "paris saint germain",
        "psg": "paris saint germain",
        "olympique de marseille": "marseille",
        "olympique lyonnais": "lyon",
        "as monaco": "monaco",
        "lille osc": "lille",
        "losc lille": "lille",
        "stade rennais": "rennes",
        "stade rennais fc": "rennes",
        "ogc nice": "nice",
        "rc lens": "lens",
        "stade de reims": "reims",
        "stade brestois 29": "brest",
        "montpellier hsc": "montpellier",
        "toulouse fc": "toulouse",
        "fc nantes": "nantes",
        "rc strasbourg": "strasbourg",
        "rc strasbourg alsace": "strasbourg",
        "clermont foot 63": "clermont",
        "le havre ac": "le havre",
        "fc metz": "metz",
        "fc lorient": "lorient",
        "aj auxerre": "auxerre",
        "angers sco": "angers",
        "as saint etienne": "saint etienne",
    },
    "ligamx": {},
}

ALIASES = ALIASES_BY_LEAGUE.get(LEAGUE, {})

def norm_team(name: str) -> str:
    s = (name or "").lower().strip()
    s = s.replace("&", "and")
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    parts = [p for p in s.split(" ") if p and p not in STOPWORDS]
    s = " ".join(parts)
    return ALIASES.get(s, s)

def to_utc_iso(dt_str: str) -> str:
    # Commence_time viene como ISO con Z. Normalizamos.
    dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00")).astimezone(timezone.utc)
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")

# =========================
# Cache helper
# =========================
def _cache_key(url: str, params: Dict[str, Any], salt: str = "") -> str:
    items = "&".join(f"{k}={params[k]}" for k in sorted(params.keys()))
    raw = f"{url}?{items}|{salt}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

def get_json_cached(url: str, params: Dict[str, Any], cache_salt: str = "") -> Tuple[Any, Dict[str, Any]]:
    key = _cache_key(url, params, cache_salt)
    fp = CACHE_DIR / f"{key}.json"

    if not FORCE_REFRESH and fp.exists():
        age = time.time() - fp.stat().st_mtime
        if age <= CACHE_TTL_SECONDS:
            data = json.loads(fp.read_text(encoding="utf-8"))
            return data, {"cached": True, "cache_file": str(fp), "cache_age_seconds": int(age)}

    r = requests.get(url, params=params, timeout=30)
    meta = {
        "cached": False,
        "cache_file": str(fp),
        "status_code": r.status_code,
        "x_requests_last": r.headers.get("x-requests-last"),
        "x_requests_used": r.headers.get("x-requests-used"),
        "x_requests_remaining": r.headers.get("x-requests-remaining"),
    }

    if r.status_code >= 400:
        meta["body_head"] = r.text[:800]
        raise SystemExit(f"Error consultando Odds API: {meta}")

    fp.write_text(r.text, encoding="utf-8")
    return r.json(), meta

# =========================
# Best odds parsers (desde bulk response)
# =========================
def best_price_h2h(bookmakers: List[Dict[str, Any]], home: str, away: str) -> Dict[str, Any]:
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

def best_price_totals(bookmakers: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    totals:
    outcomes: {name: "Over"/"Under", point: 2.5, price: X}
    Devuelve:
      { "2.5": {"over": {...}, "under": {...}}, ... }
    """
    lines: Dict[str, Dict[str, Any]] = {}

    for b in bookmakers or []:
        bkey = b.get("key")
        for m in b.get("markets") or []:
            if m.get("key") != "totals":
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
    # BULK: un solo jalón con h2h + totals
    bulk_url = f"{BASE}/sports/{SPORT}/odds"
    params = {
        "apiKey": API_KEY,
        "regions": REGIONS,
        "markets": MARKETS,      # "h2h,totals"
        "oddsFormat": ODDS_FORMAT,
    }

    data, meta = get_json_cached(bulk_url, params, cache_salt=f"DAY={DAY}")

    print("Bulk items:", len(data), "| cached:", meta.get("cached"),
          "| x-requests-last:", meta.get("x_requests_last"),
          "| remaining:", meta.get("x_requests_remaining"))

    out = []
    kept = 0

    for ev in data:
        event_id = ev.get("id")
        home = ev.get("home_team")
        away = ev.get("away_team")
        commence = ev.get("commence_time")
        if not event_id or not home or not away or not commence:
            continue

        kickoff_utc = to_utc_iso(commence)

        # filtro por fecha (UTC)
        if not kickoff_utc.startswith(DAY):
            continue

        kept += 1
        bookmakers = ev.get("bookmakers") or []

        best_ml = best_price_h2h(bookmakers, home, away)
        best_totals = best_price_totals(bookmakers)

        out.append({
            "event_id": event_id,
            "kickoff_utc": kickoff_utc,
            "home": home,
            "away": away,
            "home_norm": norm_team(home),
            "away_norm": norm_team(away),
            "regions": REGIONS,
            "markets": MARKETS,
            "best": {
                "ml": best_ml,
                "totals_key": "totals",
                "totals_by_line": best_totals,
            },
        })

    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK -> {OUT_PATH} items={len(out)} (kept={kept}, DAY={DAY})")

if __name__ == "__main__":
    main()
