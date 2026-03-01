import hashlib
import json
import os
import re
import time
import unicodedata
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests
from dotenv import load_dotenv


def _to_utc_iso(dt_str: str) -> str:
    dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00")).astimezone(timezone.utc)
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _cache_key(url: str, params: Dict[str, Any]) -> str:
    items = "&".join(f"{k}={params[k]}" for k in sorted(params.keys()))
    raw = f"{url}?{items}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _get_json_cached(
    url: str,
    params: Dict[str, Any],
    headers: Dict[str, str],
    cache_dir: str,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """Hace la llamada a la API con retry/backoff exponencial en errores transitorios.

    Reintentos en: 429 (rate-limit) y 5xx (errores de servidor).
    Error permanente (4xx != 429) lanza excepción inmediatamente.
    """
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=30)
        except requests.RequestException as exc:
            last_exc = exc
            wait = 2 ** attempt
            print(f"[fetch_odds] network error (attempt {attempt}/{max_retries}): {exc} — retrying in {wait}s")
            time.sleep(wait)
            continue

        if r.status_code == 429:
            wait = 2 ** attempt
            print(f"[fetch_odds] 429 rate-limit (attempt {attempt}/{max_retries}) — retrying in {wait}s")
            time.sleep(wait)
            last_exc = RuntimeError(f"429 after {attempt} attempts")
            continue

        if r.status_code >= 500:
            wait = 2 ** attempt
            print(f"[fetch_odds] {r.status_code} server error (attempt {attempt}/{max_retries}) — retrying in {wait}s")
            time.sleep(wait)
            last_exc = RuntimeError(f"{r.status_code}: {r.text[:200]}")
            continue

        if r.status_code >= 400:
            raise SystemExit(f"API-Football error {r.status_code}: {r.text[:800]}")

        return r.json()

    raise SystemExit(f"API-Football odds: max retries exceeded. Último error: {last_exc}")


# -------------------------
# Team normalize (ASCII only)
# -------------------------
STOPWORDS = {"fc", "afc", "cf", "sc", "ac", "the", "club", "de", "futbol"}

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
        "deportivo alaves": "alaves",
        "real oviedo": "oviedo",
        "rcd mallorca": "mallorca",
        "girona fc": "girona",
        "real sociedad de futbol": "real sociedad",
        "club atletico de madrid": "atletico madrid",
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
    "primeiraliga": {
        "sporting cp": "sporting",
        "sporting lisbon": "sporting",
        "fc porto": "porto",
        "sl benfica": "benfica",
        "sport lisboa e benfica": "benfica",
        "sc braga": "braga",
        "sporting braga": "braga",
        "vitoria guimaraes": "vitoria guimaraes",
        "vitoria sc": "vitoria guimaraes",
        "gil vicente fc": "gil vicente",
        "boavista fc": "boavista",
        "rio ave fc": "rio ave",
        "cd nacional": "nacional",
        "estrela amadora": "estrela",
        "estrela da amadora": "estrela",
        "santa clara": "santa clara",
        "moreirense fc": "moreirense",
        "famalicao": "famalicao",
        "fc famalicao": "famalicao",
        "fc arouca": "arouca",
        "estoril praia": "estoril",
        "casa pia ac": "casa pia",
        "farense": "sc farense",
        "sc farense": "sc farense",
    },
    "eredivisie": {
        "ajax amsterdam": "ajax",
        "psv eindhoven": "psv",
        "feyenoord rotterdam": "feyenoord",
        "az alkmaar": "az alkmaar",
        "fc twente enschede": "twente",
        "fc twente": "twente",
        "go ahead eagles": "go ahead eagles",
        "sc heerenveen": "heerenveen",
        "fc groningen": "groningen",
        "fc utrecht": "utrecht",
        "sparta rotterdam": "sparta rotterdam",
        "nec nijmegen": "nec",
        "nac breda": "nac breda",
        "rkc waalwijk": "rkc waalwijk",
        "fortuna sittard": "fortuna sittard",
        "pec zwolle": "pec zwolle",
        "heracles almelo": "heracles",
        "almere city fc": "almere city",
        "willem ii": "willem ii",
    },
    "segundadivision": {
        "ud almeria": "almeria",
        "cd leganes": "leganes",
        "granada cf": "granada",
        "real zaragoza": "zaragoza",
        "sd huesca": "huesca",
        "sporting gijon": "sporting gijon",
        "real sporting": "sporting gijon",
        "racing de santander": "racing santander",
        "real oviedo": "oviedo",
        "cd tenerife": "tenerife",
        "elche cf": "elche",
        "cadiz cf": "cadiz",
        "deportivo la coruna": "deportivo",
        "deportivo de la coruna": "deportivo",
        "albacete balompie": "albacete",
        "cd mirandes": "mirandes",
        "cd castellon": "castellon",
        "burgos cf": "burgos",
        "cordoba cf": "cordoba",
        "levante ud": "levante",
    },
    "brasileirao": {
        "palmeiras": "palmeiras",
        "flamengo": "flamengo",
        "fluminense": "fluminense",
        "botafogo": "botafogo",
        "atletico mineiro": "atletico mineiro",
        "atletico mg": "atletico mineiro",
        "sao paulo": "sao paulo",
        "corinthians": "corinthians",
        "gremio": "gremio",
        "internacional": "internacional",
        "cruzeiro": "cruzeiro",
        "vasco da gama": "vasco",
        "vasco": "vasco",
        "santos": "santos",
        "bahia": "bahia",
        "fortaleza ec": "fortaleza",
        "fortaleza": "fortaleza",
        "bragantino": "rb bragantino",
        "red bull bragantino": "rb bragantino",
        "juventude": "juventude",
        "sport recife": "sport recife",
        "ceara": "ceara",
        "vitoria": "vitoria",
        "mirassol": "mirassol",
    },
    "ligamxfemenil": {
        "club america femenil": "america",
        "america femenil": "america",
        "club america women": "america",
        "tigres uanl femenil": "tigres",
        "tigres femenil": "tigres",
        "cf monterrey femenil": "monterrey",
        "monterrey femenil": "monterrey",
        "guadalajara femenil": "guadalajara",
        "chivas femenil": "guadalajara",
        "pachuca femenil": "pachuca",
        "pumas unam femenil": "pumas",
        "toluca femenil": "toluca",
        "club tijuana femenil": "tijuana",
        "tijuana femenil": "tijuana",
        "santos laguna femenil": "santos",
        "juarez femenil": "juarez",
        "atlas femenil": "atlas",
        "necaxa femenil": "necaxa",
        "queretaro femenil": "queretaro",
        "puebla femenil": "puebla",
        "mazatlan femenil": "mazatlan",
        "atletico san luis femenil": "atletico san luis",
        "cruz azul femenil": "cruz azul",
        "leon femenil": "leon",
    },
    "mls": {
        "atlanta united": "atlanta united",
        "charlotte": "charlotte",
        "chicago fire": "chicago fire",
        "fc cincinnati": "cincinnati",
        "columbus crew": "columbus",
        "dc united": "dc united",
        "d c united": "dc united",
        "cf montreal": "montreal",
        "club de foot montreal": "montreal",
        "nashville": "nashville",
        "new england revolution": "new england",
        "new york city": "nycfc",
        "new york city fc": "nycfc",
        "new york red bulls": "ny red bulls",
        "orlando city": "orlando",
        "philadelphia union": "philadelphia",
        "toronto": "toronto",
        "inter miami": "inter miami",
        "cf monterrey": "monterrey",
        "austin": "austin",
        "colorado rapids": "colorado",
        "fc dallas": "dallas",
        "houston dynamo": "houston",
        "la galaxy": "la galaxy",
        "los angeles galaxy": "la galaxy",
        "lafc": "lafc",
        "los angeles fc": "lafc",
        "minnesota united": "minnesota",
        "portland timbers": "portland",
        "real salt lake": "real salt lake",
        "san jose earthquakes": "san jose",
        "seattle sounders": "seattle",
        "sporting kansas city": "sporting kc",
        "st louis city": "st louis",
        "st louis city sc": "st louis",
        "vancouver whitecaps": "vancouver",
        "san diego": "san diego",
        "san diego fc": "san diego",
    },
    "ligamx": {
        "tigres uanl": "tigres",
        "uanl tigres": "tigres",
        "club america": "america",
        "america": "america",
        "club guadalajara": "guadalajara",
        "guadalajara": "guadalajara",
        "chivas": "guadalajara",
        "cruz azul": "cruz azul",
        "pumas unam": "pumas",
        "unam pumas": "pumas",
        "atletico san luis": "atletico san luis",
        "queretaro": "queretaro",
        "necaxa": "necaxa",
        "pachuca": "pachuca",
        "leon": "leon",
        "monterrey": "monterrey",
        "rayados": "monterrey",
        "toluca": "toluca",
        "santos laguna": "santos",
        "santos": "santos",
        "tijuana": "tijuana",
        "xolos": "tijuana",
        "mazatlan": "mazatlan",
        "juarez": "juarez",
        "atlas": "atlas",
        "puebla": "puebla",
    },
}


def norm_team(name: str, league: str) -> str:
    s = (name or "").lower().strip()
    s = s.replace("&", "and")
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    parts = [p for p in s.split(" ") if p and p not in STOPWORDS]
    s = " ".join(parts)
    return ALIASES_BY_LEAGUE.get(league, {}).get(s, s)


# -------------------------
# Odds parsers
# -------------------------
def _parse_odd(raw: Any) -> float | None:
    try:
        return float(raw)
    except Exception:
        return None


def _is_match_winner_bet(name: str) -> bool:
    n = (name or "").lower()
    return "match winner" in n or "1x2" in n or "fulltime result" in n


def _is_totals_bet(bet_id: Any) -> bool:
    return str(bet_id) == "5"


def _is_btts_bet(bet_id: Any, name: str) -> bool:
    if str(bet_id) == "8":
        return True
    return (name or "").strip().lower() == "both teams score"


def best_price_h2h(
    bookmakers: List[Dict[str, Any]],
    home: str,
    away: str,
    league: str,
) -> Dict[str, Any]:
    home_n = norm_team(home, league)
    away_n = norm_team(away, league)
    best = {"HOME": None, "DRAW": None, "AWAY": None}

    for b in bookmakers or []:
        bname = b.get("name")
        if bname and "oddsportal" in bname.lower():
            continue
        for bet in b.get("bets") or []:
            if not _is_match_winner_bet(bet.get("name")):
                continue
            for val in bet.get("values") or []:
                vname = (val.get("value") or "").lower()
                price = _parse_odd(val.get("odd"))
                if price is None:
                    continue

                if vname in ("home", "1") or norm_team(vname, league) == home_n:
                    cur = best["HOME"]
                    if cur is None or price > cur["odds"]:
                        best["HOME"] = {"odds": float(price), "book": bname}
                elif vname in ("away", "2") or norm_team(vname, league) == away_n:
                    cur = best["AWAY"]
                    if cur is None or price > cur["odds"]:
                        best["AWAY"] = {"odds": float(price), "book": bname}
                elif vname in ("draw", "x"):
                    cur = best["DRAW"]
                    if cur is None or price > cur["odds"]:
                        best["DRAW"] = {"odds": float(price), "book": bname}
    return best


def best_price_totals(bookmakers: List[Dict[str, Any]]) -> Dict[str, Any]:
    lines: Dict[str, Dict[str, Any]] = {}
    for b in bookmakers or []:
        bname = b.get("name")
        if bname and "oddsportal" in bname.lower():
            continue
        for bet in b.get("bets") or []:
            if not _is_totals_bet(bet.get("id")):
                continue
            for val in bet.get("values") or []:
                vname = (val.get("value") or "").lower().strip()
                price = _parse_odd(val.get("odd"))
                if price is None:
                    continue
                if vname.startswith("over "):
                    side = "over"
                    num = vname.replace("over", "").strip()
                elif vname.startswith("under "):
                    side = "under"
                    num = vname.replace("under", "").strip()
                else:
                    continue

                try:
                    line = float(num)
                except Exception:
                    continue

                line_key = str(float(line))
                if line_key not in lines:
                    lines[line_key] = {"over": None, "under": None}
                cur = lines[line_key][side]
                if cur is None or price > cur["odds"]:
                    lines[line_key][side] = {"odds": float(price), "book": bname}
    return lines


def best_price_btts(bookmakers: List[Dict[str, Any]]) -> Dict[str, Any]:
    best = {"YES": None, "NO": None}
    for b in bookmakers or []:
        bname = b.get("name")
        for bet in b.get("bets") or []:
            if not _is_btts_bet(bet.get("id"), bet.get("name")):
                continue
            for val in bet.get("values") or []:
                vname = (val.get("value") or "").lower().strip()
                price = _parse_odd(val.get("odd"))
                if price is None:
                    continue
                if vname in ("yes", "y"):
                    cur = best["YES"]
                    if cur is None or price > cur["odds"]:
                        best["YES"] = {"odds": float(price), "book": bname}
                elif vname in ("no", "n"):
                    cur = best["NO"]
                    if cur is None or price > cur["odds"]:
                        best["NO"] = {"odds": float(price), "book": bname}
    return best


def _extract_bookmakers(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    # payload["response"] can be a list with single element per fixture
    for item in payload.get("response") or []:
        bks = item.get("bookmakers")
        if bks:
            return bks
    return []


def _fetch_bookmakers_for_fixture(
    base: str,
    headers: Dict[str, str],
    cache_dir: str,
    league_id: str,
    season: str,
    fixture_id: Any,
    odds_date: str,
    bookmaker_id: str,
    timezone_param: str,
) -> List[Dict[str, Any]]:
    url = f"{base}/odds"
    attempts: List[Dict[str, Any]] = []

    # 1) Preferred request (date + bookmaker)
    params_base = {
        "fixture": fixture_id,
        "league": league_id,
        "season": season,
    }
    p1 = dict(params_base)
    p1["date"] = odds_date
    if bookmaker_id:
        p1["bookmaker"] = bookmaker_id
    if timezone_param:
        p1["timezone"] = timezone_param
    attempts.append(p1)

    # 2) Same day but without bookmaker constraint (may unlock women/alt books)
    p2 = dict(params_base)
    p2["date"] = odds_date
    if timezone_param:
        p2["timezone"] = timezone_param
    attempts.append(p2)

    # 3) No date filter with preferred bookmaker
    p3 = dict(params_base)
    if bookmaker_id:
        p3["bookmaker"] = bookmaker_id
    if timezone_param:
        p3["timezone"] = timezone_param
    attempts.append(p3)

    # 4) Broadest query: no date and no bookmaker filters
    p4 = dict(params_base)
    if timezone_param:
        p4["timezone"] = timezone_param
    attempts.append(p4)

    seen = set()
    for idx, params in enumerate(attempts, start=1):
        key = tuple(sorted(params.items()))
        if key in seen:
            continue
        seen.add(key)
        payload = _get_json_cached(url, params, headers, cache_dir)
        bks = _extract_bookmakers(payload)
        if bks:
            if idx > 1:
                print(f"[odds] fallback hit fixture={fixture_id} attempt={idx} bookmakers={len(bks)}")
            return bks
    return []


def main() -> None:
    load_dotenv(override=False)

    api_key = os.getenv("API_FOOTBALL_KEY")
    if not api_key:
        raise SystemExit("Falta API_FOOTBALL_KEY en .env")

    DATA_DIR = os.getenv("DATA_DIR", "data")

    base = os.getenv("API_FOOTBALL_BASE", "https://v3.football.api-sports.io").rstrip("/")
    headers = {"x-apisports-key": api_key}
    cache_dir = os.getenv("CACHE_DIR_API_FOOTBALL", f"./{DATA_DIR}/cache/api_football")

    league = os.getenv("LEAGUE", "ligamx")
    day = os.getenv("DAY", date.today().isoformat())
    days_ahead = int(os.getenv("DAYS_AHEAD", "0"))

    league_env_key = f"{league.upper()}_LEAGUE_ID"
    league_id = os.getenv(league_env_key)
    if not league_id and league == "ligamx":
        league_id = os.getenv("API_FOOTBALL_LEAGUE_ID") or os.getenv("LIGAMX_LEAGUE_ID")
    season = os.getenv(f"{league.upper()}_SEASON") or os.getenv("API_FOOTBALL_SEASON") or os.getenv("LIGAMX_SEASON") or str(date.fromisoformat(day).year)
    if not league_id:
        raise SystemExit(f"Falta {league_env_key} en .env")

    timezone_param = os.getenv("API_FOOTBALL_TIMEZONE", "")
    bookmaker_id = os.getenv("API_FOOTBALL_BOOKMAKER_ID", "4").strip()
    odds_date = os.getenv("API_FOOTBALL_ODDS_DATE", day)

    default_out = f"./{DATA_DIR}/fuente/{league}/odds/odds_ml_ou_bulk_{day}.json"
    out_path = Path(os.getenv("OUT_PATH_ODDS", os.getenv("OUT_PATH", default_out)))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fixtures_path = os.getenv("FIXTURES_PATH", f"./{DATA_DIR}/fuente/{league}/fixtures/fixtures_{day}.json")
    if not os.path.exists(fixtures_path):
        raise SystemExit(f"No existe FIXTURES_PATH: {fixtures_path}")

    fixtures = json.loads(Path(fixtures_path).read_text(encoding="utf-8"))
    if not fixtures:
        out_path.write_text(json.dumps([], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"OK -> {out_path} (items=0)")
        return

    sleep_seconds = float(os.getenv("SLEEP_SECONDS", "0.2"))
    mode = os.getenv("API_FOOTBALL_ODDS_MODE", "per_fixture").lower()

    odds_by_fixture: Dict[str, List[Dict[str, Any]]] = {}
    if mode == "league_date":
        date_from = date.fromisoformat(day)
        date_to = date_from + timedelta(days=days_ahead)
        url = f"{base}/odds"
        params = {
            "league": league_id,
            "season": season,
            "date": odds_date,
        }
        if bookmaker_id:
            params["bookmaker"] = bookmaker_id
        if timezone_param:
            params["timezone"] = timezone_param
        payload = _get_json_cached(url, params, headers, cache_dir)
        for item in payload.get("response") or []:
            fx = item.get("fixture") or {}
            fid = fx.get("id")
            if not fid:
                continue
            odds_by_fixture[str(fid)] = item.get("bookmakers") or []
        time.sleep(sleep_seconds)
    else:
        for fx in fixtures:
            fid = fx.get("match_id")
            if not fid:
                continue
            odds_by_fixture[str(fid)] = _fetch_bookmakers_for_fixture(
                base=base,
                headers=headers,
                cache_dir=cache_dir,
                league_id=league_id,
                season=season,
                fixture_id=fid,
                odds_date=odds_date,
                bookmaker_id=bookmaker_id,
                timezone_param=timezone_param,
            )
            time.sleep(sleep_seconds)

    out = []
    kept = 0

    for fx in fixtures:
        fid = fx.get("match_id")
        home = fx.get("home")
        away = fx.get("away")
        kickoff = fx.get("utc_kickoff")
        if not fid or not home or not away or not kickoff:
            continue

        kickoff_utc = _to_utc_iso(kickoff)
        kept += 1

        bks = odds_by_fixture.get(str(fid), [])
        best_ml = best_price_h2h(bks, home, away, league)
        best_totals = best_price_totals(bks)
        best_btts = best_price_btts(bks)

        out.append(
            {
                "event_id": fid,
                "kickoff_utc": kickoff_utc,
                "home": home,
                "away": away,
                "home_norm": norm_team(home, league),
                "away_norm": norm_team(away, league),
                "regions": "api_football",
                "markets": "h2h,totals,btts",
                "best": {
                    "ml": best_ml,
                    "totals_key": "totals",
                    "totals_by_line": best_totals,
                    "btts": best_btts,
                },
            }
        )

    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK -> {out_path} items={len(out)} (kept={kept}, DAY={day})")


if __name__ == "__main__":
    main()
