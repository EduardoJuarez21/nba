import hashlib
import json
import os
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import requests
from dotenv import load_dotenv

ENV_PATH = Path(os.getenv("ENV_PATH", ".env"))
if ENV_PATH.is_file():
    load_dotenv(ENV_PATH, override=False)

BASE = "https://v1.basketball.api-sports.io"
_raw_key = os.getenv("APISPORTS_KEY", "").strip()
if not _raw_key:
    raise SystemExit("Falta APISPORTS_KEY en .env")

key_path = Path(_raw_key)
if key_path.is_file():
    API_KEY = key_path.read_text(encoding="utf-8").strip()
else:
    API_KEY = _raw_key

NBA_LEAGUE_ID = int(os.getenv("NBA_LEAGUE_ID", "12"))
CACHE_DIR = Path(os.getenv("NBA_CACHE_DIR", "./cache/apisports"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_TTL_SECONDS = int(os.getenv("NBA_CACHE_TTL_SECONDS", "86400"))
FORCE_REFRESH = os.getenv("FORCE_REFRESH", "false").lower() == "true"


def _cache_key(path: str, params: Dict[str, Any]) -> str:
    items = "&".join(f"{k}={params[k]}" for k in sorted(params.keys()))
    raw = f"{path}?{items}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def api_get(path: str, params: Dict[str, Any], cache_ttl: int | None = None) -> Tuple[Any, Dict[str, Any]]:
    key = _cache_key(path, params)
    fp = CACHE_DIR / f"{key}.json"
    ttl = CACHE_TTL_SECONDS if cache_ttl is None else cache_ttl

    if not FORCE_REFRESH and fp.exists():
        age = time.time() - fp.stat().st_mtime
        if age <= ttl:
            data = json.loads(fp.read_text(encoding="utf-8"))
            return data, {"cached": True, "cache_file": str(fp), "cache_age_seconds": int(age)}

    url = f"{BASE}/{path.lstrip('/')}"
    headers = {"x-apisports-key": API_KEY}
    print(f"[nba] api_get url={url} params={params}")
    r = requests.get(url, headers=headers, params=params, timeout=30)
    meta = {
        "cached": False,
        "cache_file": str(fp),
        "status_code": r.status_code,
    }
    if r.status_code >= 400:
        meta["body_head"] = r.text[:800]
        raise SystemExit(f"Error consultando API-SPORTS: {meta}")

    fp.write_text(r.text, encoding="utf-8")
    return r.json(), meta


def resolve_season(day_str: str) -> str:
    season_override = os.getenv("NBA_SEASON")
    if season_override:
        return season_override

    payload, _ = api_get("leagues", {"id": NBA_LEAGUE_ID}, cache_ttl=7 * 86400)
    resp = (payload or {}).get("response") or []
    if not resp:
        raise SystemExit("No se pudo resolver la temporada NBA")

    season_items = resp[0].get("seasons") if isinstance(resp[0], dict) else None
    if not season_items:
        season_items = resp

    try:
        day = date.fromisoformat(day_str)
    except Exception:
        return (season_items[0].get("season") if isinstance(season_items[0], dict) else "") or ""

    for item in season_items:
        start = item.get("start")
        end = item.get("end")
        season = item.get("season")
        if not (start and end and season):
            continue
        try:
            start_d = date.fromisoformat(start)
            end_d = date.fromisoformat(end)
        except Exception:
            continue
        if start_d <= day <= end_d:
            return season

    return season_items[0].get("season") if season_items else ""


def iso_utc_from_timestamp(ts: int | float | None) -> str:
    if not ts:
        return ""
    dt = datetime.fromtimestamp(ts, tz=timezone.utc).replace(microsecond=0)
    return dt.isoformat().replace("+00:00", "Z")


def versioned_path(league: str, subdir: str, name: str, day: str) -> str:
    safe_day = day.replace("/", "-")
    return str(Path("fuente") / league / subdir / f"{name}_{safe_day}.json")
