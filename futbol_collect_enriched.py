import hashlib
import json
import os
import time
from datetime import date

import requests
from dotenv import load_dotenv

load_dotenv()

TOKEN = os.getenv("FOOTBALL_DATA_TOKEN")
DAY = os.getenv("DAY", date.today().isoformat())
LEAGUE = os.getenv("LEAGUE", "epl")

if not TOKEN:
    raise SystemExit("Falta FOOTBALL_DATA_TOKEN en .env")

BASE = "https://api.football-data.org/v4"
HEADERS = {"X-Auth-Token": TOKEN}

default_fixtures = f"./fuente/{LEAGUE}/fixtures/fixtures_{DAY}.json"
FIXTURES_PATH = os.getenv("FIXTURES_PATH", default_fixtures)

default_out = f"./fuente/{LEAGUE}/enriched/enriched_{DAY}.json"
OUT_PATH = os.getenv("OUT_PATH_ENRICHED", os.getenv("OUT_PATH", default_out))
CACHE_DIR = os.getenv("CACHE_DIR", "./cache_fd")

SLEEP_SECONDS = float(os.getenv("SLEEP_SECONDS", "6.2"))
ONLY_PENDING = os.getenv("ONLY_PENDING", "false").lower() == "true"


def cache_path(url: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    h = hashlib.sha1(url.encode("utf-8")).hexdigest()
    return os.path.join(CACHE_DIR, f"{h}.json")


def get_json(url: str, use_cache: bool = True) -> dict:
    cp = cache_path(url)
    if use_cache and os.path.exists(cp):
        with open(cp, "r", encoding="utf-8") as f:
            return json.load(f)

    r = requests.get(url, headers=HEADERS, timeout=30)
    if r.status_code >= 400:
        print("STATUS:", r.status_code)
        print("URL:", url)
        print("BODY:", r.text[:800])
        r.raise_for_status()

    data = r.json()
    with open(cp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data


def main() -> None:
    fixtures = json.load(open(FIXTURES_PATH, "r", encoding="utf-8"))
    if not fixtures:
        os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump([], f, ensure_ascii=False, indent=2)
        print(f"OK -> {OUT_PATH} (items=0)")
        return

    enriched = []

    for i, fx in enumerate(fixtures, start=1):
        status = fx.get("status")
        if ONLY_PENDING and status not in ("SCHEDULED", "TIMED", "IN_PLAY", "PAUSED"):
            continue

        mid = fx["match_id"]
        url_detail = f"{BASE}/matches/{mid}"
        url_h2h = f"{BASE}/matches/{mid}/head2head"

        detail = get_json(url_detail, use_cache=True)
        time.sleep(SLEEP_SECONDS)
        h2h = get_json(url_h2h, use_cache=True)
        time.sleep(SLEEP_SECONDS)

        enriched.append({"match": fx, "detail": detail, "head2head": h2h})

        print(f"[{i}/{len(fixtures)}] OK match_id={mid}")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(enriched, f, ensure_ascii=False, indent=2)

    print(f"OK -> {OUT_PATH} (items={len(enriched)})")


if __name__ == "__main__":
    main()
