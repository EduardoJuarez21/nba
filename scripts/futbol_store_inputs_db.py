import json
import os
import re
from datetime import date
from typing import Any, Dict, Tuple

import psycopg2
from psycopg2.extras import Json
from dotenv import load_dotenv


def _normalize_team(name: str) -> str:
    raw = (name or "").strip().lower()
    raw = re.sub(r"[^a-z0-9]+", "", raw)
    return raw


def _read_json(path: str) -> list:
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _db_url() -> str | None:
    return os.getenv("DATABASE_URL") or os.getenv("SUPABASE_DB_URL")


def _ensure_table(conn, table: str) -> None:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            create table if not exists {table} (
                league text not null,
                day date not null,
                home text not null,
                away text not null,
                features_json jsonb,
                odds_json jsonb,
                enriched_json jsonb,
                created_at timestamptz not null default now(),
                updated_at timestamptz not null default now(),
                primary key (league, day, home, away)
            )
            """
        )
        conn.commit()


def main() -> None:
    load_dotenv(override=False)

    db_url = _db_url()
    if not db_url:
        print("[inputs_db] falta DATABASE_URL; skip")
        return

    league = os.getenv("LEAGUE", "ligamx").lower()
    day = os.getenv("DAY", "").strip()
    if not day:
        day = date.today().isoformat()

    context_path = os.getenv("CONTEXT_PATH", "")
    enriched_path = os.getenv("ENRICHED_PATH", "")
    odds_path = os.getenv("ODDS_PATH", "")

    features = _read_json(context_path)
    enriched = _read_json(enriched_path)
    odds = _read_json(odds_path)

    enriched_by_id: Dict[int, Dict[str, Any]] = {}
    enriched_by_team: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for item in enriched or []:
        match_id = item.get("match_id") or (item.get("match") or {}).get("match_id")
        home = (item.get("match") or {}).get("home") or item.get("home")
        away = (item.get("match") or {}).get("away") or item.get("away")
        if match_id:
            enriched_by_id[int(match_id)] = item
        if home and away:
            enriched_by_team[(_normalize_team(home), _normalize_team(away))] = item

    odds_by_id: Dict[int, Dict[str, Any]] = {}
    odds_by_team: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for item in odds or []:
        match_id = item.get("event_id") or item.get("match_id")
        home = item.get("home")
        away = item.get("away")
        if match_id:
            odds_by_id[int(match_id)] = item
        if home and away:
            odds_by_team[(_normalize_team(home), _normalize_team(away))] = item

    rows = []
    for item in features or []:
        match = item.get("match") or {}
        match_id = match.get("match_id") or item.get("match_id")
        home = match.get("home") or item.get("home")
        away = match.get("away") or item.get("away")
        if not home or not away:
            continue
        odds_json = None
        enriched_json = None
        if match_id:
            odds_json = odds_by_id.get(int(match_id))
            enriched_json = enriched_by_id.get(int(match_id))
        if odds_json is None:
            odds_json = odds_by_team.get((_normalize_team(home), _normalize_team(away)))
        if enriched_json is None:
            enriched_json = enriched_by_team.get((_normalize_team(home), _normalize_team(away)))
        rows.append((league, day, home, away, item, odds_json, enriched_json))

    if not rows:
        print("[inputs_db] no rows to store")
        return

    table = os.getenv("PICKS_INPUTS_TABLE", "picks_inputs")

    try:
        conn = psycopg2.connect(db_url, connect_timeout=5)
    except Exception as exc:
        print(f"[inputs_db] db connect failed: {exc}")
        return

    with conn:
        _ensure_table(conn, table)
        with conn.cursor() as cur:
            cur.executemany(
                f"""
                insert into {table} (league, day, home, away, features_json, odds_json, enriched_json)
                values (%s, %s, %s, %s, %s, %s, %s)
                on conflict (league, day, home, away)
                do update set
                    features_json = excluded.features_json,
                    odds_json = excluded.odds_json,
                    enriched_json = excluded.enriched_json,
                    updated_at = now()
                """,
                [
                    (
                        league,
                        day,
                        home,
                        away,
                        Json(features_json),
                        Json(odds_json),
                        Json(enriched_json),
                    )
                    for (league, day, home, away, features_json, odds_json, enriched_json) in rows
                ],
            )
            conn.commit()

    print(f"[inputs_db] stored {len(rows)} rows into {table}")


if __name__ == "__main__":
    main()
