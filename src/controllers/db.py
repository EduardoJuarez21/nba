import os
import time
import uuid

from flask import Blueprint, jsonify, request

from src.services import _db_conn, _db_put_picks_rows, _normalize_day, _picks_path, fetch_calendar_and_store

db_bp = Blueprint("db", __name__)


@db_bp.get("/db/ping")
def db_ping():
    with _db_conn() as conn:
        if conn is None:
            return jsonify({"status": "error", "error": "DATABASE_URL not set"}), 500
        with conn.cursor() as cur:
            cur.execute("select 1")
            cur.fetchone()
    return jsonify({"status": "ok"})


@db_bp.post("/db/prueba")
def db_prueba_insert():
    payload = request.get_json(silent=True) or {}
    test_val = payload.get("test", "hola")
    with _db_conn() as conn:
        if conn is None:
            return jsonify({"status": "error", "error": "DATABASE_URL not set"}), 500
        with conn.cursor() as cur:
            cur.execute("insert into prueba (test) values (%s) returning id", (test_val,))
            new_id = cur.fetchone()[0]
            conn.commit()
    return jsonify({"status": "ok", "id": new_id, "test": test_val})


@db_bp.post("/prueba")
def prueba_insert_random():
    test_val = f"prueba_{uuid.uuid4().hex[:8]}"
    with _db_conn() as conn:
        if conn is None:
            return jsonify({"status": "error", "error": "DATABASE_URL not set"}), 500
        with conn.cursor() as cur:
            cur.execute("insert into prueba (test) values (%s) returning id", (test_val,))
            new_id = cur.fetchone()[0]
            conn.commit()
    return jsonify({"status": "ok", "id": new_id, "test": test_val})


@db_bp.get("/db/picks_cache/test")
def db_picks_cache_test():
    league = request.args.get("league", "epl").lower()
    day = _normalize_day(request.args.get("day")) or os.getenv("DAY") or "2026-01-01"
    with _db_conn() as conn:
        if conn is None:
            return jsonify({"status": "error", "error": "DATABASE_URL not set"}), 500
        with conn.cursor() as cur:
            cur.execute(
                """
                insert into picks_cache (league, day, tsv_text)
                values (%s, %s, %s)
                on conflict (league, day) do nothing
                returning league
                """,
                (league, day, "test\ttrow"),
            )
            inserted = cur.fetchone() is not None
            conn.commit()
            cur.execute(
                "select tsv_text from picks_cache where league = %s and day = %s",
                (league, day),
            )
            row = cur.fetchone()
    return jsonify(
        {
            "status": "ok",
            "league": league,
            "day": day,
            "inserted": inserted,
            "tsv_text": row[0] if row else None,
        }
    )


@db_bp.post("/db/picks_rows/backfill")
def db_picks_rows_backfill():
    league = request.args.get("league", "epl").lower()
    day = _normalize_day(request.args.get("day")) or os.getenv("DAY")
    if not day:
        return jsonify({"status": "error", "error": "Falta day"}), 400
    tsv_path = _picks_path(league, day)
    if not os.path.exists(tsv_path):
        return jsonify({"status": "not_found", "path": tsv_path}), 404
    tsv_text = open(tsv_path, "r", encoding="utf-8").read()
    _db_put_picks_rows(league, day, tsv_text)
    return jsonify({"status": "ok", "league": league, "day": day})


@db_bp.post("/calendario")
def calendario_post():
    request_id = uuid.uuid4().hex[:8]
    started = time.perf_counter()
    payload = request.get_json(silent=True) or {}
    print(
        f"[calendario:{request_id}] request "
        f"league={payload.get('league')} day={payload.get('day')} days_ahead={payload.get('days_ahead', 0)}"
    )
    league = (payload.get("league") or "").lower().strip()
    if not league:
        print(f"[calendario:{request_id}] missing league")
        return jsonify({"status": "error", "error": "Falta league"}), 400

    day_raw = payload.get("day")
    day = _normalize_day(day_raw) if day_raw else None
    if day_raw and not day:
        print(f"[calendario:{request_id}] invalid day format day={day_raw}")
        return jsonify({"status": "error", "error": "Formato invalido para day. Usa YYYY-MM-DD."}), 400

    days_ahead = payload.get("days_ahead", 0)
    try:
        days_ahead = int(days_ahead)
    except (TypeError, ValueError):
        print(f"[calendario:{request_id}] invalid days_ahead value={payload.get('days_ahead')}")
        return jsonify({"status": "error", "error": "days_ahead invalido"}), 400
    if days_ahead < 0:
        print(f"[calendario:{request_id}] negative days_ahead={days_ahead}")
        return jsonify({"status": "error", "error": "days_ahead no puede ser negativo"}), 400

    try:
        print(
            f"[calendario:{request_id}] fetching calendar "
            f"league={league} day={day} days_ahead={days_ahead}"
        )
        fixtures, saved = fetch_calendar_and_store(league, day, days_ahead)
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        print(
            f"[calendario:{request_id}] failed "
            f"league={league} day={day} days_ahead={days_ahead} elapsed_ms={elapsed_ms} error={exc}"
        )
        return jsonify({"status": "error", "error": str(exc)}), 400
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    print(
        f"[calendario:{request_id}] success "
        f"league={league} day={day} days_ahead={days_ahead} "
        f"fixtures={len(fixtures)} saved={saved} elapsed_ms={elapsed_ms}"
    )

    return jsonify(
        {
            "status": "ok",
            "league": league,
            "day": day,
            "days_ahead": days_ahead,
            "fixtures": len(fixtures),
            "saved": saved,
        }
    )
