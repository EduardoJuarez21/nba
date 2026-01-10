import os
import uuid

from flask import Blueprint, jsonify, request

from src.services import _db_conn, _db_put_picks_rows, _normalize_day, _picks_path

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
