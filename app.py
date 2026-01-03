import os
import threading
import uuid
from datetime import timezone
from contextlib import contextmanager
from flask import Flask, jsonify, request
from flask_cors import CORS
from dotenv import load_dotenv
import psycopg2

import main

load_dotenv()

app = Flask(__name__)
CORS(app)

_jobs = {}
_lock = threading.Lock()

LEAGUE_DEFAULTS = {
    "epl": {"competition_code": "PL", "odds_sport": "soccer_epl"},
    "laliga": {"competition_code": "PD", "odds_sport": "soccer_spain_la_liga"},
    "ligamx": {"competition_code": "LMX", "odds_sport": "soccer_mexico_ligamx"},
    "seriea": {"competition_code": "SA", "odds_sport": "soccer_italy_serie_a"},
}


def _run_job(job_id: str, day_value: str | None, league: str) -> None:
    with _lock:
        _jobs[job_id] = {"status": "running", "day": day_value or os.getenv("DAY"), "league": league}
    try:
        _apply_league_env(league)
        if day_value:
            os.environ["DAY"] = day_value
        result = main.main()
        with _lock:
            if result == "no_fixtures":
                _jobs[job_id] = {
                    "status": "no_fixtures",
                    "message": "No hay partidos disponibles",
                    "day": day_value or os.getenv("DAY"),
                    "league": league,
                }
            else:
                _jobs[job_id] = {"status": "ok", "day": day_value or os.getenv("DAY"), "league": league}
        day = day_value or os.getenv("DAY")
        if day:
            tsv_path = _picks_path(league, day)
            if os.path.exists(tsv_path):
                tsv_text = open(tsv_path, "r", encoding="utf-8").read()
                _db_put_picks(league, day, tsv_text)
                _db_put_picks_rows(league, day, tsv_text)
    except Exception as exc:
        with _lock:
            _jobs[job_id] = {"status": "error", "error": str(exc), "day": day_value or os.getenv("DAY"), "league": league}


def _parse_day(payload: dict | None) -> str | None:
    if not isinstance(payload, dict):
        return None
    day_input = payload.get("day")
    if not isinstance(day_input, str) or not day_input.strip():
        return None
    raw = day_input.strip()
    parts = raw.split("-")
    if len(parts) == 2 and all(p.isdigit() for p in parts):
        dd, mm = parts
        if len(dd) == 2 and len(mm) == 2:
            return f"2026-{mm}-{dd}"
    if len(parts) == 3 and all(p.isdigit() for p in parts):
        yyyy, mm, dd = parts
        if len(yyyy) == 4 and len(mm) == 2 and len(dd) == 2:
            return f"{yyyy}-{mm}-{dd}"
    return None


def _normalize_day(raw: str | None) -> str | None:
    if raw is None:
        return None
    return _parse_day({"day": raw})


def _apply_league_env(league: str) -> None:
    league = league.lower().strip()
    defaults = LEAGUE_DEFAULTS.get(league, {})
    env_prefix = league.upper()
    comp = os.getenv(f"{env_prefix}_COMPETITION_CODE", defaults.get("competition_code"))
    odds = os.getenv(f"{env_prefix}_ODDS_SPORT", defaults.get("odds_sport"))
    if not comp:
        raise ValueError(f"Missing competition code for league '{league}'. Set {env_prefix}_COMPETITION_CODE.")
    if not odds:
        raise ValueError(f"Missing odds sport key for league '{league}'. Set {env_prefix}_ODDS_SPORT.")
    os.environ["LEAGUE"] = league
    os.environ["COMPETITION_CODE"] = comp
    os.environ["ODDS_SPORT"] = odds


def _picks_path(league: str, day: str) -> str:
    return os.path.join("out", league, f"picks_{day}.tsv")


def _db_url() -> str | None:
    return os.getenv("DATABASE_URL") or os.getenv("SUPABASE_DB_URL")


@contextmanager
def _db_conn():
    db_url = _db_url()
    if not db_url:
        yield None
        return
    conn = psycopg2.connect(db_url)
    try:
        yield conn
    finally:
        conn.close()


def _db_get_picks(league: str, day: str) -> str | None:
    with _db_conn() as conn:
        if conn is None:
            return None
        with conn.cursor() as cur:
            cur.execute(
                "select tsv_text from picks_cache where league = %s and day = %s",
                (league, day),
            )
            row = cur.fetchone()
            return row[0] if row else None


def _db_put_picks(league: str, day: str, tsv_text: str) -> None:
    with _db_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            cur.execute(
                """
                insert into picks_cache (league, day, tsv_text)
                values (%s, %s, %s)
                on conflict (league, day)
                do update set tsv_text = excluded.tsv_text, created_at = now()
                """,
                (league, day, tsv_text),
            )
            conn.commit()


def _parse_picks_rows(tsv_text: str):
    lines = [ln.rstrip("\n") for ln in tsv_text.splitlines() if ln.strip()]
    if not lines:
        return []
    headers = lines[0].split("\t")
    rows = []
    for line in lines[1:]:
        parts = line.split("\t")
        row = {headers[i]: parts[i] if i < len(parts) else "" for i in range(len(headers))}
        match = row.get("match", "")
        if " vs " in match:
            home, away = match.split(" vs ", 1)
        else:
            home, away = match, ""

        def to_float(val: str):
            return float(val) if val else None

        line_val = row.get("line") or ""
        rows.append(
            {
                "kickoff_utc": row.get("kickoff_utc") or None,
                "home": home,
                "away": away,
                "market": row.get("pick_market") or None,
                "pick": row.get("pick") or None,
                "line": float(line_val) if line_val else None,
                "odds": to_float(row.get("odds", "")),
                "p_hat": to_float(row.get("p_hat", "")),
                "ev": to_float(row.get("ev", "")),
            }
        )
    return rows


def _db_put_picks_rows(league: str, day: str, tsv_text: str) -> None:
    rows = _parse_picks_rows(tsv_text)
    if not rows:
        return
    with _db_conn() as conn:
        if conn is None:
            return
        with conn.cursor() as cur:
            values = [
                (
                    league,
                    day,
                    r["kickoff_utc"],
                    r["home"],
                    r["away"],
                    r["market"],
                    r["pick"],
                    r["line"],
                    r["odds"],
                    r["p_hat"],
                    r["ev"],
                )
                for r in rows
            ]
            cur.executemany(
                """
                insert into picks_rows
                (league, day, kickoff_utc, home, away, market, pick, line, odds, p_hat, ev)
                values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                on conflict (league, day, kickoff_utc, market, pick, line)
                do update set
                  home = excluded.home,
                  away = excluded.away,
                  odds = excluded.odds,
                  p_hat = excluded.p_hat,
                  ev = excluded.ev,
                  created_at = now()
                """,
                values,
            )
            conn.commit()


def _parse_tsv(tsv_text: str):
    lines = [ln.rstrip("\n") for ln in tsv_text.splitlines() if ln.strip()]
    if not lines:
        return jsonify({"status": "empty", "items": []}), 200
    headers = lines[0].split("\t")
    items = []
    keep = {"kickoff_utc", "match", "pick_market", "pick", "line", "p_hat", "ev"}
    for line in lines[1:]:
        parts = line.split("\t")
        row = {headers[i]: parts[i] if i < len(parts) else "" for i in range(len(headers))}
        items.append({k: row.get(k, "") for k in keep})
    return jsonify({"status": "ok", "items": items}), 200


def _db_get_results(league: str, day: str) -> dict:
    with _db_conn() as conn:
        if conn is None:
            return {}
        with conn.cursor() as cur:
            cur.execute(
                """
                select kickoff_utc, market, pick, line, result
                from picks_rows
                where league = %s and day = %s
                """,
                (league, day),
            )
            rows = cur.fetchall()
    out = {}
    for kickoff_utc, market, pick, line, result in rows:
        if hasattr(kickoff_utc, "astimezone"):
            ko = kickoff_utc.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        else:
            ko = str(kickoff_utc)
        key = (ko, market, pick, "" if line is None else str(line))
        out[key] = result
    return out


def _attach_results(items: list, results: dict) -> list:
    for it in items:
        key = (
            it.get("kickoff_utc", ""),
            it.get("pick_market", ""),
            it.get("pick", ""),
            "" if it.get("line") is None else str(it.get("line")),
        )
        if key in results:
            it["result"] = results[key]
    return items


def _db_get_picks_rows(league: str, day: str) -> list:
    with _db_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute(
                """
                select kickoff_utc, home, away, market, pick, line, odds, p_hat, ev, result
                from picks_rows
                where league = %s and day = %s
                order by kickoff_utc asc, market asc
                """,
                (league, day),
            )
            rows = cur.fetchall()
    items = []
    for kickoff_utc, home, away, market, pick, line, odds, p_hat, ev, result in rows:
        if hasattr(kickoff_utc, "astimezone"):
            ko = kickoff_utc.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        else:
            ko = str(kickoff_utc)
        items.append(
            {
                "kickoff_utc": ko,
                "match": f"{home} vs {away}",
                "pick_market": market,
                "pick": pick,
                "line": "" if line is None else str(line),
                "odds": "" if odds is None else str(odds),
                "p_hat": "" if p_hat is None else str(p_hat),
                "ev": "" if ev is None else str(ev),
                "result": result or "",
            }
        )
    return items


def _db_get_all_picks_rows(day: str) -> list:
    with _db_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute(
                """
                select league, day, kickoff_utc, home, away, market, pick, line, odds, p_hat, ev, result
                from picks_rows
                where day = %s
                order by day desc, kickoff_utc desc, league asc, market asc
                """,
                (day,),
            )
            rows = cur.fetchall()
    items = []
    for league, day, kickoff_utc, home, away, market, pick, line, odds, p_hat, ev, result in rows:
        if hasattr(kickoff_utc, "astimezone"):
            ko = kickoff_utc.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        else:
            ko = str(kickoff_utc)
        items.append(
            {
                "league": league,
                "day": day,
                "kickoff_utc": ko,
                "match": f"{home} vs {away}",
                "pick_market": market,
                "pick": pick,
                "line": "" if line is None else str(line),
                "odds": "" if odds is None else str(odds),
                "p_hat": "" if p_hat is None else str(p_hat),
                "ev": "" if ev is None else str(ev),
                "result": result or "",
            }
        )
    return items


def _read_picks(path: str, league: str | None = None, day: str | None = None):
    if not os.path.exists(path):
        if league and day:
            tsv_text = _db_get_picks(league, day)
            if tsv_text:
                return _parse_tsv(tsv_text)
        return jsonify({"status": "not_found", "path": path}), 404
    with open(path, "r", encoding="utf-8") as f:
        return _parse_tsv(f.read())


@app.get("/")
def root():
    return {"ok": True, "service": "epl-api"}


def _queue_job(league: str, payload: dict | None):
    day_value = _parse_day(payload)
    if payload and isinstance(payload, dict) and payload.get("day") and not day_value:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    check_day = day_value or os.getenv("DAY")
    if check_day:
        cached = _db_get_picks(league, check_day)
        if cached:
            return jsonify({"status": "cached", "day": check_day, "league": league}), 200
    job_id = uuid.uuid4().hex
    t = threading.Thread(target=_run_job, args=(job_id, day_value, league), daemon=True)
    t.start()
    return jsonify({"status": "queued", "job_id": job_id, "day": day_value or os.getenv("DAY"), "league": league}), 202


@app.post("/epl")
def run_epl():
    return _queue_job("epl", request.get_json(silent=True))


@app.get("/epl/picks")
def run_epl_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return _queue_job("epl", payload)


@app.get("/laliga/picks")
def run_laliga_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return _queue_job("laliga", payload)


@app.get("/ligamx/picks")
def run_ligamx_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return _queue_job("ligamx", payload)


@app.get("/seriea/picks")
def run_seriea_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return _queue_job("seriea", payload)


@app.get("/status/<job_id>")
def get_status(job_id: str):
    with _lock:
        info = _jobs.get(job_id)
    if not info:
        return jsonify({"status": "not_found", "job_id": job_id}), 404
    return jsonify({"job_id": job_id, **info})


@app.get("/epl/status/<job_id>")
def get_status_epl(job_id: str):
    return get_status(job_id)


@app.get("/laliga/status/<job_id>")
def get_status_laliga(job_id: str):
    return get_status(job_id)


@app.get("/ligamx/status/<job_id>")
def get_status_ligamx(job_id: str):
    return get_status(job_id)


@app.get("/seriea/status/<job_id>")
def get_status_seriea(job_id: str):
    return get_status(job_id)


@app.get("/picks")
def get_picks():
    if request.args.get("day"):
        payload = {"day": request.args.get("day")}
        return _queue_job("epl", payload)
    path = os.getenv("OUT_TSV", "./out/epl_picks.tsv")
    return _read_picks(path)


@app.get("/picks/all")
def get_all_picks():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return jsonify({"status": "error", "error": "Falta day"}), 400
    items = _db_get_all_picks_rows(day)
    return jsonify({"status": "ok" if items else "empty", "day": day, "items": items}), 200


@app.get("/picks/result")
def get_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    league = request.args.get("league", "epl").lower()
    items = _db_get_picks_rows(league, day)
    return jsonify({"status": "ok" if items else "empty", "league": league, "day": day, "items": items}), 200
    path = _picks_path(league, day)
    resp, code = _read_picks(path, league=league, day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = league
    return jsonify(data)


@app.get("/epl/picks/result")
def get_epl_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("epl", day)
    return jsonify({"status": "ok" if items else "empty", "league": "epl", "day": day, "items": items}), 200
    path = _picks_path("epl", day)
    resp, code = _read_picks(path, league="epl", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "epl"
    return jsonify(data)


@app.get("/laliga/picks/result")
def get_laliga_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("laliga", day)
    return jsonify({"status": "ok" if items else "empty", "league": "laliga", "day": day, "items": items}), 200
    path = _picks_path("laliga", day)
    resp, code = _read_picks(path, league="laliga", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "laliga"
    return jsonify(data)


@app.get("/ligamx/picks/result")
def get_ligamx_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("ligamx", day)
    return jsonify({"status": "ok" if items else "empty", "league": "ligamx", "day": day, "items": items}), 200
    path = _picks_path("ligamx", day)
    resp, code = _read_picks(path, league="ligamx", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "ligamx"
    return jsonify(data)


@app.get("/seriea/picks/result")
def get_seriea_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("seriea", day)
    return jsonify({"status": "ok" if items else "empty", "league": "seriea", "day": day, "items": items}), 200
    path = _picks_path("seriea", day)
    resp, code = _read_picks(path, league="seriea", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "seriea"
    return jsonify(data)




@app.get("/predictions")
def get_predictions():
    league = request.args.get("league", os.getenv("LEAGUE", "epl")).lower()
    path = os.getenv("OUT_PATH_PRED", f"./fuente/{league}/predictions/predictions_with_odds.json")
    if not os.path.exists(path):
        return jsonify({"status": "not_found", "path": path}), 404
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


@app.post("/picks/result/update")
def update_pick_result():
    payload = request.get_json(silent=True) or {}
    league = (payload.get("league") or "epl").lower()
    day_raw = payload.get("day")
    day = _normalize_day(day_raw) or day_raw
    kickoff_utc = payload.get("kickoff_utc")
    market = payload.get("market")
    pick = payload.get("pick")
    line = payload.get("line")
    result = payload.get("result")

    if not (day and kickoff_utc and market and pick):
        return jsonify({"status": "error", "error": "Faltan campos requeridos"}), 400

    if result not in (None, "", "V", "E", "D"):
        return jsonify({"status": "error", "error": "Resultado invalido. Usa V/E/D o vacío."}), 400

    with _db_conn() as conn:
        if conn is None:
            return jsonify({"status": "error", "error": "DATABASE_URL not set"}), 500
        with conn.cursor() as cur:
            cur.execute(
                """
                update picks_rows
                set result = %s
                where league = %s
                  and day = %s
                  and kickoff_utc = %s
                  and market = %s
                  and pick = %s
                  and line is not distinct from %s
                returning id
                """,
                (result if result not in ("", None) else None, league, day, kickoff_utc, market, pick, line),
            )
            row = cur.fetchone()
            conn.commit()

    if not row:
        return jsonify({"status": "not_found"}), 404
    return jsonify({"status": "ok", "id": row[0], "result": result})


@app.get("/db/ping")
def db_ping():
    with _db_conn() as conn:
        if conn is None:
            return jsonify({"status": "error", "error": "DATABASE_URL not set"}), 500
        with conn.cursor() as cur:
            cur.execute("select 1")
            cur.fetchone()
    return jsonify({"status": "ok"})


@app.post("/db/prueba")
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


@app.post("/prueba")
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


@app.get("/db/picks_cache/test")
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
                (league, day, "test\\trow"),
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


@app.post("/db/picks_rows/backfill")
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


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)
