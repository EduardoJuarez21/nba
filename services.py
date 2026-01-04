import os
import threading
import uuid
from datetime import timezone
from contextlib import contextmanager

import psycopg2
import requests
from flask import jsonify

import main

_jobs = {}
_lock = threading.Lock()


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
                rows_saved = _db_put_picks_rows(league, day, tsv_text)
                if rows_saved:
                    msg = f"Picks guardados | liga={league} | dia={day} | filas={rows_saved}"
                    _send_telegram_message(msg)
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
    if league in ("nba", "nfl"):
        os.environ["LEAGUE"] = league
        return
    env_prefix = league.upper()
    comp = os.getenv(f"{env_prefix}_COMPETITION_CODE")
    odds = os.getenv(f"{env_prefix}_ODDS_SPORT")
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

        decision = (row.get("decision") or "").strip().upper()
        bet_flag = 1 if decision.startswith("BET") else 0
        line_val = row.get("line") or ""
        market = row.get("pick_market") or row.get("market") or "NO_PICK"
        pick = row.get("pick") or "NO_PICK"
        rows.append(
            {
                "kickoff_utc": row.get("kickoff_utc") or None,
                "home": home,
                "away": away,
                "market": market,
                "pick": pick,
                "line": float(line_val) if line_val else None,
                "odds": to_float(row.get("odds", "")),
                "p_hat": to_float(row.get("p_hat", "")),
                "ev": to_float(row.get("ev", "")),
                "bet": bet_flag,
            }
        )
    return rows


def _telegram_config() -> tuple[str, str] | None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return None
    return token, chat_id


def _send_telegram_message(text: str) -> bool:
    config = _telegram_config()
    if not config:
        return False
    token, chat_id = config
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = {"chat_id": chat_id, "text": text}
        resp = requests.post(url, json=payload, timeout=10)
        resp.raise_for_status()
        return True
    except Exception:
        return False


def _db_put_picks_rows(league: str, day: str, tsv_text: str) -> int:
    rows = _parse_picks_rows(tsv_text)
    if not rows:
        return 0
    with _db_conn() as conn:
        if conn is None:
            return 0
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
                    r["bet"],
                )
                for r in rows
            ]
            cur.executemany(
                """
                insert into picks_rows
                (league, day, kickoff_utc, home, away, market, pick, line, odds, p_hat, ev, bet)
                values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                on conflict (league, day, kickoff_utc, market, pick, line)
                do update set
                  home = excluded.home,
                  away = excluded.away,
                  odds = excluded.odds,
                  p_hat = excluded.p_hat,
                  ev = excluded.ev,
                  bet = excluded.bet,
                  created_at = now()
                """,
                values,
            )
            conn.commit()
    return len(rows)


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


def _db_get_picks_rows(league: str, day: str) -> list:
    with _db_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            cur.execute(
                """
                select kickoff_utc, home, away, market, pick, line, odds, p_hat, ev, result, bet
                from picks_rows
                where league = %s and day = %s
                order by kickoff_utc asc, market asc
                """,
                (league, day),
            )
            rows = cur.fetchall()
    items = []
    for kickoff_utc, home, away, market, pick, line, odds, p_hat, ev, result, bet in rows:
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
                "bet": 0 if bet in (None, "") else int(bet),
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
                select league, day, kickoff_utc, home, away, market, pick, line, odds, p_hat, ev, result, bet
                from picks_rows
                where day = %s
                order by day desc, kickoff_utc desc, league asc, market asc
                """,
                (day,),
            )
            rows = cur.fetchall()
    items = []
    for league, day, kickoff_utc, home, away, market, pick, line, odds, p_hat, ev, result, bet in rows:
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
                "bet": 0 if bet in (None, "") else int(bet),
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


def queue_job(league: str, payload: dict | None):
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


def get_status(job_id: str):
    with _lock:
        info = _jobs.get(job_id)
    if not info:
        return jsonify({"status": "not_found", "job_id": job_id}), 404
    return jsonify({"job_id": job_id, **info})
