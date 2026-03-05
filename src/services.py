import os
import re
import threading
import unicodedata
import uuid
from datetime import date, datetime, timedelta, timezone
from contextlib import contextmanager

import psycopg2
from psycopg2.extras import Json
import requests
from flask import jsonify

from src import main

_jobs = {}
_lock = threading.Lock()
_DB_COLUMNS_CACHE: dict[tuple[str, str], bool] = {}
_MATCH_PIPELINE_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_MATCH_PIPELINE_LOCKS_GUARD = threading.Lock()


def _log_event(scope: str, message: str) -> None:
    print(f"[{scope}] {message}")


def _mask_value(value: str, visible_tail: int = 4) -> str:
    raw = str(value or "")
    if not raw:
        return ""
    if len(raw) <= visible_tail:
        return "*" * len(raw)
    return f"{'*' * (len(raw) - visible_tail)}{raw[-visible_tail:]}"


def _run_job(job_id: str, day_value: str | None, league: str, pending_only: bool = False) -> None:
    with _lock:
        _jobs[job_id] = {
            "status": "running",
            "day": day_value or os.getenv("DAY"),
            "league": league,
            "mode": "pending_only" if pending_only else "full",
        }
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
                    "mode": "pending_only" if pending_only else "full",
                }
            else:
                _jobs[job_id] = {
                    "status": "ok",
                    "day": day_value or os.getenv("DAY"),
                    "league": league,
                    "mode": "pending_only" if pending_only else "full",
                }
        day = day_value or os.getenv("DAY")
        if day:
            tsv_path = _picks_path(league, day)
            if os.path.exists(tsv_path):
                tsv_text = open(tsv_path, "r", encoding="utf-8").read()
                if pending_only:
                    rows_saved = _db_put_picks_rows_pending_only(league, day, tsv_text)
                else:
                    rows_saved = _db_put_picks_rows(league, day, tsv_text)
                if rows_saved:
                    _send_telegram_picks(tsv_text, league, day, max_chars=3500, single_message=True)
    except Exception as exc:
        with _lock:
            _jobs[job_id] = {
                "status": "error",
                "error": str(exc),
                "day": day_value or os.getenv("DAY"),
                "league": league,
                "mode": "pending_only" if pending_only else "full",
            }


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
    defaults = {
        "epl": {"competition_code": "PL", "odds_sport": "soccer_epl"},
        "laliga": {"competition_code": "PD", "odds_sport": "soccer_spain_la_liga"},
        "ligamx": {"competition_code": "LMX", "odds_sport": "soccer_mexico_ligamx"},
        "seriea": {"competition_code": "SA", "odds_sport": "soccer_italy_serie_a"},
        "bundesliga": {"competition_code": "BL1", "odds_sport": "soccer_germany_bundesliga"},
        "ligue1": {"competition_code": "FL1", "odds_sport": "soccer_france_ligue_1"},
        "championship": {"competition_code": "ELC", "odds_sport": "soccer_efl_champ"},
        "primeiraliga": {"competition_code": "PPL", "odds_sport": "soccer_portugal_primeira_liga"},
        "eredivisie": {"competition_code": "DED", "odds_sport": "soccer_netherlands_eredivisie"},
        "mls": {"competition_code": "MLS", "odds_sport": "soccer_usa_mls"},
        "segundadivision": {"competition_code": "SD", "odds_sport": "soccer_spain_segunda_division"},
        "championsleague": {"competition_code": "CL", "odds_sport": "soccer_uefa_champs_league"},
        "euro": {"competition_code": "EC", "odds_sport": "soccer_uefa_euro"},
        "worldcup": {"competition_code": "WC", "odds_sport": "soccer_fifa_world_cup"},
        "facup": {"competition_code": "FAC", "odds_sport": "soccer_fa_cup"},
    }
    league_defaults = defaults.get(league, {})
    comp = os.getenv(f"{env_prefix}_COMPETITION_CODE") or league_defaults.get("competition_code")
    odds = os.getenv(f"{env_prefix}_ODDS_SPORT") or league_defaults.get("odds_sport")
    if not comp:
        raise ValueError(f"Missing competition code for league '{league}'. Set {env_prefix}_COMPETITION_CODE.")
    if not odds:
        raise ValueError(f"Missing odds sport key for league '{league}'. Set {env_prefix}_ODDS_SPORT.")
    os.environ["LEAGUE"] = league
    os.environ["COMPETITION_CODE"] = comp
    os.environ["ODDS_SPORT"] = odds


def list_soccer_leagues() -> list[str]:
    defaults = {
        "epl",
        "laliga",
        "ligamx",
        "seriea",
        "bundesliga",
        "ligue1",
        "championship",
        "primeiraliga",
        "eredivisie",
        "mls",
        "segundadivision",
        "championsleague",
        "euro",
        "worldcup",
        "facup",
    }
    return sorted(defaults)


def _picks_path(league: str, day: str) -> str:
    return os.path.join("out", league, f"picks_{day}.tsv")


def _float_env(name: str, default: str) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return float(default)

PICKS_ODDS_MIN = _float_env("PICKS_ODDS_MIN", "1.30")
PICKS_EV_MIN = _float_env("PICKS_EV_MIN", "0.0")


def _normalize_bet_decision(decision: object) -> str:
    raw = str(decision or "").strip().upper()
    return "BET" if raw.startswith("BET") else "NO_BET"


def _db_url() -> str | None:
    return os.getenv("DATABASE_URL") or os.getenv("SUPABASE_DB_URL")


@contextmanager
def _db_conn():
    db_url = _db_url()
    if not db_url:
        yield None
        return
    try:
        conn = psycopg2.connect(db_url, connect_timeout=5)
    except Exception as exc:
        print(f"[db] connect failed: {exc}")
        yield None
        return
    try:
        yield conn
    finally:
        conn.close()


def _db_has_column(conn, table: str, column: str) -> bool:
    key = (table, column)
    cached = _DB_COLUMNS_CACHE.get(key)
    if cached is not None:
        return cached
    with conn.cursor() as cur:
        cur.execute(
            """
            select 1
            from information_schema.columns
            where table_schema = 'public'
              and table_name = %s
              and column_name = %s
            """,
            (table, column),
        )
        exists = cur.fetchone() is not None
    _DB_COLUMNS_CACHE[key] = exists
    return exists


def _db_ensure_picks_status_column() -> bool:
    with _db_conn() as conn:
        if conn is None:
            return False
        with conn.cursor() as cur:
            cur.execute(
                """
                alter table picks_rows
                add column if not exists status smallint not null default 1
                """
            )
            conn.commit()
        _DB_COLUMNS_CACHE[("picks_rows", "status")] = True
    return True


def _db_ensure_picks_api_consensus_column() -> bool:
    with _db_conn() as conn:
        if conn is None:
            return False
        with conn.cursor() as cur:
            cur.execute(
                """
                alter table picks_rows
                add column if not exists api_consensus text
                """
            )
            conn.commit()
        _DB_COLUMNS_CACHE[("picks_rows", "api_consensus")] = True
    return True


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


def _db_get_fixture_by_match_id(league: str, match_id: int) -> dict | None:
    with _db_conn() as conn:
        if conn is None:
            return None
        with conn.cursor() as cur:
            cur.execute(
                """
                select match_id, kickoff_utc, home, away, status, matchday
                from fixtures_calendar
                where league = %s and match_id = %s
                limit 1
                """,
                (league, match_id),
            )
            row = cur.fetchone()
    if not row:
        return None
    match_id_val, kickoff_utc, home, away, status, matchday = row
    return {
        "match_id": match_id_val,
        "kickoff_utc": kickoff_utc,
        "home": home,
        "away": away,
        "status": status,
        "matchday": matchday,
    }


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


def _db_upsert_calendar(league: str, fixtures: list[dict]) -> int:
    if not fixtures:
        return 0
    with _db_conn() as conn:
        if conn is None:
            return 0
        with conn.cursor() as cur:
            values = [
                (
                    league,
                    fx.get("match_id"),
                    fx.get("kickoff_utc"),
                    fx.get("home"),
                    fx.get("away"),
                    fx.get("status"),
                    fx.get("matchday"),
                )
                for fx in fixtures
            ]
            cur.executemany(
                """
                insert into fixtures_calendar
                (league, match_id, kickoff_utc, home, away, status, matchday)
                values (%s, %s, %s, %s, %s, %s, %s)
                on conflict (league, match_id)
                do update set
                  kickoff_utc = excluded.kickoff_utc,
                  home = excluded.home,
                  away = excluded.away,
                  status = excluded.status,
                  matchday = excluded.matchday,
                  updated_at = now()
                """,
                values,
            )
            conn.commit()
    return len(fixtures)


def _parse_picks_rows(tsv_text: str):
    lines = [ln.rstrip("\n") for ln in tsv_text.splitlines() if ln.strip()]
    if not lines:
        return []
    headers = lines[0].split("\t")
    rows = []
    base_fields = {
        "run_id",
        "created_at_utc",
        "kickoff_utc",
        "home",
        "away",
        "match",
        "match_id",
        "pick_market",
        "market",
        "pick",
        "line",
        "odds",
        "book",
        "books_count",
        "lambda_home",
        "lambda_away",
        "p_home",
        "p_draw",
        "p_away",
        "p_hat",
        "p_implied",
        "edge",
        "ev",
        "hh_games",
        "aa_games",
        "decision",
        "flags",
        "result",
        "result",
        "bet",
        "api_consensus",
    }
    for line in lines[1:]:
        parts = line.split("\t")
        row = {headers[i]: parts[i] if i < len(parts) else "" for i in range(len(headers))}
        match = row.get("match", "")
        home = row.get("home") or ""
        away = row.get("away") or ""
        if (not home or not away) and " vs " in match:
            home, away = match.split(" vs ", 1)
        if not home or not away:
            home, away = match, ""

        def to_float(val: str):
            return float(val) if val else None
        def to_int(val: str):
            return int(float(val)) if val else None

        def to_int_or_str(val: str):
            if val is None or val == "":
                return None
            try:
                return int(float(val))
            except Exception:
                return None

        def to_extra(val: str):
            if val is None or val == "":
                return None
            try:
                return float(val)
            except Exception:
                return val

        extra_json = {}
        for key, val in row.items():
            if key in base_fields:
                continue
            parsed = to_extra(val)
            if parsed is None:
                continue
            extra_json[key] = parsed
        if not extra_json:
            extra_json = None

        raw_decision = (row.get("decision") or "").strip().upper()
        decision = _normalize_bet_decision(raw_decision)
        flags_raw = row.get("flags") or ""
        flag_list = [f.strip().upper() for f in flags_raw.split(",") if f.strip()]
        is_primary = "PRIMARY" in flag_list
        line_val = row.get("line") or ""
        market = row.get("pick_market") or row.get("market") or "NO_PICK"
        if not line_val and str(market).upper() in ("ML", "BTTS"):
            line_val = "0"
        pick = row.get("pick") or "NO_PICK"
        odds_val = to_float(row.get("odds", ""))
        ev_val = to_float(row.get("ev", ""))
        eligible_for_filters = (
            odds_val is not None
            and ev_val is not None
            and odds_val >= PICKS_ODDS_MIN
            and ev_val >= PICKS_EV_MIN
        )
        bet_col = (row.get("bet") or "").strip()
        if bet_col:
            try:
                bet_flag = int(bet_col)
            except ValueError:
                bet_flag = 0
        else:
            if eligible_for_filters:
                bet_flag = 1 if is_primary else 2
            else:
                bet_flag = 3
        if raw_decision.startswith("LEAN"):
            bet_flag = 2
        rows.append(
            {
                "run_id": row.get("run_id") or None,
                "created_at_utc": row.get("created_at_utc") or None,
                "kickoff_utc": row.get("kickoff_utc") or None,
                "match_id": to_int_or_str(row.get("match_id", "")),
                "home": home,
                "away": away,
                "market": market,
                "pick": pick,
                "line": float(line_val) if line_val else None,
                "odds": odds_val,
                "book": row.get("book") or None,
                "books_count": to_int(row.get("books_count", "")),
                "lambda_home": to_float(row.get("lambda_home", "")),
                "lambda_away": to_float(row.get("lambda_away", "")),
                "p_home": to_float(row.get("p_home", "")),
                "p_draw": to_float(row.get("p_draw", "")),
                "p_away": to_float(row.get("p_away", "")),
                "p_hat": to_float(row.get("p_hat", "")),
                "p_implied": to_float(row.get("p_implied", "")),
                "edge": to_float(row.get("edge", "")),
                "ev": ev_val,
                "hh_games": to_int(row.get("hh_games", "")),
                "aa_games": to_int(row.get("aa_games", "")),
                "decision": row.get("decision") or None,
                "flags": row.get("flags") or None,
                "result": row.get("result") or None,
                "bet": bet_flag,
                "api_consensus": row.get("api_consensus") or None,
                "extra_json": extra_json,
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
        _log_event(
            "telegram/sendMessage",
            "skipped: missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID",
        )
        return False
    token, chat_id = config
    masked_chat = _mask_value(chat_id, visible_tail=4)
    _log_event(
        "telegram/sendMessage",
        f"attempt chat_id={masked_chat} text_chars={len(text or '')}",
    )
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = {"chat_id": chat_id, "text": text}
        resp = requests.post(url, json=payload, timeout=10)
        resp.raise_for_status()
        _log_event(
            "telegram/sendMessage",
            f"success status_code={resp.status_code}",
        )
        return True
    except Exception as exc:
        status_code = getattr(locals().get("resp"), "status_code", "n/a")
        body_preview = ""
        if "resp" in locals():
            body_preview = (resp.text or "").strip().replace("\n", " ")[:200]
        _log_event(
            "telegram/sendMessage",
            f"failed status_code={status_code} error={exc} body={body_preview!r}",
        )
        return False


def _telegram_chunk_lines(lines: list[str], max_chars: int = 3500) -> list[str]:
    chunks: list[str] = []
    buf: list[str] = []
    size = 0
    for line in lines:
        line_len = len(line) + (1 if buf else 0)
        if size + line_len > max_chars and buf:
            chunks.append("\n".join(buf))
            buf = [line]
            size = len(line)
            continue
        buf.append(line)
        size += line_len
    if buf:
        chunks.append("\n".join(buf))
    return chunks


def _format_day_es(day: str) -> str:
    parts = (day or "").split("-")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        return day
    yyyy, mm, dd = parts
    meses = {
        "01": "Ene", "02": "Feb", "03": "Mar", "04": "Abr",
        "05": "May", "06": "Jun", "07": "Jul", "08": "Ago",
        "09": "Sep", "10": "Oct", "11": "Nov", "12": "Dic",
    }
    return f"{dd} {meses.get(mm, mm)} {yyyy}"


def _format_kickoff_local(kickoff: str, offset_hours: int = -6) -> str:
    if not kickoff:
        return ""
    try:
        s = str(kickoff)
        if s.endswith("Z"):
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        else:
            dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        local_dt = dt.astimezone(timezone(timedelta(hours=offset_hours)))
        return local_dt.strftime("%H:%M")
    except Exception:
        return ""


def _send_telegram_picks(
    tsv_text: str,
    league: str,
    day: str,
    max_chars: int = 3500,
    single_message: bool = False,
) -> int:
    _log_event(
        "telegram/picks",
        (
            f"start league={league} day={day} single_message={single_message} "
            f"max_chars={max_chars} tsv_chars={len(tsv_text or '')}"
        ),
    )
    lines = [ln.rstrip("\n") for ln in tsv_text.splitlines() if ln.strip()]
    if len(lines) < 2:
        _log_event("telegram/picks", f"skip: insufficient_lines={len(lines)}")
        return 0
    headers = lines[0].split("\t")
    rows = []
    for line in lines[1:]:
        parts = line.split("\t")
        rows.append({headers[i]: parts[i] if i < len(parts) else "" for i in range(len(headers))})
    _log_event(
        "telegram/picks",
        f"parsed rows={len(rows)} headers={len(headers)}",
    )

    matches: dict[str, dict] = {}
    skipped_non_bet = 0
    accepted_bet_rows = 0
    for row in rows:
        kickoff = row.get("kickoff_utc") or ""
        match = row.get("match", "")
        if not match:
            home = row.get("home", "")
            away = row.get("away", "")
            match = f"{home} vs {away}".strip()
        market = (row.get("pick_market") or row.get("market") or "").upper()
        pick = (row.get("pick") or "").upper()
        odds = row.get("odds") or ""
        line_val = row.get("line") or ""
        decision = _normalize_bet_decision(row.get("decision"))

        # FILTER: Only send BETs to Telegram
        if decision != "BET":
            skipped_non_bet += 1
            continue

        bet_label = "\U0001F7E2"
        accepted_bet_rows += 1

        entry = matches.setdefault(match, {"kickoff": kickoff, "lines": []})
        entry["lines"].append(
            {"market": market, "pick": pick, "line": line_val, "odds": odds, "bet_label": bet_label}
        )
    
    # Filter matches with no bets
    matches = {m: data for m, data in matches.items() if data["lines"]}
    _log_event(
        "telegram/picks",
        (
            f"filter decision_bet_rows={accepted_bet_rows} "
            f"skipped_non_bet={skipped_non_bet} matches_with_bets={len(matches)}"
        ),
    )

    if not matches:
        _log_event("telegram/picks", "skip: no matches with BET rows")
        return 0
    league_labels = {
        "ligamx": "Liga MX",
        "epl": "EPL",
        "laliga": "La Liga",
        "seriea": "Serie A",
        "bundesliga": "Bundesliga",
        "ligue1": "Ligue 1",
        "primeiraliga": "Primeira Liga",
        "eredivisie": "Eredivisie",
        "mls": "MLS",
        "segundadivision": "Segunda Division",
        "facup": "FA Cup",
        "nfl": "NFL",
        "nba": "NBA",
    }
    league_title = league_labels.get(league.lower(), league.upper())
    header = f"📅 {league_title} — {_format_day_es(day)}"
    league_key = league.lower()
    match_icon = "⚽"
    if league_key == "nfl":
        match_icon = "🏈"
    elif league_key == "nba":
        match_icon = "🏀"

    def sort_key(item: tuple[str, dict]) -> tuple:
        kickoff = item[1].get("kickoff") or ""
        return (kickoff, item[0])

    body_lines: list[str] = [header, ""]
    for match, info in sorted(matches.items(), key=sort_key):
        local_time = _format_kickoff_local(info.get("kickoff") or "")
        time_suffix = f" - {local_time}" if local_time else ""
        body_lines.append(f"{match_icon} {match}{time_suffix}")
        lines_by_market = {ln["market"]: ln for ln in info["lines"]}
        market_order = ["ML", "OU", "BTTS"]
        if league.lower() == "nfl":
            market_order = ["ML", "SPREAD", "TOTAL"]
        elif league.lower() == "nba":
            market_order = ["ML", "SPREAD", "TOTAL"]

        for market in market_order:
            ln = lines_by_market.get(market)
            if not ln:
                continue
            odds = ln["odds"] or "-"
            pick = ln.get("pick") or "-"
            line_val = ln.get("line") or ""
            if market in ("OU", "TOTAL", "SPREAD") and line_val:
                body_lines.append(f"• {market:<4} {pick} {line_val} {odds} {ln['bet_label']}")
            else:
                body_lines.append(f"• {market:<4} {pick} {odds} {ln['bet_label']}")
        body_lines.append("")

    if body_lines and body_lines[-1] == "":
        body_lines.pop()
    _log_event(
        "telegram/picks",
        f"message_body lines={len(body_lines)} matches={len(matches)}",
    )

    if single_message:
        text = "\n".join(body_lines)
        original_len = len(text)
        truncated = False
        if len(text) > max_chars:
            text = text[: max_chars - 20].rstrip() + "\n...(truncado)"
            truncated = True
        sent_ok = _send_telegram_message(text)
        _log_event(
            "telegram/picks",
            (
                f"single_message sent={sent_ok} text_chars={len(text)} "
                f"original_chars={original_len} truncated={truncated}"
            ),
        )
        return 1 if sent_ok else 0

    chunks = _telegram_chunk_lines(body_lines, max_chars=max_chars)
    _log_event("telegram/picks", f"chunked total_chunks={len(chunks)}")
    sent = 0
    for i, chunk in enumerate(chunks):
        chunk_sent = _send_telegram_message(chunk)
        _log_event(
            "telegram/picks",
            f"chunk index={i + 1}/{len(chunks)} chars={len(chunk)} sent={chunk_sent}",
        )
        if chunk_sent:
            sent += 1
    _log_event("telegram/picks", f"done sent_chunks={sent}/{len(chunks)}")
    return sent


def _db_put_picks_rows(league: str, day: str, tsv_text: str) -> int:
    rows = _parse_picks_rows(tsv_text)
    if not rows:
        return 0
    with _db_conn() as conn:
        if conn is None:
            return 0
        with conn.cursor() as cur:
            has_extra_json = _db_has_column(conn, "picks_rows", "extra_json")
            has_status = _db_has_column(conn, "picks_rows", "status")
            has_api_consensus = _db_has_column(conn, "picks_rows", "api_consensus")
            
            # If columns missing, try to create them on the fly (optional self-healing)
            if not has_api_consensus:
                _db_ensure_picks_api_consensus_column()
                has_api_consensus = True
            
            cur.execute(
                """
                delete from picks_rows
                where league = %s
                  and day = %s
                """,
                (league, day),
            )
            values = []
            for r in rows:
                extra_value = None
                if has_extra_json and r.get("extra_json") is not None:
                    extra_value = Json(r.get("extra_json"))
                base = (
                    league,
                    day,
                    r["match_id"],
                    r["run_id"],
                    r["created_at_utc"],
                    r["kickoff_utc"],
                    r["home"],
                    r["away"],
                    r["market"],
                    r["pick"],
                    r["line"],
                    r["odds"],
                    r["book"],
                    r["books_count"],
                    r["lambda_home"],
                    r["lambda_away"],
                    r["p_home"],
                    r["p_draw"],
                    r["p_away"],
                    r["p_hat"],
                    r["p_implied"],
                    r["edge"],
                    r["ev"],
                    r["hh_games"],
                    r["aa_games"],
                    r["decision"],
                    r["flags"],
                    r["result"],
                    r["bet"],
                )
                if has_status:
                    values.append(base + (1, extra_value) if has_extra_json else base + (1,))
                else:
                    values.append(base + (extra_value,) if has_extra_json else base)

            # Build query dynamically to handle optional columns
            cols = [
                "league", "day", "match_id", "run_id", "created_at_utc", "kickoff_utc", 
                "home", "away", "market", "pick", "line", "odds", "book", "books_count", 
                "lambda_home", "lambda_away", "p_home", "p_draw", "p_away", "p_hat", 
                "p_implied", "edge", "ev", "hh_games", "aa_games", "decision", "flags", 
                "result", "bet"
            ]
            
            # Use placeholders for values
            
            # Mapping of optional flags to column names and default values if needed
            # But here values are already constructed in `values` list tuples
            # We need to construct the SQL that matches the tuple structure in `values`
            
            # Use a simpler approach: Reconstruct values list to match exactly the columns we have
            
            # Let's reset values and build them strictly based on available columns
            values = []
            for r in rows:
                extra_value = None
                if has_extra_json and r.get("extra_json") is not None:
                    extra_value = Json(r.get("extra_json"))
                    
                row_vals = [
                    league, day, r["match_id"], r["run_id"], r["created_at_utc"], r["kickoff_utc"],
                    r["home"], r["away"], r["market"], r["pick"], r["line"], r["odds"], r["book"],
                    r["books_count"], r["lambda_home"], r["lambda_away"], r["p_home"], r["p_draw"],
                    r["p_away"], r["p_hat"], r["p_implied"], r["edge"], r["ev"], r["hh_games"],
                    r["aa_games"], r["decision"], r["flags"], r["result"], r["bet"]
                ]
                
                if has_status:
                    row_vals.append(1)
                if has_api_consensus:
                    row_vals.append(r.get("api_consensus"))
                if has_extra_json:
                    row_vals.append(extra_value)
                
                values.append(tuple(row_vals))

            # Now build the SQL columns list
            sql_cols = list(cols)
            if has_status:
                sql_cols.append("status")
            if has_api_consensus:
                sql_cols.append("api_consensus")
            if has_extra_json:
                sql_cols.append("extra_json")
                
            cols_str = ", ".join(sql_cols)
            phs_str = ", ".join(["%s"] * len(sql_cols))
            
            # UPDATE clause
            # Exclude conflict keys: league, day, kickoff_utc, market, pick, line
            conflict_keys = {"league", "day", "kickoff_utc", "home", "away", "market", "pick", "line"}
            update_assignments = []
            for c in sql_cols:
                if c not in conflict_keys:
                    update_assignments.append(f"{c} = excluded.{c}")
            update_assignments.append("created_at = now()")
            set_clause = ", ".join(update_assignments)
            
            if values:
                cur.executemany(
                    f"""
                    insert into picks_rows ({cols_str})
                    values ({phs_str})
                    on conflict (league, day, kickoff_utc, home, away, market, pick, line)
                    do update set {set_clause}
                    """,
                    values
                )
            
            conn.commit()
    return len(rows)


def _db_put_picks_rows_pending_only(league: str, day: str, tsv_text: str) -> int:
    rows = _parse_picks_rows(tsv_text)
    if not rows:
        return 0

    def _match_key(kickoff_utc: object, home: str, away: str) -> str:
        return f"{_kickoff_str(kickoff_utc)}|{_normalize_team(home)}|{_normalize_team(away)}"

    with _db_conn() as conn:
        if conn is None:
            return 0
        with conn.cursor() as cur:
            has_extra_json = _db_has_column(conn, "picks_rows", "extra_json")
            has_status = _db_has_column(conn, "picks_rows", "status")
            has_api_consensus = _db_has_column(conn, "picks_rows", "api_consensus")

            if not has_api_consensus:
                _db_ensure_picks_api_consensus_column()
                has_api_consensus = True

            cur.execute(
                """
                select distinct kickoff_utc, home, away
                from picks_rows
                where league = %s
                  and day = %s
                  and coalesce(result, '') <> ''{status_filter}
                """.format(status_filter=" and status = 1" if has_status else ""),
                (league, day),
            )
            scored_rows = cur.fetchall() or []
            scored_match_keys = set()
            scored_pair_keys = set()
            for kickoff_utc, home, away in scored_rows:
                nh = _normalize_team(home or "")
                na = _normalize_team(away or "")
                scored_match_keys.add(_match_key(kickoff_utc, home or "", away or ""))
                scored_pair_keys.add(f"{nh}|{na}")

            pending_rows = []
            for r in rows:
                home = r.get("home") or ""
                away = r.get("away") or ""
                pair_key = f"{_normalize_team(home)}|{_normalize_team(away)}"
                full_key = _match_key(r.get("kickoff_utc"), home, away)
                if full_key in scored_match_keys or pair_key in scored_pair_keys:
                    continue
                pending_rows.append(r)

            if has_status:
                cur.execute(
                    """
                    delete from picks_rows
                    where league = %s
                      and day = %s
                      and status = 1
                      and (result is null or result = '')
                    """,
                    (league, day),
                )
            else:
                cur.execute(
                    """
                    delete from picks_rows
                    where league = %s
                      and day = %s
                      and (result is null or result = '')
                    """,
                    (league, day),
                )

            if not pending_rows:
                conn.commit()
                return 0

            cols = [
                "league", "day", "match_id", "run_id", "created_at_utc", "kickoff_utc",
                "home", "away", "market", "pick", "line", "odds", "book", "books_count",
                "lambda_home", "lambda_away", "p_home", "p_draw", "p_away", "p_hat",
                "p_implied", "edge", "ev", "hh_games", "aa_games", "decision", "flags",
                "result", "bet"
            ]

            values = []
            for r in pending_rows:
                extra_value = None
                if has_extra_json and r.get("extra_json") is not None:
                    extra_value = Json(r.get("extra_json"))

                row_vals = [
                    league, day, r["match_id"], r["run_id"], r["created_at_utc"], r["kickoff_utc"],
                    r["home"], r["away"], r["market"], r["pick"], r["line"], r["odds"], r["book"],
                    r["books_count"], r["lambda_home"], r["lambda_away"], r["p_home"], r["p_draw"],
                    r["p_away"], r["p_hat"], r["p_implied"], r["edge"], r["ev"], r["hh_games"],
                    r["aa_games"], r["decision"], r["flags"], r["result"], r["bet"]
                ]

                if has_status:
                    row_vals.append(1)
                if has_api_consensus:
                    row_vals.append(r.get("api_consensus"))
                if has_extra_json:
                    row_vals.append(extra_value)

                values.append(tuple(row_vals))

            sql_cols = list(cols)
            if has_status:
                sql_cols.append("status")
            if has_api_consensus:
                sql_cols.append("api_consensus")
            if has_extra_json:
                sql_cols.append("extra_json")

            cols_str = ", ".join(sql_cols)
            phs_str = ", ".join(["%s"] * len(sql_cols))
            conflict_keys = {"league", "day", "kickoff_utc", "home", "away", "market", "pick", "line"}
            update_assignments = []
            for c in sql_cols:
                if c not in conflict_keys:
                    update_assignments.append(f"{c} = excluded.{c}")
            update_assignments.append("created_at = now()")
            set_clause = ", ".join(update_assignments)

            cur.executemany(
                f"""
                insert into picks_rows ({cols_str})
                values ({phs_str})
                on conflict (league, day, kickoff_utc, home, away, market, pick, line)
                do update set {set_clause}
                """,
                values
            )

            conn.commit()
    return len(pending_rows)


def _db_put_picks_rows_match(league: str, day: str, tsv_text: str, match_id: int) -> int:
    rows = _parse_picks_rows(tsv_text)
    if not rows:
        return 0
    match_id_str = str(match_id)
    rows = [r for r in rows if str(r.get("match_id") or "") == match_id_str]
    if not rows:
        return 0
    with _db_conn() as conn:
        if conn is None:
            return 0
        with conn.cursor() as cur:
            has_extra_json = _db_has_column(conn, "picks_rows", "extra_json")
            has_status = _db_has_column(conn, "picks_rows", "status")
            cur.execute(
                """
                delete from picks_rows
                where league = %s
                  and day = %s
                  and match_id = %s
                """,
                (league, day, match_id),
            )


            # --- DYNAMIC SQL CONSTRUCTION (Same as _db_put_picks_rows) ---
            cols = [
                "league", "day", "match_id", "run_id", "created_at_utc", "kickoff_utc", 
                "home", "away", "market", "pick", "line", "odds", "book", "books_count", 
                "lambda_home", "lambda_away", "p_home", "p_draw", "p_away", "p_hat", 
                "p_implied", "edge", "ev", "hh_games", "aa_games", "decision", "flags", 
                "result", "bet"
            ]
            
            has_api_consensus = _db_has_column(conn, "picks_rows", "api_consensus")
            
            # Reconstruct values strictly based on available columns
            values = []
            for r in rows:
                extra_value = None
                if has_extra_json and r.get("extra_json") is not None:
                    extra_value = Json(r.get("extra_json"))
                    
                row_vals = [
                    league, day, r["match_id"], r["run_id"], r["created_at_utc"], r["kickoff_utc"],
                    r["home"], r["away"], r["market"], r["pick"], r["line"], r["odds"], r["book"],
                    r["books_count"], r["lambda_home"], r["lambda_away"], r["p_home"], r["p_draw"],
                    r["p_away"], r["p_hat"], r["p_implied"], r["edge"], r["ev"], r["hh_games"],
                    r["aa_games"], r["decision"], r["flags"], r["result"], r["bet"]
                ]
                
                if has_status:
                    row_vals.append(1)
                if has_api_consensus:
                    row_vals.append(r.get("api_consensus"))
                if has_extra_json:
                    row_vals.append(extra_value)
                
                values.append(tuple(row_vals))

            # Now build the SQL columns list
            sql_cols = list(cols)
            if has_status:
                sql_cols.append("status")
            if has_api_consensus:
                sql_cols.append("api_consensus")
            if has_extra_json:
                sql_cols.append("extra_json")
                
            cols_str = ", ".join(sql_cols)
            phs_str = ", ".join(["%s"] * len(sql_cols))
            
            # UPDATE clause
            conflict_keys = {"league", "day", "kickoff_utc", "home", "away", "market", "pick", "line"}
            update_assignments = []
            for c in sql_cols:
                if c not in conflict_keys:
                    update_assignments.append(f"{c} = excluded.{c}")
            update_assignments.append("created_at = now()")
            set_clause = ", ".join(update_assignments)
            
            if values:
                cur.executemany(
                    f"""
                    insert into picks_rows ({cols_str})
                    values ({phs_str})
                    on conflict (league, day, kickoff_utc, home, away, market, pick, line)
                    do update set {set_clause}
                    """,
                    values
                )
            # -------------------------------------------------------------
            
            conn.commit()
    return len(rows)


def _db_update_pick_result(
    league: str,
    day: str,
    kickoff_utc: str | None,
    market: str,
    pick: str,
    line: float | None,
    result: str | None,
    home: str,
    away: str,
) -> int:
    if market and market.upper() == "ML" and line in (None, ""):
        line = 0.0
    with _db_conn() as conn:
        if conn is None:
            return 0
        with conn.cursor() as cur:
            cur.execute(
                """
                update picks_rows
                set result = %s
                where league = %s
                  and day = %s
                  and kickoff_utc = %s
                  and home = %s
                  and away = %s
                  and market = %s
                  and pick = %s
                  and line is not distinct from %s
                returning id
                """,
                (
                    result if result not in ("", None) else None,
                    league,
                    day,
                    kickoff_utc,
                    home,
                    away,
                    market,
                    pick,
                    line,
                ),
            )
            row = cur.fetchone()
            conn.commit()
    return 1 if row else 0


def _db_update_pick_score(
    league: str,
    day: str,
    kickoff_utc: str | None,
    market: str,
    pick: str,
    line: float | None,
    home: str,
    away: str,
    home_score: int | None,
    away_score: int | None,
    result: str | None = None,
) -> int:
    with _db_conn() as conn:
        if conn is None:
            return 0
        with conn.cursor() as cur:
            cur.execute(
                """
                update picks_rows
                set result = coalesce(%s, result),
                    home_score = %s,
                    away_score = %s
                where league = %s
                  and day = %s
                  and kickoff_utc = %s
                  and home = %s
                  and away = %s
                  and market = %s
                  and pick = %s
                  and line is not distinct from %s
                returning id
                """,
                (
                    result if result not in ("", None) else None,
                    home_score,
                    away_score,
                    league,
                    day,
                    kickoff_utc,
                    home,
                    away,
                    market,
                    pick,
                    line,
                ),
            )
            row = cur.fetchone()
            conn.commit()
    return 1 if row else 0


def _db_get_picks_rows_raw(league: str, day: str) -> list:
    with _db_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            has_status = _db_has_column(conn, "picks_rows", "status")
            _sql = """
                    select kickoff_utc, home, away, match_id, market, pick, line, odds,
                           p_hat, ev, edge, decision, flags, book, books_count,
                           lambda_home, lambda_away, p_home, p_draw, p_away, p_implied,
                           hh_games, aa_games, run_id, api_consensus, bet_level,
                           result, bet, home_score, away_score
                    from picks_rows
                    where league = %s and day = %s{status_filter}
                    order by kickoff_utc asc, market asc
                    """.format(status_filter=" and status = 1" if has_status else "")
            cur.execute(_sql, (league, day))
            rows = cur.fetchall()
    items = []
    for (
        kickoff_utc, home, away, match_id, market, pick, line, odds,
        p_hat, ev, edge, decision, flags, book, books_count,
        lambda_home, lambda_away, p_home, p_draw, p_away, p_implied,
        hh_games, aa_games, run_id, api_consensus, bet_level,
        result, bet, home_score, away_score,
    ) in rows:
        items.append(
            {
                "kickoff_utc": kickoff_utc,
                "home": home or "",
                "away": away or "",
                "match_id": match_id,
                "market": market or "",
                "pick": pick or "",
                "line": line,
                "odds": odds,
                "p_hat": p_hat,
                "ev": ev,
                "edge": edge,
                "decision": _normalize_bet_decision(decision),
                "flags": flags or "",
                "book": book or "",
                "books_count": books_count,
                "lambda_home": lambda_home,
                "lambda_away": lambda_away,
                "p_home": p_home,
                "p_draw": p_draw,
                "p_away": p_away,
                "p_implied": p_implied,
                "hh_games": hh_games,
                "aa_games": aa_games,
                "run_id": run_id or "",
                "api_consensus": api_consensus,
                "bet_level": bet_level,
                "result": result or "",
                "bet": 0 if bet in (None, "") else int(bet),
                "home_score": home_score,
                "away_score": away_score,
            }
        )
    return items


def _parse_tsv(tsv_text: str):
    lines = [ln.rstrip("\n") for ln in tsv_text.splitlines() if ln.strip()]
    if not lines:
        return jsonify({"status": "empty", "items": []}), 200
    headers = lines[0].split("\t")
    items = []
    keep = {"kickoff_utc", "match_id", "match", "pick_market", "pick", "line", "p_hat", "ev"}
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
            has_status = _db_has_column(conn, "picks_rows", "status")
            _sql = """
                    select kickoff_utc, home, away, match_id, market, pick, line, odds,
                           p_hat, ev, edge, decision, flags, book, books_count,
                           lambda_home, lambda_away, p_home, p_draw, p_away, p_implied,
                           hh_games, aa_games, run_id, api_consensus, bet_level,
                           result, bet, home_score, away_score
                    from picks_rows
                    where league = %s and day = %s{status_filter}
                    order by kickoff_utc asc, market asc
                    """.format(status_filter=" and status = 1" if has_status else "")
            cur.execute(_sql, (league, day))
            rows = cur.fetchall()
    items = []
    for (
        kickoff_utc, home, away, match_id, market, pick, line, odds,
        p_hat, ev, edge, decision, flags, book, books_count,
        lambda_home, lambda_away, p_home, p_draw, p_away, p_implied,
        hh_games, aa_games, run_id, api_consensus, bet_level,
        result, bet, home_score, away_score,
    ) in rows:
        if hasattr(kickoff_utc, "astimezone"):
            ko = kickoff_utc.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        else:
            ko = str(kickoff_utc)
        score = ""
        if home_score is not None and away_score is not None:
            score = f"{home_score}-{away_score}"
        line_str = "" if line is None else str(line)
        if str(market or "").upper() in ("ML", "BTTS"):
            line_str = ""
        items.append(
            {
                "kickoff_utc": ko,
                "match_id": match_id,
                "match": f"{home} vs {away}",
                "home": home,
                "away": away,
                "pick_market": market,
                "pick": pick,
                "line": line_str,
                "odds": "" if odds is None else str(odds),
                "p_hat": "" if p_hat is None else str(p_hat),
                "ev": "" if ev is None else str(ev),
                "value": "" if edge is None else str(edge),
                "edge": "" if edge is None else str(edge),
                "decision": _normalize_bet_decision(decision),
                "flags": flags or "",
                "book": book or "",
                "books_count": books_count,
                "lambda_home": lambda_home,
                "lambda_away": lambda_away,
                "p_home": p_home,
                "p_draw": p_draw,
                "p_away": p_away,
                "p_implied": p_implied,
                "hh_games": hh_games,
                "aa_games": aa_games,
                "run_id": run_id or "",
                "api_consensus": api_consensus,
                "bet_level": bet_level,
                "result": result or "",
                "bet": 0 if bet in (None, "") else int(bet),
                "score_home": "" if home_score is None else str(home_score),
                "score_away": "" if away_score is None else str(away_score),
                "score": score,
            }
        )
    return items


def _db_has_picks_rows(league: str, day: str, match_id: int | None = None) -> bool:
    with _db_conn() as conn:
        if conn is None:
            return False
        with conn.cursor() as cur:
            has_status = _db_has_column(conn, "picks_rows", "status")
            if match_id is None:
                if has_status:
                    cur.execute(
                        """
                        select 1
                        from picks_rows
                        where league = %s and day = %s and status = 1
                        limit 1
                        """,
                        (league, day),
                    )
                else:
                    cur.execute(
                        """
                        select 1
                        from picks_rows
                        where league = %s and day = %s
                        limit 1
                        """,
                        (league, day),
                    )
            else:
                if has_status:
                    cur.execute(
                        """
                        select 1
                        from picks_rows
                        where league = %s and day = %s and match_id = %s and status = 1
                        limit 1
                        """,
                        (league, day, match_id),
                    )
                else:
                    cur.execute(
                        """
                        select 1
                        from picks_rows
                        where league = %s and day = %s and match_id = %s
                        limit 1
                        """,
                        (league, day, match_id),
                    )
            row = cur.fetchone()
    return bool(row)


def _db_get_all_picks_rows(day: str) -> list:
    with _db_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            has_status = _db_has_column(conn, "picks_rows", "status")
            _sql = """
                    select league, day, kickoff_utc, home, away, match_id, market, pick, line, odds,
                           p_hat, ev, edge, decision, flags, book, books_count,
                           lambda_home, lambda_away, p_home, p_draw, p_away, p_implied,
                           hh_games, aa_games, run_id, api_consensus, bet_level,
                           result, bet, home_score, away_score
                    from picks_rows
                    where day = %s{status_filter}
                    order by day desc, kickoff_utc desc, league asc, market asc
                    """.format(status_filter=" and status = 1" if has_status else "")
            cur.execute(_sql, (day,))
            rows = cur.fetchall()
    items = []
    for (
        league, day, kickoff_utc, home, away, match_id, market, pick, line, odds,
        p_hat, ev, edge, decision, flags, book, books_count,
        lambda_home, lambda_away, p_home, p_draw, p_away, p_implied,
        hh_games, aa_games, run_id, api_consensus, bet_level,
        result, bet, home_score, away_score,
    ) in rows:
        if hasattr(kickoff_utc, "astimezone"):
            ko = kickoff_utc.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        else:
            ko = str(kickoff_utc)
        score = ""
        if home_score is not None and away_score is not None:
            score = f"{home_score}-{away_score}"
        items.append(
            {
                "league": league,
                "day": day,
                "kickoff_utc": ko,
                "match": f"{home} vs {away}",
                "home": home,
                "away": away,
                "match_id": match_id,
                "pick_market": market,
                "pick": pick,
                "line": "" if line is None else str(line),
                "odds": "" if odds is None else str(odds),
                "p_hat": "" if p_hat is None else str(p_hat),
                "ev": "" if ev is None else str(ev),
                "edge": "" if edge is None else str(edge),
                "decision": _normalize_bet_decision(decision),
                "flags": flags or "",
                "book": book or "",
                "books_count": books_count,
                "lambda_home": lambda_home,
                "lambda_away": lambda_away,
                "p_home": p_home,
                "p_draw": p_draw,
                "p_away": p_away,
                "p_implied": p_implied,
                "hh_games": hh_games,
                "aa_games": aa_games,
                "run_id": run_id or "",
                "api_consensus": api_consensus,
                "bet_level": bet_level,
                "result": result or "",
                "bet": 0 if bet in (None, "") else int(bet),
                "score_home": "" if home_score is None else str(home_score),
                "score_away": "" if away_score is None else str(away_score),
                "score": score,
            }
        )
    return items


def _db_get_all_picks_rows_by_month(month: str) -> list:
    """Return all picks for a given month. month must be YYYY-MM."""
    with _db_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            has_status = _db_has_column(conn, "picks_rows", "status")
            _sql = """
                    select league, day, kickoff_utc, home, away, match_id, market, pick, line, odds,
                           p_hat, ev, edge, decision, flags, book, books_count,
                           lambda_home, lambda_away, p_home, p_draw, p_away, p_implied,
                           hh_games, aa_games, run_id, api_consensus, bet_level,
                           result, bet, home_score, away_score
                    from picks_rows
                    where to_char(day::date, 'YYYY-MM') = %s{status_filter}
                    order by day desc, kickoff_utc desc, league asc, market asc
                    """.format(status_filter=" and status = 1" if has_status else "")
            cur.execute(_sql, (month,))
            rows = cur.fetchall()
    items = []
    for (
        league, day, kickoff_utc, home, away, match_id, market, pick, line, odds,
        p_hat, ev, edge, decision, flags, book, books_count,
        lambda_home, lambda_away, p_home, p_draw, p_away, p_implied,
        hh_games, aa_games, run_id, api_consensus, bet_level,
        result, bet, home_score, away_score,
    ) in rows:
        if hasattr(kickoff_utc, "astimezone"):
            ko = kickoff_utc.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        else:
            ko = str(kickoff_utc)
        score = ""
        if home_score is not None and away_score is not None:
            score = f"{home_score}-{away_score}"
        items.append(
            {
                "league": league,
                "day": day,
                "kickoff_utc": ko,
                "match": f"{home} vs {away}",
                "home": home,
                "away": away,
                "match_id": match_id,
                "pick_market": market,
                "pick": pick,
                "line": "" if line is None else str(line),
                "odds": "" if odds is None else str(odds),
                "p_hat": "" if p_hat is None else str(p_hat),
                "ev": "" if ev is None else str(ev),
                "edge": "" if edge is None else str(edge),
                "decision": _normalize_bet_decision(decision),
                "flags": flags or "",
                "book": book or "",
                "books_count": books_count,
                "lambda_home": lambda_home,
                "lambda_away": lambda_away,
                "p_home": p_home,
                "p_draw": p_draw,
                "p_away": p_away,
                "p_implied": p_implied,
                "hh_games": hh_games,
                "aa_games": aa_games,
                "run_id": run_id or "",
                "api_consensus": api_consensus,
                "bet_level": bet_level,
                "result": result or "",
                "bet": 0 if bet in (None, "") else int(bet),
                "score_home": "" if home_score is None else str(home_score),
                "score_away": "" if away_score is None else str(away_score),
                "score": score,
            }
        )
    return items


def _db_get_soccer_picks_rows(day: str) -> list:
    with _db_conn() as conn:
        if conn is None:
            return []
        with conn.cursor() as cur:
            has_status = _db_has_column(conn, "picks_rows", "status")
            _sql = """
                    select league, day, kickoff_utc, home, away, match_id, market, pick, line, odds,
                           p_hat, ev, edge, decision, flags, book, books_count,
                           lambda_home, lambda_away, p_home, p_draw, p_away, p_implied,
                           hh_games, aa_games, run_id, api_consensus, bet_level,
                           result, bet, home_score, away_score
                    from picks_rows
                    where day = %s{status_filter}
                      and league not in ('nba', 'nfl')
                    order by day desc, kickoff_utc desc, league asc, market asc
                    """.format(status_filter=" and status = 1" if has_status else "")
            cur.execute(_sql, (day,))
            rows = cur.fetchall()
    items = []
    for (
        league, day, kickoff_utc, home, away, match_id, market, pick, line, odds,
        p_hat, ev, edge, decision, flags, book, books_count,
        lambda_home, lambda_away, p_home, p_draw, p_away, p_implied,
        hh_games, aa_games, run_id, api_consensus, bet_level,
        result, bet, home_score, away_score,
    ) in rows:
        if hasattr(kickoff_utc, "astimezone"):
            ko = kickoff_utc.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        else:
            ko = str(kickoff_utc)
        score = ""
        if home_score is not None and away_score is not None:
            score = f"{home_score}-{away_score}"
        items.append(
            {
                "league": league,
                "day": day,
                "kickoff_utc": ko,
                "match": f"{home} vs {away}",
                "home": home,
                "away": away,
                "match_id": match_id,
                "pick_market": market,
                "pick": pick,
                "line": "" if line is None else str(line),
                "odds": "" if odds is None else str(odds),
                "p_hat": "" if p_hat is None else str(p_hat),
                "ev": "" if ev is None else str(ev),
                "edge": "" if edge is None else str(edge),
                "decision": _normalize_bet_decision(decision),
                "flags": flags or "",
                "book": book or "",
                "books_count": books_count,
                "lambda_home": lambda_home,
                "lambda_away": lambda_away,
                "p_home": p_home,
                "p_draw": p_draw,
                "p_away": p_away,
                "p_implied": p_implied,
                "hh_games": hh_games,
                "aa_games": aa_games,
                "run_id": run_id or "",
                "api_consensus": api_consensus,
                "bet_level": bet_level,
                "result": result or "",
                "bet": 0 if bet in (None, "") else int(bet),
                "score_home": "" if home_score is None else str(home_score),
                "score_away": "" if away_score is None else str(away_score),
                "score": score,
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


def _normalize_team(name: str) -> str:
    raw = unicodedata.normalize("NFKD", name or "")
    raw = raw.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "", raw.casefold())


def _date_from_kickoff(kickoff: object) -> str | None:
    if kickoff is None:
        return None
    if hasattr(kickoff, "date") and not isinstance(kickoff, str):
        try:
            return kickoff.date().isoformat()
        except Exception:
            pass
    raw = str(kickoff)
    if len(raw) >= 10 and raw[4] == "-" and raw[7] == "-":
        return raw[:10]
    return None


def _score_key(day: str, home: str, away: str) -> str:
    return f"{day}|{_normalize_team(home)}|{_normalize_team(away)}"


def _kickoff_str(val: object) -> str:
    if hasattr(val, "astimezone"):
        try:
            return val.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        except Exception:
            return str(val)
    return str(val)


def _safe_int(val: object) -> int | None:
    try:
        if val is None or val == "":
            return None
        return int(float(val))
    except Exception:
        return None


def _fetch_fixtures_soccer(league: str, day: str) -> list:
    api_key = os.getenv("API_FOOTBALL_KEY")
    if not api_key:
        raise ValueError("Falta API_FOOTBALL_KEY en .env")

    league_env_key = f"{league.upper()}_LEAGUE_ID"
    league_id = os.getenv(league_env_key)
    if not league_id and league == "ligamx":
        league_id = os.getenv("API_FOOTBALL_LEAGUE_ID") or os.getenv("LIGAMX_LEAGUE_ID")
    if not league_id:
        raise ValueError(f"Falta {league_env_key} en .env")

    base = os.getenv("API_FOOTBALL_BASE", "https://v3.football.api-sports.io").rstrip("/")
    season = (
        os.getenv(f"{league.upper()}_SEASON")
        or os.getenv("API_FOOTBALL_SEASON")
        or os.getenv("LIGAMX_SEASON")
        or str(date.fromisoformat(day).year)
    )
    timezone_param = os.getenv("API_FOOTBALL_TIMEZONE", "")

    headers = {"x-apisports-key": api_key}
    params = {"league": league_id, "season": season, "date": day}
    if timezone_param:
        params["timezone"] = timezone_param

    r = requests.get(f"{base}/fixtures", headers=headers, params=params, timeout=25)
    if r.status_code >= 400:
        raise ValueError(f"API-Football error {r.status_code}: {r.text[:800]}")
    payload = r.json()
    if payload.get("errors"):
        raise ValueError(f"API-Football error payload: {payload.get('errors')}")

    fixtures = []
    for item in payload.get("response", []):
        fx = item.get("fixture") or {}
        teams = item.get("teams") or {}
        goals = item.get("goals") or {}
        status = fx.get("status") or {}

        home = (teams.get("home") or {}).get("name") or ""
        away = (teams.get("away") or {}).get("name") or ""
        fixtures.append(
            {
                "fixture_id": fx.get("id"),
                "utc_kickoff": fx.get("date"),
                "home": home,
                "away": away,
                "status_short": status.get("short"),
                "status_long": status.get("long"),
                "goals": {
                    "home": _safe_int(goals.get("home")),
                    "away": _safe_int(goals.get("away")),
                },
            }
        )
    return fixtures


def _to_utc_iso(dt_str: str) -> str:
    dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00")).astimezone(timezone.utc)
    dt = dt + timedelta(hours=-6)
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _status_to_internal(short: str) -> str:
    short = (short or "").upper()
    if short in ("NS", "TBD"):
        return "SCHEDULED"
    if short in ("1H", "2H", "HT", "ET", "P", "BT", "LIVE"):
        return "TIMED"
    if short in ("FT", "AET", "PEN"):
        return "FINISHED"
    return short or "SCHEDULED"


def _fetch_calendar_apifootball(league: str, day: str | None, days_ahead: int) -> list:
    api_key = os.getenv("API_FOOTBALL_KEY")
    if not api_key:
        raise ValueError("Falta API_FOOTBALL_KEY en .env")

    league_env_key = f"{league.upper()}_LEAGUE_ID"
    league_id = os.getenv(league_env_key)
    if not league_id and league == "ligamx":
        league_id = os.getenv("API_FOOTBALL_LEAGUE_ID") or os.getenv("LIGAMX_LEAGUE_ID")
    if not league_id:
        raise ValueError(f"Falta {league_env_key} en .env")

    if day:
        base_day = date.fromisoformat(day)
    else:
        base_day = date.today()

    season = (
        os.getenv(f"{league.upper()}_SEASON")
        or os.getenv("API_FOOTBALL_SEASON")
        or os.getenv("LIGAMX_SEASON")
        or str(base_day.year)
    )
    timezone_param = os.getenv("API_FOOTBALL_TIMEZONE", "")
    base = os.getenv("API_FOOTBALL_BASE", "https://v3.football.api-sports.io").rstrip("/")

    date_from = base_day.isoformat()
    date_to = (base_day + timedelta(days=days_ahead)).isoformat()

    headers = {"x-apisports-key": api_key}
    params = {"league": league_id, "season": season, "from": date_from, "to": date_to}
    if timezone_param:
        params["timezone"] = timezone_param

    r = requests.get(f"{base}/fixtures", headers=headers, params=params, timeout=25)
    if r.status_code >= 400:
        raise ValueError(f"API-Football error {r.status_code}: {r.text[:800]}")
    payload = r.json()
    if payload.get("errors"):
        raise ValueError(f"API-Football error payload: {payload.get('errors')}")

    fixtures = []
    for item in payload.get("response", []):
        fx = item.get("fixture") or {}
        teams = item.get("teams") or {}
        league_obj = item.get("league") or {}
        status = fx.get("status") or {}

        kickoff = fx.get("date")
        home = (teams.get("home") or {}).get("name")
        away = (teams.get("away") or {}).get("name")
        match_id = fx.get("id")
        if not match_id or not kickoff or not home or not away:
            continue

        fixtures.append(
            {
                "match_id": match_id,
                "kickoff_utc": _to_utc_iso(kickoff),
                "status": _status_to_internal(status.get("short")),
                "matchday": league_obj.get("round"),
                "home": home,
                "away": away,
            }
        )
    return fixtures


def _fetch_calendar_nba(day: str | None, days_ahead: int) -> list:
    if day:
        base_day = date.fromisoformat(day)
    else:
        base_day = date.today()
    
    fixtures = []
    # Fetch each day in the range
    for i in range(days_ahead + 1):
        target_date = base_day + timedelta(days=i)
        target_str = target_date.isoformat()
        dates = target_str.replace("-", "")
        url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
        try:
            r = requests.get(url, params={"dates": dates}, timeout=15)
            if r.status_code >= 400:
                print(f"[nba_calendar] API error {r.status_code} for {target_str}")
                continue
            data = r.json()
            for ev in data.get("events") or []:
                match_id = ev.get("id")
                kickoff = ev.get("date")
                status_raw = (ev.get("status") or {}).get("type", {}).get("state", "").lower()
                status = "SCHEDULED"
                if status_raw in ("pre", "scheduled"):
                    status = "SCHEDULED"
                elif status_raw in ("in", "live"):
                    status = "TIMED"
                elif status_raw in ("post", "final"):
                    status = "FINISHED"

                competitions = ev.get("competitions") or []
                if not competitions:
                    continue
                comp = competitions[0]
                competitors = comp.get("competitors") or []
                home = next((c for c in competitors if c.get("homeAway") == "home"), {})
                away = next((c for c in competitors if c.get("homeAway") == "away"), {})
                home_team = (home.get("team") or {}).get("displayName") or ""
                away_team = (away.get("team") or {}).get("displayName") or ""
                
                if not match_id or not kickoff or not home_team or not away_team:
                    continue
                    
                fixtures.append({
                    "match_id": match_id,
                    "kickoff_utc": _to_utc_iso(kickoff),
                    "status": status,
                    "matchday": None, 
                    "home": home_team,
                    "away": away_team,
                })
        except Exception as exc:
            print(f"[nba_calendar] Error fetching {target_str}: {exc}")
            continue

    return fixtures


def fetch_calendar_and_store(league: str, day: str | None, days_ahead: int) -> tuple[list[dict], int]:
    soccer_leagues = {
        "epl",
        "laliga",
        "ligamx",
        "seriea",
        "ligue1",
        "bundesliga",
        "championship",
        "primeiraliga",
        "eredivisie",
        "mls",
        "segundadivision",
        "championsleague",
        "euro",
        "worldcup",
        "facup",
    }
    league = league.lower()
    if league == "nba":
        fixtures = _fetch_calendar_nba(day, days_ahead)
        saved = _db_upsert_calendar(league, fixtures)
        return fixtures, saved

    if league not in soccer_leagues:
        raise ValueError(f"Calendario no soportado para liga '{league}'")

    fixtures = _fetch_calendar_apifootball(league, day, days_ahead)
    saved = _db_upsert_calendar(league, fixtures)
    return fixtures, saved


def _fetch_scores_soccer(league: str, day: str) -> list:
    fixtures = _fetch_fixtures_soccer(league, day)
    scored = []
    for fx in fixtures:
        goals = fx.get("goals") or {}
        home_score = goals.get("home")
        away_score = goals.get("away")
        if home_score is None or away_score is None:
            continue
        scored.append(
            {
                "utc_kickoff": fx.get("utc_kickoff"),
                "home": fx.get("home", ""),
                "away": fx.get("away", ""),
                "home_score": home_score,
                "away_score": away_score,
            }
        )
    return scored


def _fetch_scores_nba(day: str) -> list:
    dates = day.replace("-", "")
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
    r = requests.get(url, params={"dates": dates}, timeout=30)
    if r.status_code >= 400:
        raise ValueError(f"Error ESPN scoreboard: {r.status_code} {r.text[:200]}")
    data = r.json()


    fixtures = []
    for ev in data.get("events") or []:
        comps = ev.get("competitions") or []
        if not comps:
            continue
        comp = comps[0]
        status = comp.get("status") or {}
        status_type = status.get("type") or {}
        completed = bool(status_type.get("completed", False))
        state = (status_type.get("state") or "").lower()
        if not completed or (state and state not in ("post", "final")):
            continue
        competitors = comp.get("competitors") or []
        home = next((c for c in competitors if c.get("homeAway") == "home"), {}) or {}
        away = next((c for c in competitors if c.get("homeAway") == "away"), {}) or {}
        # Prefer full names to match picks rows (e.g., "Oklahoma City Thunder" vs "Thunder").
        home_team = (home.get("team") or {}).get("displayName") or (home.get("team") or {}).get("shortDisplayName") or ""
        away_team = (away.get("team") or {}).get("displayName") or (away.get("team") or {}).get("shortDisplayName") or ""
        home_score = _safe_int(home.get("score"))
        away_score = _safe_int(away.get("score"))
        if home_score is None or away_score is None:
            continue
        fixtures.append(
            {
                "utc_kickoff": ev.get("date") or day,
                "home": home_team,
                "away": away_team,
                "home_score": home_score,
                "away_score": away_score,
                "completed": completed,
            }
        )
    return fixtures


def _fetch_scores_nfl(day: str) -> list:
    dates = day.replace("-", "")
    url = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
    r = requests.get(url, params={"dates": dates}, timeout=30)
    if r.status_code >= 400:
        raise ValueError(f"Error ESPN scoreboard: {r.status_code} {r.text[:200]}")
    data = r.json()

    fixtures = []
    for ev in data.get("events") or []:
        comps = ev.get("competitions") or []
        if not comps:
            continue
        comp = comps[0]
        competitors = comp.get("competitors") or []
        home = next((c for c in competitors if c.get("homeAway") == "home"), {}) or {}
        away = next((c for c in competitors if c.get("homeAway") == "away"), {}) or {}
        home_team = (home.get("team") or {}).get("displayName") or ""
        away_team = (away.get("team") or {}).get("displayName") or ""
        home_score = _safe_int(home.get("score"))
        away_score = _safe_int(away.get("score"))
        if home_score is None or away_score is None:
            continue
        fixtures.append(
            {
                "utc_kickoff": ev.get("date") or day,
                "home": home_team,
                "away": away_team,
                "home_score": home_score,
                "away_score": away_score,
                "completed": completed,
            }
        )
    return fixtures


def _fetch_scores(league: str, day: str) -> list:
    league = league.lower().strip()
    if league == "nba":
        return _fetch_scores_nba(day)
    if league == "nfl":
        return _fetch_scores_nfl(day)
    return _fetch_scores_soccer(league, day)


def fetch_goals(league: str, day: str) -> list:
    league = league.lower().strip()
    if league in ("nba", "nfl"):
        raise ValueError("goles solo aplica a futbol")
    return _fetch_fixtures_soccer(league, day)


def _grade_pick(market: str, pick: str, line: float | None, home: int, away: int) -> str | None:
    market_up = (market or "").upper()
    pick_up = (pick or "").upper()
    if market_up == "ML":
        if pick_up == "HOME":
            return "G" if home > away else "P"
        if pick_up == "AWAY":
            return "G" if away > home else "P"
        if pick_up == "DRAW":
            return "G" if home == away else "P"
        return None
    if market_up in ("OU", "TOTAL"):
        if line is None:
            return None
        total = home + away
        if total == line:
            return "N"
        if pick_up == "OVER":
            return "G" if total > line else "P"
        if pick_up == "UNDER":
            return "G" if total < line else "P"
        return None
    if market_up == "BTTS":
        both_scored = home > 0 and away > 0
        if pick_up in ("YES", "Y"):
            return "G" if both_scored else "P"
        if pick_up in ("NO", "N"):
            return "G" if not both_scored else "P"
        return None
    if market_up == "SPREAD":
        if line is None:
            return None
        if pick_up == "HOME":
            adj = home + float(line)
            if adj == away:
                return "N"
            return "G" if adj > away else "P"
        if pick_up == "AWAY":
            adj = away + float(line)
            if adj == home:
                return "N"
            return "G" if adj > home else "P"
        return None
    return None


def _split_match_label(match: str) -> tuple[str, str]:
    if " vs " in (match or ""):
        return match.split(" vs ", 1)
    return match or "", ""


def apply_score_for_match(
    league: str,
    day: str,
    home: str,
    away: str,
    kickoff_utc: str | None,
    home_score: int,
    away_score: int,
) -> tuple[dict, int]:
    if not day or not home or not away:
        return {"status": "error", "error": "Faltan campos requeridos"}, 400

    rows = _db_get_picks_rows_raw(league, day)
    if not rows:
        return {"status": "not_found", "error": "No hay picks para ese dia"}, 404

    home_key = _normalize_team(home)
    away_key = _normalize_team(away)
    matched = []
    for row in rows:
        if _normalize_team(row.get("home", "")) != home_key:
            continue
        if _normalize_team(row.get("away", "")) != away_key:
            continue
        if kickoff_utc:
            if _kickoff_str(row.get("kickoff_utc")) != kickoff_utc:
                continue
        matched.append(row)

    if not matched:
        return {"status": "not_found", "error": "No se encontro el partido"}, 404

    updated = 0
    graded = 0
    for row in matched:
        res = _grade_pick(row.get("market", ""), row.get("pick", ""), row.get("line"), home_score, away_score)
        if res is not None:
            graded += 1
        updated += _db_update_pick_score(
            league,
            day,
            row.get("kickoff_utc"),
            row.get("market"),
            row.get("pick"),
            row.get("line"),
            row.get("home", ""),
            row.get("away", ""),
            home_score,
            away_score,
            res,
        )

    items = _db_get_picks_rows(league, day)
    return (
        {
            "status": "ok",
            "league": league,
            "day": day,
            "updated": updated,
            "graded": graded,
            "items": items,
        },
        200,
    )


def sync_results(league: str, day: str) -> tuple[dict, int]:
    if not day:
        return {"status": "error", "error": "Falta day"}, 400

    try:
        fixtures = _fetch_scores(league, day)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}, 400

    match_by_team_only = league.lower().strip() == "nba"
    if match_by_team_only:
        score_key = lambda _day, home, away: f"{_normalize_team(home)}|{_normalize_team(away)}"
    else:
        score_key = lambda use_day, home, away: _score_key(use_day, home, away)

    score_map = {}
    for fx in fixtures:
        ko_day = _date_from_kickoff(fx.get("utc_kickoff")) or day
        key = score_key(ko_day, fx.get("home", ""), fx.get("away", ""))
        score_map[key] = fx

    rows = _db_get_picks_rows_raw(league, day)
    updated = 0
    graded = 0
    missing = 0

    for row in rows:
        ko_day = _date_from_kickoff(row.get("kickoff_utc")) or day
        key = score_key(ko_day, row.get("home", ""), row.get("away", ""))
        fx = score_map.get(key)
        if not fx:
            missing += 1
            continue
        if league.lower().strip() == "nba" and not fx.get("completed", True):
            missing += 1
            continue
        res = _grade_pick(row.get("market", ""), row.get("pick", ""), row.get("line"), fx["home_score"], fx["away_score"])
        if res is None:
            continue
        graded += 1
        updated += _db_update_pick_score(
            league,
            day,
            row.get("kickoff_utc"),
            row.get("market"),
            row.get("pick"),
            row.get("line"),
            row.get("home", ""),
            row.get("away", ""),
            fx["home_score"],
            fx["away_score"],
            res,
        )

    items = _db_get_picks_rows(league, day)
    for it in items:
        home, away = _split_match_label(it.get("match", ""))
        item_day = _date_from_kickoff(it.get("kickoff_utc")) or day
        key = score_key(item_day, home, away)
        fx = score_map.get(key)
        if fx:
            it["score_home"] = fx["home_score"]
            it["score_away"] = fx["away_score"]
            it["score"] = f'{fx["home_score"]}-{fx["away_score"]}'
        else:
            it["score"] = ""

    return (
        {
            "status": "ok",
            "league": league,
            "day": day,
            "updated": updated,
            "graded": graded,
            "missing": missing,
            "items": items,
        },
        200,
    )


def queue_job(league: str, payload: dict | None):
    day_value = _parse_day(payload)
    if payload and isinstance(payload, dict) and payload.get("day") and not day_value:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    force = False
    if isinstance(payload, dict):
        raw_force = payload.get("force")
        force = str(raw_force).strip().lower() in {"1", "true", "yes", "y", "si", "on"}
    check_day = day_value or os.getenv("DAY")
    pending_only = False
    if check_day and _db_has_picks_rows(league, check_day):
        pending_only = not force
    job_id = uuid.uuid4().hex
    t = threading.Thread(target=_run_job, args=(job_id, day_value, league, pending_only), daemon=True)
    t.start()
    return jsonify(
        {
            "status": "queued",
            "job_id": job_id,
            "day": day_value or os.getenv("DAY"),
            "league": league,
            "mode": "pending_only" if pending_only else "full",
        }
    ), 202


def _run_pipeline_for_day(league: str, day: str, store_to_db: bool = True) -> str:
    _log_event(
        "pipeline/day",
        f"start league={league} day={day} store_to_db={store_to_db}",
    )
    _apply_league_env(league)
    os.environ["DAY"] = day
    result = main.main()
    _log_event("pipeline/day", f"main_result={result}")
    if result == "no_fixtures":
        _log_event("pipeline/day", "end no_fixtures")
        return result
    tsv_path = _picks_path(league, day)
    tsv_exists = os.path.exists(tsv_path)
    _log_event("pipeline/day", f"tsv_path={tsv_path} exists={tsv_exists}")
    if store_to_db and tsv_exists:
        tsv_text = open(tsv_path, "r", encoding="utf-8").read()
        rows_saved = _db_put_picks_rows(league, day, tsv_text)
        _log_event(
            "pipeline/day",
            f"stored_to_db rows_saved={rows_saved} tsv_chars={len(tsv_text)}",
        )
    _log_event("pipeline/day", "end ok")
    return "ok"


def _get_match_pipeline_lock(league: str, day: str) -> threading.Lock:
    key = (league.lower().strip(), day)
    with _MATCH_PIPELINE_LOCKS_GUARD:
        lock = _MATCH_PIPELINE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _MATCH_PIPELINE_LOCKS[key] = lock
        return lock


def _filter_match_picks(items: list[dict], home: str, away: str, kickoff_utc: object, match_id: int | None) -> list[dict]:
    home_key = _normalize_team(home or "")
    away_key = _normalize_team(away or "")
    kickoff_str = _kickoff_str(kickoff_utc) if kickoff_utc else ""
    match_id_str = str(match_id) if match_id is not None else ""
    matched = []
    for it in items:
        if match_id_str and str(it.get("match_id") or "") == match_id_str:
            matched.append(it)
            continue
        if _normalize_team(it.get("home", "")) != home_key:
            continue
        if _normalize_team(it.get("away", "")) != away_key:
            continue
        if kickoff_str and it.get("kickoff_utc") and it.get("kickoff_utc") != kickoff_str:
            continue
        matched.append(it)
    if matched:
        return matched
    # fallback by home/away only
    return [
        it
        for it in items
        if _normalize_team(it.get("home", "")) == home_key
        and _normalize_team(it.get("away", "")) == away_key
    ]


def _filter_tsv_for_match(tsv_text: str, home: str, away: str, kickoff_utc: object) -> str | None:
    lines = [ln.rstrip("\n") for ln in tsv_text.splitlines() if ln.strip()]
    if not lines:
        return None
    headers = lines[0].split("\t")
    idx = {name: i for i, name in enumerate(headers)}
    home_key = _normalize_team(home or "")
    away_key = _normalize_team(away or "")
    kickoff_str = _kickoff_str(kickoff_utc) if kickoff_utc else ""

    def _get(parts: list[str], key: str) -> str:
        i = idx.get(key)
        return parts[i] if i is not None and i < len(parts) else ""

    filtered = [lines[0]]
    for line in lines[1:]:
        parts = line.split("\t")
        match_val = _get(parts, "match")
        home_val = _get(parts, "home") or (match_val.split(" vs ", 1)[0] if " vs " in match_val else "")
        away_val = _get(parts, "away") or (match_val.split(" vs ", 1)[1] if " vs " in match_val else "")
        if _normalize_team(home_val) != home_key or _normalize_team(away_val) != away_key:
            continue
        if kickoff_str:
            ko_val = _get(parts, "kickoff_utc")
            if ko_val and ko_val != kickoff_str:
                continue
        filtered.append(line)
    if len(filtered) <= 1:
        return None
    return "\n".join(filtered)


def picks_for_match_id(league: str, match_id: int) -> tuple[dict, int]:
    started_at = datetime.now(timezone.utc)
    _log_event("picks/match", f"start league={league} match_id={match_id}")

    def _finish(payload: dict, code: int) -> tuple[dict, int]:
        elapsed_ms = int((datetime.now(timezone.utc) - started_at).total_seconds() * 1000)
        _log_event(
            "picks/match",
            f"end status={payload.get('status')} http={code} elapsed_ms={elapsed_ms}",
        )
        return payload, code

    fixture = _db_get_fixture_by_match_id(league, match_id)
    _log_event("picks/match", f"fixture_found={bool(fixture)}")
    if not fixture:
        return _finish({"status": "not_found", "error": "match_id no existe"}, 404)

    _log_event(
        "picks/match",
        (
            f"fixture match_id={fixture.get('match_id')} "
            f"home={fixture.get('home')} away={fixture.get('away')} "
            f"kickoff_utc={_kickoff_str(fixture.get('kickoff_utc'))}"
        ),
    )

    kickoff_utc = fixture.get("kickoff_utc")
    day = _date_from_kickoff(kickoff_utc)
    _log_event("picks/match", f"resolved day={day} kickoff_utc={_kickoff_str(kickoff_utc)}")
    if not day:
        return _finish({"status": "error", "error": "No se pudo resolver el day del kickoff"}, 400)

    has_day_rows = _db_has_picks_rows(league, day)
    has_match_rows = _db_has_picks_rows(league, day, fixture.get("match_id"))
    _log_event(
        "picks/match",
        f"db precheck has_day_rows={has_day_rows} "
        f"has_match_rows={has_match_rows}",
    )
    needs_pipeline = not has_day_rows or not has_match_rows
    if needs_pipeline:
        _log_event("picks/match", f"pipeline required for league={league} day={day}")
        pipeline_lock = _get_match_pipeline_lock(league, day)
        _log_event("picks/match", "waiting pipeline lock")
        with pipeline_lock:
            _log_event("picks/match", "pipeline lock acquired")
            has_day_rows = _db_has_picks_rows(league, day)
            has_match_rows = _db_has_picks_rows(league, day, fixture.get("match_id"))
            needs_pipeline = not has_day_rows or not has_match_rows
            _log_event(
                "picks/match",
                f"db recheck has_day_rows={has_day_rows} "
                f"has_match_rows={has_match_rows} needs_pipeline={needs_pipeline}",
            )
            if needs_pipeline:
                try:
                    result = _run_pipeline_for_day(league, day, store_to_db=False)
                    _log_event("picks/match", f"pipeline result={result}")
                except Exception as exc:
                    _log_event("picks/match", f"pipeline failed: {exc}")
                    return _finish({"status": "error", "error": f"pipeline_failed: {exc}"}, 500)
                if result == "no_fixtures":
                    return _finish({"status": "empty", "error": "No hay fixtures para ese dia"}, 200)
                tsv_path = _picks_path(league, day)
                tsv_exists = os.path.exists(tsv_path)
                _log_event("picks/match", f"post-pipeline tsv_path={tsv_path} exists={tsv_exists}")
                if os.path.exists(tsv_path):
                    tsv_text = open(tsv_path, "r", encoding="utf-8").read()
                    _log_event(
                        "picks/match",
                        f"post-pipeline read tsv_chars={len(tsv_text)} lines={len(tsv_text.splitlines())}",
                    )
                    rows_saved = _db_put_picks_rows_match(league, day, tsv_text, match_id)
                    _log_event("picks/match", f"rows_saved_for_match={rows_saved}")

    if not _db_has_picks_rows(league, day, fixture.get("match_id")):
        _log_event("picks/match", "no picks rows for match after pipeline")
        return _finish({"status": "empty", "error": "No hay picks para ese partido"}, 200)

    items = _db_get_picks_rows(league, day)
    _log_event("picks/match", f"total day items={len(items)}")
    matched = _filter_match_picks(
        items,
        fixture.get("home", ""),
        fixture.get("away", ""),
        kickoff_utc,
        fixture.get("match_id"),
    )
    _log_event("picks/match", f"matched items={len(matched)}")

    tsv_path = _picks_path(league, day)
    if os.path.exists(tsv_path):
        tsv_text = open(tsv_path, "r", encoding="utf-8").read()
        _log_event(
            "picks/match",
            f"telegram source tsv_path={tsv_path} chars={len(tsv_text)} lines={len(tsv_text.splitlines())}",
        )
        tsv_match = _filter_tsv_for_match(tsv_text, fixture.get("home", ""), fixture.get("away", ""), kickoff_utc)
        if tsv_match:
            _log_event(
                "picks/match",
                f"telegram filtered_rows={max(len(tsv_match.splitlines()) - 1, 0)}",
            )
            sent = _send_telegram_picks(tsv_match, league, day, max_chars=3500, single_message=True)
            _log_event("picks/match", f"telegram sent_messages={sent}")
            if sent == 0:
                league_labels = {
                    "ligamx": "Liga MX",
                    "epl": "EPL",
                    "laliga": "La Liga",
                    "seriea": "Serie A",
                    "bundesliga": "Bundesliga",
                    "ligue1": "Ligue 1",
                    "primeiraliga": "Primeira Liga",
                    "eredivisie": "Eredivisie",
                    "mls": "MLS",
                    "segundadivision": "Segunda Division",
                    "facup": "FA Cup",
                    "nfl": "NFL",
                    "nba": "NBA",
                }
                league_key = league.lower().strip()
                league_title = league_labels.get(league_key, league.upper())
                match_icon = "⚽"
                if league_key == "nfl":
                    match_icon = "🏈"
                elif league_key == "nba":
                    match_icon = "🏀"
                match_label = f"{fixture.get('home', '')} vs {fixture.get('away', '')}".strip()
                fallback_text = (
                    f"📅 {league_title} — {_format_day_es(day)}\n"
                    f"{match_icon} {match_label}\n"
                    "Sin picks BET para este partido."
                )
                fallback_sent = _send_telegram_message(fallback_text)
                _log_event("picks/match", f"telegram fallback_no_bet sent={fallback_sent}")
        else:
            _log_event("picks/match", "no TSV rows for that match; telegram skipped")
    else:
        _log_event("picks/match", f"tsv missing at path={tsv_path}; telegram skipped")

    return _finish(
        {
            "status": "ok" if matched else "empty",
            "league": league,
            "day": day,
            "match_id": match_id,
            "kickoff_utc": _kickoff_str(kickoff_utc),
            "home": fixture.get("home"),
            "away": fixture.get("away"),
            "items": matched,
        },
        200,
    )


def soft_delete_picks_day(league: str, day: str) -> tuple[dict, int]:
    if not league or not day:
        return {"status": "error", "error": "Faltan campos requeridos"}, 400
    if not _db_ensure_picks_status_column():
        return {"status": "error", "error": "DB no disponible"}, 500
    with _db_conn() as conn:
        if conn is None:
            return {"status": "error", "error": "DB no disponible"}, 500
        with conn.cursor() as cur:
            cur.execute(
                """
                update picks_rows
                set status = 0
                where league = %s and day = %s and status = 1
                """,
                (league, day),
            )
            affected = cur.rowcount or 0
            conn.commit()
    return {"status": "ok", "league": league, "day": day, "updated": affected}, 200


def get_status(job_id: str):
    with _lock:
        info = _jobs.get(job_id)
    if not info:
        return jsonify({"status": "not_found", "job_id": job_id}), 404
    return jsonify({"job_id": job_id, **info})
