import os
import uuid

from flask import Blueprint, jsonify, request

DATA_DIR = os.getenv("DATA_DIR", "data")

from src.services import (
    _db_get_all_picks_rows,
    _db_get_soccer_picks_rows,
    _db_get_picks_rows,
    _db_update_pick_result,
    _normalize_day,
    _picks_path,
    _read_picks,
    apply_score_for_match,
    fetch_goals,
    list_soccer_leagues,
    picks_for_match_id,
    queue_job,
    soft_delete_picks_day,
    sync_results,
)

picks_bp = Blueprint("picks", __name__)


@picks_bp.get("/picks")
def get_picks():
    if request.args.get("day"):
        payload = {"day": request.args.get("day")}
        return queue_job("epl", payload)
    path = os.getenv("OUT_TSV", "./out/epl_picks.tsv")
    return _read_picks(path)


@picks_bp.get("/picks/all")
def get_all_picks():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return jsonify({"status": "error", "error": "Falta day"}), 400
    items = _db_get_all_picks_rows(day)
    return jsonify({"status": "ok" if items else "empty", "day": day, "items": items}), 200


@picks_bp.get("/picks/soccer")
def get_soccer_picks():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return jsonify({"status": "error", "error": "Falta day"}), 400
    items = _db_get_soccer_picks_rows(day)
    return jsonify({"status": "ok" if items else "empty", "day": day, "items": items}), 200


@picks_bp.get("/picks/result")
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


@picks_bp.post("/picks/delete")
def delete_picks_for_day():
    payload = request.get_json(silent=True) or {}
    league = str(payload.get("league") or "").lower().strip()
    day = _normalize_day(payload.get("day"))
    if payload.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day or not league:
        return jsonify({"status": "error", "error": "Faltan campos requeridos"}), 400
    resp, code = soft_delete_picks_day(league, day)
    return jsonify(resp), code


@picks_bp.get("/epl/picks/result")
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


@picks_bp.get("/laliga/picks/result")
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


@picks_bp.get("/ligamx/picks/result")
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


@picks_bp.get("/ligamxfemenil/picks/result")
def get_ligamxfemenil_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("ligamxfemenil", day)
    return jsonify({"status": "ok" if items else "empty", "league": "ligamxfemenil", "day": day, "items": items}), 200
    path = _picks_path("ligamxfemenil", day)
    resp, code = _read_picks(path, league="ligamxfemenil", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "ligamxfemenil"
    return jsonify(data)


@picks_bp.get("/seriea/picks/result")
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

@picks_bp.get("/ligue1/picks/result")
def get_ligue1_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("ligue1", day)
    return jsonify({"status": "ok" if items else "empty", "league": "ligue1", "day": day, "items": items}), 200
    path = _picks_path("ligue1", day)
    resp, code = _read_picks(path, league="ligue1", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "ligue1"
    return jsonify(data)

@picks_bp.get("/bundesliga/picks/result")
def get_bundesliga_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("bundesliga", day)
    return jsonify({"status": "ok" if items else "empty", "league": "bundesliga", "day": day, "items": items}), 200
    path = _picks_path("bundesliga", day)
    resp, code = _read_picks(path, league="bundesliga", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "bundesliga"
    return jsonify(data)

@picks_bp.get("/championship/picks/result")
def get_championship_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("championship", day)
    return jsonify({"status": "ok" if items else "empty", "league": "championship", "day": day, "items": items}), 200
    path = _picks_path("championship", day)
    resp, code = _read_picks(path, league="championship", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "championship"
    return jsonify(data)


@picks_bp.get("/primeiraliga/picks/result")
def get_primeiraliga_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("primeiraliga", day)
    return jsonify({"status": "ok" if items else "empty", "league": "primeiraliga", "day": day, "items": items}), 200
    path = _picks_path("primeiraliga", day)
    resp, code = _read_picks(path, league="primeiraliga", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "primeiraliga"
    return jsonify(data)


@picks_bp.get("/eredivisie/picks/result")
def get_eredivisie_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("eredivisie", day)
    return jsonify({"status": "ok" if items else "empty", "league": "eredivisie", "day": day, "items": items}), 200
    path = _picks_path("eredivisie", day)
    resp, code = _read_picks(path, league="eredivisie", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "eredivisie"
    return jsonify(data)


@picks_bp.get("/brasileirao/picks/result")
def get_brasileirao_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("brasileirao", day)
    return jsonify({"status": "ok" if items else "empty", "league": "brasileirao", "day": day, "items": items}), 200
    path = _picks_path("brasileirao", day)
    resp, code = _read_picks(path, league="brasileirao", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "brasileirao"
    return jsonify(data)


@picks_bp.get("/segundadivision/picks/result")
def get_segundadivision_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("segundadivision", day)
    return jsonify({"status": "ok" if items else "empty", "league": "segundadivision", "day": day, "items": items}), 200
    path = _picks_path("segundadivision", day)
    resp, code = _read_picks(path, league="segundadivision", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "segundadivision"
    return jsonify(data)


@picks_bp.get("/championsleague/picks/result")
def get_championsleague_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("championsleague", day)
    return jsonify({"status": "ok" if items else "empty", "league": "championsleague", "day": day, "items": items}), 200
    path = _picks_path("championsleague", day)
    resp, code = _read_picks(path, league="championsleague", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "championsleague"
    return jsonify(data)


@picks_bp.get("/euro/picks/result")
def get_euro_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("euro", day)
    return jsonify({"status": "ok" if items else "empty", "league": "euro", "day": day, "items": items}), 200
    path = _picks_path("euro", day)
    resp, code = _read_picks(path, league="euro", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "euro"
    return jsonify(data)


@picks_bp.get("/worldcup/picks/result")
def get_worldcup_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("worldcup", day)
    return jsonify({"status": "ok" if items else "empty", "league": "worldcup", "day": day, "items": items}), 200
    path = _picks_path("worldcup", day)
    resp, code = _read_picks(path, league="worldcup", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "worldcup"
    return jsonify(data)

@picks_bp.get("/facup/picks/result")
def get_facup_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("facup", day)
    return jsonify({"status": "ok" if items else "empty", "league": "facup", "day": day, "items": items}), 200
    path = _picks_path("facup", day)
    resp, code = _read_picks(path, league="facup", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "facup"
    return jsonify(data)


@picks_bp.get("/nba/picks/result")
def get_nba_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("nba", day)
    return jsonify({"status": "ok" if items else "empty", "league": "nba", "day": day, "items": items}), 200
    path = _picks_path("nba", day)
    resp, code = _read_picks(path, league="nba", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "nba"
    return jsonify(data)


@picks_bp.get("/nfl/picks/result")
def get_nfl_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    items = _db_get_picks_rows("nfl", day)
    return jsonify({"status": "ok" if items else "empty", "league": "nfl", "day": day, "items": items}), 200
    path = _picks_path("nfl", day)
    resp, code = _read_picks(path, league="nfl", day=day)
    if code != 200:
        return resp, code
    data = resp.get_json()
    data["day"] = day
    data["league"] = "nfl"
    return jsonify(data)


@picks_bp.get("/goles")
def get_goles():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not request.args.get("league"):
        return jsonify({"status": "ok", "leagues": list_soccer_leagues()}), 200
    if not day:
        return jsonify({"status": "error", "error": "Falta day"}), 400
    league = request.args.get("league", "ligamx").lower()
    try:
        items = fetch_goals(league, day)
    except Exception as exc:
        return jsonify({"status": "error", "error": str(exc)}), 400
    return jsonify({"status": "ok" if items else "empty", "league": league, "day": day, "items": items}), 200


@picks_bp.get("/predictions")
def get_predictions():
    league = request.args.get("league", os.getenv("LEAGUE", "epl")).lower()
    path = os.getenv("OUT_PATH_PRED", f"./{DATA_DIR}/fuente/{league}/predictions/predictions_with_odds.json")
    if not os.path.exists(path):
        return jsonify({"status": "not_found", "path": path}), 404
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


@picks_bp.post("/picks/result/update")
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
    home = payload.get("home")
    away = payload.get("away")

    if not (day and kickoff_utc and market and pick and home and away):
        return jsonify({"status": "error", "error": "Faltan campos requeridos"}), 400

    if result not in (None, "", "G", "P", "N"):
        return jsonify({"status": "error", "error": "Resultado invalido. Usa G/P/N o vacio."}), 400

    updated = _db_update_pick_result(league, day, kickoff_utc, market, pick, line, result, home, away)

    if not updated:
        return jsonify({"status": "not_found"}), 404
    return jsonify({"status": "ok", "result": result})


@picks_bp.post("/picks/result/sync")
def sync_picks_results():
    payload = request.get_json(silent=True) or {}
    league = (payload.get("league") or "epl").lower()
    day_raw = payload.get("day")
    day = _normalize_day(day_raw) or day_raw
    resp, code = sync_results(league, day)
    return jsonify(resp), code


@picks_bp.post("/picks/result/score")
def apply_score():
    payload = request.get_json(silent=True) or {}
    league = (payload.get("league") or "epl").lower()
    day_raw = payload.get("day")
    day = _normalize_day(day_raw) or day_raw
    kickoff_utc = payload.get("kickoff_utc")
    home = payload.get("home") or ""
    away = payload.get("away") or ""
    try:
        home_score = int(payload.get("home_score"))
        away_score = int(payload.get("away_score"))
    except Exception:
        return jsonify({"status": "error", "error": "Score invalido"}), 400

    resp, code = apply_score_for_match(league, day, home, away, kickoff_utc, home_score, away_score)
    return jsonify(resp), code


@picks_bp.post("/picks/match")
def picks_for_match():
    payload = request.get_json(silent=True) or {}
    league = (payload.get("league") or "").lower().strip()
    match_id = payload.get("match_id")
    print(f"[picks/match] request league={league!r} match_id={match_id!r}")
    if not league:
        return jsonify({"status": "error", "error": "Falta league"}), 400
    try:
        match_id_val = int(match_id)
        print(f"[picks/match] parsed league={league} match_id={match_id_val}")
    except (TypeError, ValueError):
        return jsonify({"status": "error", "error": "match_id invalido"}), 400
    resp, code = picks_for_match_id(league, match_id_val)
    print(f"[picks/match] response status={resp.get('status')} http={code}")
    return jsonify(resp), code
