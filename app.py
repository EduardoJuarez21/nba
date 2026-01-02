import os
import threading
import uuid
from flask import Flask, jsonify, request
from dotenv import load_dotenv

import main

load_dotenv()

app = Flask(__name__)

_jobs = {}
_lock = threading.Lock()


def _run_job(job_id: str, day_value: str | None) -> None:
    with _lock:
        _jobs[job_id] = {"status": "running", "day": day_value or os.getenv("DAY")}
    try:
        if day_value:
            os.environ["DAY"] = day_value
        main.main()
        with _lock:
            _jobs[job_id] = {"status": "ok", "day": day_value or os.getenv("DAY")}
    except Exception as exc:
        with _lock:
            _jobs[job_id] = {"status": "error", "error": str(exc), "day": day_value or os.getenv("DAY")}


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


@app.get("/")
def root():
    return {"ok": True, "service": "epl-api"}


def _queue_job(payload: dict | None):
    day_value = _parse_day(payload)
    if payload and isinstance(payload, dict) and payload.get("day") and not day_value:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    job_id = uuid.uuid4().hex
    t = threading.Thread(target=_run_job, args=(job_id, day_value), daemon=True)
    t.start()
    return jsonify({"status": "queued", "job_id": job_id, "day": day_value or os.getenv("DAY")}), 202


@app.post("/epl")
def run_epl():
    return _queue_job(request.get_json(silent=True))


@app.get("/epl/picks")
def run_epl_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return _queue_job(payload)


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


@app.get("/picks")
def get_picks():
    if request.args.get("day"):
        payload = {"day": request.args.get("day")}
        return _queue_job(payload)
    path = os.getenv("OUT_TSV", "./out/epl_picks.tsv")
    if not os.path.exists(path):
        return jsonify({"status": "not_found", "path": path}), 404
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f.readlines() if ln.strip()]
    if not lines:
        return jsonify({"status": "empty", "path": path, "items": []})
    headers = lines[0].split("\t")
    items = []
    keep = {"match", "pick_market", "pick", "line", "p_hat", "ev"}
    for line in lines[1:]:
        parts = line.split("\t")
        row = {headers[i]: parts[i] if i < len(parts) else "" for i in range(len(headers))}
        items.append({k: row.get(k, "") for k in keep})
    return jsonify({"status": "ok", "items": items})


@app.get("/picks/result")
def get_picks_for_day():
    day = _normalize_day(request.args.get("day"))
    if request.args.get("day") and not day:
        return jsonify({"status": "error", "error": "Formato invalido. Usa DD-MM (ej. 01-01) o YYYY-MM-DD."}), 400
    if not day:
        return get_picks()
    path = os.path.join("out", f"epl_picks_{day}.tsv")
    if not os.path.exists(path):
        return jsonify({"status": "not_found", "path": path}), 404
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f.readlines() if ln.strip()]
    if not lines:
        return jsonify({"status": "empty", "path": path, "items": []})
    headers = lines[0].split("\t")
    items = []
    keep = {"match", "pick_market", "pick", "line", "p_hat", "ev"}
    for line in lines[1:]:
        parts = line.split("\t")
        row = {headers[i]: parts[i] if i < len(parts) else "" for i in range(len(headers))}
        items.append({k: row.get(k, "") for k in keep})
    return jsonify({"status": "ok", "day": day, "items": items})




@app.get("/predictions")
def get_predictions():
    path = os.getenv("OUT_PATH_PRED", "./fuente/predictions/epl_predictions_with_odds.json")
    if not os.path.exists(path):
        return jsonify({"status": "not_found", "path": path}), 404
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)
