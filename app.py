import os
import threading
import uuid
from flask import Flask, jsonify
from dotenv import load_dotenv

import main

load_dotenv()

app = Flask(__name__)

_jobs = {}
_lock = threading.Lock()


def _run_job(job_id: str) -> None:
    with _lock:
        _jobs[job_id] = {"status": "running"}
    try:
        main.main()
        with _lock:
            _jobs[job_id] = {"status": "ok"}
    except Exception as exc:
        with _lock:
            _jobs[job_id] = {"status": "error", "error": str(exc)}


@app.get("/")
def root():
    return {"ok": True, "service": "epl-api"}


@app.post("/epl")
def run_epl():
    job_id = uuid.uuid4().hex
    t = threading.Thread(target=_run_job, args=(job_id,), daemon=True)
    t.start()
    return jsonify({"status": "queued", "job_id": job_id}), 202


@app.get("/status/<job_id>")
def get_status(job_id: str):
    with _lock:
        info = _jobs.get(job_id)
    if not info:
        return jsonify({"status": "not_found", "job_id": job_id}), 404
    return jsonify({"job_id": job_id, **info})


@app.get("/picks")
def get_picks():
    path = os.getenv("OUT_TSV", "./out/epl_picks.tsv")
    if not os.path.exists(path):
        return jsonify({"status": "not_found", "path": path}), 404
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f.readlines() if ln.strip()]
    if not lines:
        return jsonify({"status": "empty", "path": path, "items": []})
    headers = lines[0].split("\t")
    items = []
    keep = {"match", "pick", "line", "p_hat", "ev"}
    for line in lines[1:]:
        parts = line.split("\t")
        row = {headers[i]: parts[i] if i < len(parts) else "" for i in range(len(headers))}
        items.append({k: row.get(k, "") for k in keep})
    return jsonify({"status": "ok", "items": items})


@app.get("/predictions")
def get_predictions():
    path = os.getenv("OUT_PATH_PRED", "./out/epl_predictions_with_odds.json")
    if not os.path.exists(path):
        return jsonify({"status": "not_found", "path": path}), 404
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)
