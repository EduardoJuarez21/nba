from flask import Blueprint, request

from src.services import get_status, queue_job

jobs_bp = Blueprint("jobs", __name__)


@jobs_bp.post("/epl")
def run_epl():
    return queue_job("epl", request.get_json(silent=True))


@jobs_bp.get("/epl/picks")
def run_epl_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return queue_job("epl", payload)


@jobs_bp.get("/laliga/picks")
def run_laliga_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return queue_job("laliga", payload)


@jobs_bp.get("/ligamx/picks")
def run_ligamx_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return queue_job("ligamx", payload)


@jobs_bp.get("/seriea/picks")
def run_seriea_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return queue_job("seriea", payload)


@jobs_bp.get("/ligue1/picks")
def run_ligue1_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return queue_job("ligue1", payload)

@jobs_bp.get("/bundesliga/picks")
def run_bundesliga_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return queue_job("bundesliga", payload)

@jobs_bp.get("/championship/picks")
def run_championship_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return queue_job("championship", payload)


@jobs_bp.get("/primeiraliga/picks")
def run_primeiraliga_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return queue_job("primeiraliga", payload)


@jobs_bp.get("/eredivisie/picks")
def run_eredivisie_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return queue_job("eredivisie", payload)


@jobs_bp.get("/brasileirao/picks")
def run_brasileirao_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return queue_job("brasileirao", payload)


@jobs_bp.get("/championsleague/picks")
def run_championsleague_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return queue_job("championsleague", payload)


@jobs_bp.get("/euro/picks")
def run_euro_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return queue_job("euro", payload)


@jobs_bp.get("/worldcup/picks")
def run_worldcup_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return queue_job("worldcup", payload)

@jobs_bp.get("/facup/picks")
def run_facup_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return queue_job("facup", payload)


@jobs_bp.get("/nba/picks")
def run_nba_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return queue_job("nba", payload)


@jobs_bp.get("/nfl/picks")
def run_nfl_picks():
    payload = {"day": request.args.get("day")} if request.args.get("day") else None
    return queue_job("nfl", payload)


@jobs_bp.get("/status/<job_id>")
def get_status_any(job_id: str):
    return get_status(job_id)


@jobs_bp.get("/epl/status/<job_id>")
def get_status_epl(job_id: str):
    return get_status(job_id)


@jobs_bp.get("/laliga/status/<job_id>")
def get_status_laliga(job_id: str):
    return get_status(job_id)


@jobs_bp.get("/ligamx/status/<job_id>")
def get_status_ligamx(job_id: str):
    return get_status(job_id)


@jobs_bp.get("/seriea/status/<job_id>")
def get_status_seriea(job_id: str):
    return get_status(job_id)


@jobs_bp.get("/ligue1/status/<job_id>")
def get_status_ligue1(job_id: str):
    return get_status(job_id)

@jobs_bp.get("/bundesliga/status/<job_id>")
def get_status_bundesliga(job_id: str):
    return get_status(job_id)

@jobs_bp.get("/championship/status/<job_id>")
def get_status_championship(job_id: str):
    return get_status(job_id)


@jobs_bp.get("/primeiraliga/status/<job_id>")
def get_status_primeiraliga(job_id: str):
    return get_status(job_id)


@jobs_bp.get("/eredivisie/status/<job_id>")
def get_status_eredivisie(job_id: str):
    return get_status(job_id)


@jobs_bp.get("/brasileirao/status/<job_id>")
def get_status_brasileirao(job_id: str):
    return get_status(job_id)


@jobs_bp.get("/championsleague/status/<job_id>")
def get_status_championsleague(job_id: str):
    return get_status(job_id)


@jobs_bp.get("/euro/status/<job_id>")
def get_status_euro(job_id: str):
    return get_status(job_id)


@jobs_bp.get("/worldcup/status/<job_id>")
def get_status_worldcup(job_id: str):
    return get_status(job_id)

@jobs_bp.get("/facup/status/<job_id>")
def get_status_facup(job_id: str):
    return get_status(job_id)


@jobs_bp.get("/nba/status/<job_id>")
def get_status_nba(job_id: str):
    return get_status(job_id)


@jobs_bp.get("/nfl/status/<job_id>")
def get_status_nfl(job_id: str):
    return get_status(job_id)
