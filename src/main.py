import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
DATA_DIR = os.getenv("DATA_DIR", "data")

LEAGUE_DEFAULTS = {
    "epl": {"competition_code": "PL", "odds_sport": "soccer_epl"},
    "laliga": {"competition_code": "PD", "odds_sport": "soccer_spain_la_liga"},
    "ligamx": {"competition_code": "LMX", "odds_sport": "soccer_mexico_ligamx"},
    "ligamxfemenil": {"competition_code": "LMX", "odds_sport": "soccer_mexico_ligamx"},
    "seriea": {"competition_code": "SA", "odds_sport": "soccer_italy_serie_a"},
    "bundesliga": {"competition_code": "BL1", "odds_sport": "soccer_germany_bundesliga"},
    "ligue1": {"competition_code": "FL1", "odds_sport": "soccer_france_ligue_1"},
    "championship": {"competition_code": "ELC", "odds_sport": "soccer_efl_champ"},
    "primeiraliga": {"competition_code": "PPL", "odds_sport": "soccer_portugal_primeira_liga"},
    "eredivisie": {"competition_code": "DED", "odds_sport": "soccer_netherlands_eredivisie"},
    "brasileirao": {"competition_code": "BSA", "odds_sport": "soccer_brazil_campeonato"},
    "segundadivision": {"competition_code": "SD", "odds_sport": "soccer_spain_segunda_division"},
    "championsleague": {"competition_code": "CL", "odds_sport": "soccer_uefa_champs_league"},
    "euro": {"competition_code": "EC", "odds_sport": "soccer_uefa_euro"},
    "worldcup": {"competition_code": "WC", "odds_sport": "soccer_fifa_world_cup"},
    "facup": {"competition_code": "FAC", "odds_sport": "soccer_fa_cup"},
    "nba": {},
    "nfl": {},
}


def _apply_league(league: str) -> None:
    league = league.lower().strip()
    if league in ("nba", "nfl"):
        os.environ["LEAGUE"] = league
        return
    defaults = LEAGUE_DEFAULTS.get(league, {})
    env_prefix = league.upper()
    comp = os.getenv(f"{env_prefix}_COMPETITION_CODE", defaults.get("competition_code", "PL"))
    odds = os.getenv(f"{env_prefix}_ODDS_SPORT", defaults.get("odds_sport", "soccer_epl"))
    os.environ["LEAGUE"] = league
    os.environ["COMPETITION_CODE"] = comp
    os.environ["ODDS_SPORT"] = odds


def _set_versioned_paths(day: str, league: str) -> None:
    safe_day = day.replace("/", "-")
    def out(subdir: str, name: str, ext: str) -> str:
        return str(Path(DATA_DIR) / "fuente" / league / subdir / f"{name}_{safe_day}.{ext}")

    os.environ["FIXTURES_PATH"] = out("fixtures", "fixtures", "json")
    os.environ["OUT_PATH_ENRICHED"] = out("enriched", "enriched", "json")
    os.environ["OUT_PATH_FEATURES"] = out("features", "ready_context_strong", "json")
    os.environ["OUT_PATH_ODDS"] = out("odds", "odds_ml_ou_bulk", "json")
    os.environ["OUT_PATH_PRED"] = out("predictions", "predictions_with_odds", "json")
    os.environ["OUT_TSV"] = str(Path("out") / league / f"picks_{safe_day}.tsv")
    os.environ["ODDS_PATH"] = os.environ["OUT_PATH_ODDS"]
    os.environ["CONTEXT_PATH"] = os.environ["OUT_PATH_FEATURES"]
    os.environ["ENRICHED_PATH"] = os.environ["OUT_PATH_ENRICHED"]
    os.environ["OUT_PATH_TEAM_STATS"] = out("team_stats", "team_stats", "json")
    os.environ["OUT_PATH_STANDINGS"] = out("standings", "standings", "json")


def _set_versioned_paths_nba(day: str, league: str) -> None:
    safe_day = day.replace("/", "-")
    def out(subdir: str, name: str, ext: str) -> str:
        return str(Path(DATA_DIR) / "fuente" / league / subdir / f"{name}_{safe_day}.{ext}")

    os.environ["FIXTURES_PATH"] = out("fixtures", "fixtures", "json")
    os.environ["OUT_PATH_TEAM_STRENGTH"] = out("team_strength", "team_strength", "json")
    os.environ["OUT_PATH_INJURIES"] = out("injuries", "injuries", "json")
    os.environ["OUT_PATH_FEATURES"] = out("features", "ready_context", "json")
    os.environ["OUT_PATH_ODDS"] = out("odds", "odds", "json")
    os.environ["OUT_PATH_PRED"] = out("predictions", "predictions", "json")
    os.environ["OUT_TSV"] = str(Path("out") / league / f"picks_{safe_day}.tsv")


def _set_versioned_paths_nfl(day: str, league: str) -> None:
    safe_day = day.replace("/", "-")
    def out(subdir: str, name: str, ext: str) -> str:
        return str(Path(DATA_DIR) / "fuente" / league / subdir / f"{name}_{safe_day}.{ext}")

    os.environ["FIXTURES_PATH"] = out("fixtures", "fixtures", "json")
    os.environ["OUT_PATH_TEAM_STRENGTH"] = out("team_strength", "team_strength", "json")
    os.environ["OUT_PATH_INJURIES"] = out("injuries", "injuries", "json")
    os.environ["OUT_PATH_FEATURES"] = out("features", "ready_context", "json")
    os.environ["OUT_PATH_ODDS"] = out("odds", "odds", "json")
    os.environ["OUT_PATH_PRED"] = out("predictions", "predictions", "json")
    os.environ["OUT_TSV"] = str(Path("out") / league / f"picks_{safe_day}.tsv")


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _log(msg: str) -> None:
    print(f"[{_ts()}] {msg}")


def run_step(label: str, args: list[str], output_path: str | None, skip_if_exists: bool) -> None:
    if skip_if_exists and output_path and Path(output_path).is_file():
        _log(f"[skip] {label}: {output_path} exists")
        return

    cmd_str = " ".join(shlex.quote(str(a)) for a in args)
    _log(f"[run] {label}: {cmd_str}")

    started = time.monotonic()
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    proc = subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )

    if proc.stdout is not None:
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\r\n")
            if line:
                _log(f"[{label}] {line}")

    return_code = proc.wait()
    elapsed = time.monotonic() - started
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, args)
    _log(f"[ok] {label} finished in {elapsed:.1f}s")


def _fixtures_empty(path: str | None) -> bool:
    if not path:
        return True
    p = Path(path)
    if not p.is_file():
        return True
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return True
    return not data


def main() -> str:
    env_path = Path(os.getenv("ENV_PATH", ".env"))
    if env_path.is_file():
        load_dotenv(env_path, override=False)

    league = os.getenv("LEAGUE", "epl").lower()
    _apply_league(league)

    day = os.getenv("DAY")
    if day:
        if league == "nba":
            _set_versioned_paths_nba(day, league)
        elif league == "nfl":
            _set_versioned_paths_nfl(day, league)
        else:
            _set_versioned_paths(day, league)
    _log(f"[start] pipeline league={league} day={day or os.getenv('DAY', '')}")

    skip_if_exists = os.getenv("SKIP_IF_EXISTS", "false").lower() == "true"
    python = sys.executable or "python"
    if league == "nba":
        steps = [
            ("fixtures", [python, str(SCRIPTS_DIR / "nba_fetch_fixtures.py")], os.getenv("FIXTURES_PATH"), skip_if_exists),
            ("odds", [python, str(SCRIPTS_DIR / "nba_fetch_odds.py")], os.getenv("OUT_PATH_ODDS"), skip_if_exists),
            ("team_strength", [python, str(SCRIPTS_DIR / "nba_team_strength.py")], os.getenv("OUT_PATH_TEAM_STRENGTH"), skip_if_exists),
            ("injuries", [python, str(SCRIPTS_DIR / "nba_injuries_pdf.py")], os.getenv("OUT_PATH_INJURIES"), skip_if_exists),
            ("features", [python, str(SCRIPTS_DIR / "nba_build_ready_context.py")], os.getenv("OUT_PATH_FEATURES"), skip_if_exists),
            ("pred", [python, str(SCRIPTS_DIR / "predicciones_nba.py")], os.getenv("OUT_TSV"), skip_if_exists),
        ]
    elif league == "nfl":
        steps = [
            ("fixtures", [python, str(SCRIPTS_DIR / "nfl_fetch_fixtures.py")], os.getenv("FIXTURES_PATH"), skip_if_exists),
            ("odds", [python, str(SCRIPTS_DIR / "nfl_fetch_odds.py")], os.getenv("OUT_PATH_ODDS"), skip_if_exists),
            ("team_strength", [python, str(SCRIPTS_DIR / "nfl_team_strength.py")], os.getenv("OUT_PATH_TEAM_STRENGTH"), skip_if_exists),
            ("injuries", [python, str(SCRIPTS_DIR / "nfl_injuries.py")], os.getenv("OUT_PATH_INJURIES"), skip_if_exists),
            ("features", [python, str(SCRIPTS_DIR / "nfl_build_ready_context.py")], os.getenv("OUT_PATH_FEATURES"), skip_if_exists),
            ("pred", [python, str(SCRIPTS_DIR / "predicciones_nfl.py")], os.getenv("OUT_TSV"), skip_if_exists),
        ]
    else:
        use_api_football = True
        futbol_pred = {
            "epl": str(SCRIPTS_DIR / "futbol_epl_predicciones.py"),
            "laliga": str(SCRIPTS_DIR / "futbol_laliga_predicciones.py"),
            "ligamx": str(SCRIPTS_DIR / "futbol_ligamx_predicciones.py"),
            "ligamxfemenil": str(SCRIPTS_DIR / "futbol_ligamxfemenil_predicciones.py"),
            "seriea": str(SCRIPTS_DIR / "futbol_seriea_predicciones.py"),
            "bundesliga": str(SCRIPTS_DIR / "futbol_bundesliga_predicciones.py"),
            "ligue1": str(SCRIPTS_DIR / "futbol_ligue1_predicciones.py"),
            "primeiraliga": str(SCRIPTS_DIR / "futbol_primeiraliga_predicciones.py"),
            "eredivisie": str(SCRIPTS_DIR / "futbol_eredivisie_predicciones.py"),
            "brasileirao": str(SCRIPTS_DIR / "futbol_brasileirao_predicciones.py"),
            "segundadivision": str(SCRIPTS_DIR / "futbol_segundadivision_predicciones.py"),
            "facup": str(SCRIPTS_DIR / "futbol_predicciones.py"),
        }.get(league, str(SCRIPTS_DIR / "futbol_predicciones.py"))
        if use_api_football:
            steps = [
                ("fixtures", [python, str(SCRIPTS_DIR / "futbol_fetch_fixtures_apifootball.py")], os.getenv("FIXTURES_PATH"), skip_if_exists),
                ("enriched", [python, str(SCRIPTS_DIR / "futbol_collect_enriched_apifootball.py")], os.getenv("OUT_PATH_ENRICHED"), skip_if_exists),
                ("features", [python, str(SCRIPTS_DIR / "futbol_build_features_apifootball.py")], os.getenv("OUT_PATH_FEATURES"), skip_if_exists),
                ("odds", [python, str(SCRIPTS_DIR / "futbol_fetch_odds_apifootball.py")], os.getenv("OUT_PATH_ODDS"), skip_if_exists),
                ("inputs_db", [python, str(SCRIPTS_DIR / "futbol_store_inputs_db.py")], None, False),
                ("pred", [python, futbol_pred], os.getenv("OUT_TSV"), skip_if_exists),
            ]
        else:
            steps = [
                ("fixtures", [python, "futbol_fetch_fixtures.py"], os.getenv("FIXTURES_PATH"), skip_if_exists),
                ("enriched", [python, "futbol_collect_enriched.py"], os.getenv("OUT_PATH_ENRICHED"), skip_if_exists),
                ("features", [python, "futbol_build_features_strong.py"], os.getenv("OUT_PATH_FEATURES"), skip_if_exists),
                ("odds", [python, "futbol_fetch_oddsapi_events.py"], os.getenv("OUT_PATH_ODDS"), skip_if_exists),
                ("pred", [python, futbol_pred], os.getenv("OUT_TSV"), skip_if_exists),
            ]

    for label, cmd, out_path, skip in steps:
        run_step(label, cmd, out_path, skip)
        if label == "fixtures":
            if _fixtures_empty(os.getenv("FIXTURES_PATH")):
                _log("[done] no fixtures for the selected day")
                return "no_fixtures"

    _log("[done] pipeline finished")
    return "ok"


if __name__ == "__main__":
    main()
