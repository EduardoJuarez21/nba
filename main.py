import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv


def _set_versioned_paths(day: str) -> None:
    safe_day = day.replace("/", "-")
    def out(subdir: str, name: str, ext: str) -> str:
        return str(Path("fuente") / subdir / f"{name}_{safe_day}.{ext}")

    os.environ["FIXTURES_PATH"] = out("fixtures", "epl_fixtures", "json")
    os.environ["OUT_PATH_ENRICHED"] = out("enriched", "epl_enriched", "json")
    os.environ["OUT_PATH_FEATURES"] = out("features", "epl_ready_context_strong", "json")
    os.environ["OUT_PATH_ODDS"] = out("odds", "epl_odds_ml_ou_bulk", "json")
    os.environ["OUT_PATH_PRED"] = out("predictions", "epl_predictions_with_odds", "json")
    os.environ["OUT_TSV"] = str(Path("out") / f"epl_picks_{safe_day}.tsv")
    os.environ["ODDS_PATH"] = os.environ["OUT_PATH_ODDS"]
    os.environ["CONTEXT_PATH"] = os.environ["OUT_PATH_FEATURES"]
    os.environ["ENRICHED_PATH"] = os.environ["OUT_PATH_ENRICHED"]


def run_step(label: str, args: list[str], output_path: str | None, skip_if_exists: bool) -> None:
    if skip_if_exists and output_path and Path(output_path).is_file():
        print(f"[skip] {label}: {output_path} exists")
        return
    print(f"[run] {label}: {' '.join(args)}")
    subprocess.run(args, check=True)


def main() -> None:
    env_path = Path(os.getenv("ENV_PATH", ".env"))
    if env_path.is_file():
        load_dotenv(env_path, override=False)

    day = os.getenv("DAY")
    if day:
        _set_versioned_paths(day)

    skip_if_exists = os.getenv("SKIP_IF_EXISTS", "false").lower() == "true"
    python = sys.executable or "python"
    steps = [
        ("fixtures", [python, "fetch_epl_fixtures.py"], os.getenv("FIXTURES_PATH"), skip_if_exists),
        ("enriched", [python, "collect_epl_enriched.py"], os.getenv("OUT_PATH_ENRICHED"), skip_if_exists),
        ("features", [python, "build_epl_features_strong.py"], os.getenv("OUT_PATH_FEATURES"), skip_if_exists),
        ("odds", [python, "fetch_oddsapi_epl_events.py"], os.getenv("OUT_PATH_ODDS"), skip_if_exists),
        ("pred", [python, "predicciones.py"], os.getenv("OUT_TSV"), skip_if_exists),
    ]

    for label, cmd, out_path, skip in steps:
        run_step(label, cmd, out_path, skip)

    print("[done] pipeline finished")


if __name__ == "__main__":
    main()
