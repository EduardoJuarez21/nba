import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv


def run_step(label: str, args: list[str]) -> None:
    print(f"[run] {label}: {' '.join(args)}")
    subprocess.run(args, check=True)


def main() -> None:
    env_path = Path(os.getenv("ENV_PATH", ".env"))
    if env_path.is_file():
        load_dotenv(env_path, override=True)

    python = sys.executable or "python"
    steps = [
        ("fixtures", [python, "generate_epl_fixtures.py"]),
        ("enriched", [python, "collect_epl_enriched.py"]),
        ("features", [python, "build_epl_features_strong.py"]),
        ("odds", [python, "fetch_oddsapi_epl_events.py"]),
        ("pred", [python, "predicciones.py"]),
    ]

    for label, cmd in steps:
        run_step(label, cmd)

    print("[done] pipeline finished")


if __name__ == "__main__":
    main()
