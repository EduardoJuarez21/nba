import os
from datetime import date
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv

ENV_PATH = Path(os.getenv("ENV_PATH", ".env"))
if ENV_PATH.is_file():
    load_dotenv(ENV_PATH, override=False)

NFL_TEAM_ABBR: Dict[str, str] = {
    "arizona cardinals": "ARI",
    "atlanta falcons": "ATL",
    "baltimore ravens": "BAL",
    "buffalo bills": "BUF",
    "carolina panthers": "CAR",
    "chicago bears": "CHI",
    "cincinnati bengals": "CIN",
    "cleveland browns": "CLE",
    "dallas cowboys": "DAL",
    "denver broncos": "DEN",
    "detroit lions": "DET",
    "green bay packers": "GB",
    "houston texans": "HOU",
    "indianapolis colts": "IND",
    "jacksonville jaguars": "JAX",
    "kansas city chiefs": "KC",
    "las vegas raiders": "LV",
    "los angeles chargers": "LAC",
    "los angeles rams": "LAR",
    "miami dolphins": "MIA",
    "minnesota vikings": "MIN",
    "new england patriots": "NE",
    "new orleans saints": "NO",
    "new york giants": "NYG",
    "new york jets": "NYJ",
    "philadelphia eagles": "PHI",
    "pittsburgh steelers": "PIT",
    "san francisco 49ers": "SF",
    "seattle seahawks": "SEA",
    "tampa bay buccaneers": "TB",
    "tennessee titans": "TEN",
    "washington commanders": "WAS",
}

NFL_TEAM_NAMES: Dict[str, str] = {v: k.title() for k, v in NFL_TEAM_ABBR.items()}


def normalize_team(name: str) -> str:
    return " ".join((name or "").lower().strip().split())


def team_abbr(name: str) -> str | None:
    return NFL_TEAM_ABBR.get(normalize_team(name))


def versioned_path(league: str, subdir: str, name: str, day: str) -> str:
    safe_day = day.replace("/", "-")
    return str(Path("fuente") / league / subdir / f"{name}_{safe_day}.json")


def resolve_nfl_season(day_str: str) -> int:
    try:
        day = date.fromisoformat(day_str)
    except Exception:
        raise SystemExit("DAY invalido, usa YYYY-MM-DD")
    season_start = day.year if day.month >= 6 else day.year - 1
    return season_start
