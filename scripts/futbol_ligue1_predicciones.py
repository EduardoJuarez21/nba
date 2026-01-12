import os

os.environ["LEAGUE"] = "ligue1"

# =========================
# Config (Ligue 1 hardcoded)
# =========================
# Note:
# - Tokens/URLs (Odds API, Football-Data, DB, Telegram) still come from .env.
# - Model rules for Ligue 1 are defined here (no env dependency).

LIGUE1_CONFIG = {
    "MAX_GOALS": 10,
    "SHRINK_K": 10.0,
    "H2H_WEIGHT": 0.20,
    "H2H_MIN_N": 6,
    "OU_LINES": [2.0, 2.5, 3.0],
    "ALLOWED_STATUS": ["SCHEDULED", "TIMED"],
    "ODDS_MIN": 1.30,
    "P_MIN": 0.50,
    "EV_MIN": 0.02,
    "P_MIN_ML": 0.50,
    "EV_MIN_ML": 0.03,
    "P_MIN_OU": 0.54,
    "EV_MIN_OU": 0.02,
    "ODDS_MAX_ML": 4.50,
    "EDGE_MAX": 0.20,
    "EV_MAX": 0.60,
    "MIN_GAMES_SPLIT": 6,
    "ANCHOR_TO_MARKET": True,
    "ANCHOR_K": 20.0,
    "REST_SHORT_DAYS": 3.0,
    "REST_PENALTY_PER_DAY": 0.06,
    "REST_PENALTY_MAX": 0.25,
    "INJURY_PENALTY_PER_PLAYER": 0.03,
    "INJURY_PENALTY_MAX": 0.20,
    "LINEUP_PENALTY_PER_MISSING": 0.04,
    "LINEUP_PENALTY_MAX": 0.20,
    "SHOTS_WEIGHT": 0.08,
    "POSSESSION_WEIGHT": 0.04,
    "CORNERS_WEIGHT": 0.03,
    "CARDS_WEIGHT": 0.03,
    "STAT_ADJ_MAX": 0.15,
    "ONE_PICK_PER_MATCH": False,
    "BETS_ONLY": False,
    "WRITE_NO_BET": True,
    "MATCH_TIME_TOL_MIN": 180,
}


def _set_default_env(key: str, value: str) -> None:
    if os.getenv(key) is None:
        os.environ[key] = value


def _set_ligue1_env() -> None:
    prefix = "LIGUE1_"
    for key, value in LIGUE1_CONFIG.items():
        env_key = f"{prefix}{key}"
        if isinstance(value, bool):
            _set_default_env(env_key, "1" if value else "0")
        elif isinstance(value, (int, float)):
            _set_default_env(env_key, str(value))
        elif isinstance(value, list):
            _set_default_env(env_key, ",".join(str(v) for v in value))
        else:
            _set_default_env(env_key, str(value))


_set_ligue1_env()

import futbol_predicciones as fp  # noqa: E402


if __name__ == "__main__":
    fp.main()
