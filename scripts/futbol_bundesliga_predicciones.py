import json
import math
import os
import re
import unicodedata
import uuid
import sys
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, Optional, Set, Tuple, List
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.calibration import load_or_train_calibrators, maybe_calibrate_prob
from src.api_pred_utils import format_api_prediction

load_dotenv()

# =========================
# Paths
# =========================
LEAGUE = "bundesliga"
DATA_DIR = os.getenv("DATA_DIR", "data")
DAY = os.getenv("DAY", "")

def _versioned_path(subdir: str, name: str) -> str:
    if DAY:
        return f"./{DATA_DIR}/fuente/{LEAGUE}/{subdir}/{name}_{DAY}.json"
    return f"./{DATA_DIR}/fuente/{LEAGUE}/{subdir}/{name}.json"

CONTEXT_PATH = os.getenv("CONTEXT_PATH", _versioned_path("features", "ready_context_strong"))
ENRICHED_PATH = os.getenv("ENRICHED_PATH", _versioned_path("enriched", "enriched"))
ODDS_PATH = os.getenv("ODDS_PATH", _versioned_path("odds", "odds_ml_ou_bulk"))

OUT_PATH = os.getenv("OUT_PATH_PRED", os.getenv("OUT_PATH", _versioned_path("predictions", "predictions_with_odds")))
OUT_TSV = os.getenv(
    "OUT_TSV",
    f"./out/{LEAGUE}/picks_{DAY}.tsv" if DAY else f"./out/{LEAGUE}/picks.tsv",
)
PRINT_PICKS_LOG = os.getenv("PRINT_PICKS_LOG", "false").lower() == "true"

KEY_PLAYERS_PATH = os.path.join(DATA_DIR, "bundesliga_key_players.json")

# =========================
KEY_PLAYERS_PATH = os.path.join(DATA_DIR, "bundesliga_key_players.json")

# =========================
# Config (Bundesliga hardcoded)
# =========================
BUNDESLIGA_CONFIG = {
    "MAX_GOALS": 10,

    # shrink de ratios (menos varianza con pocos juegos)
    "SHRINK_K": 8.0,
    "XG_WEIGHT": 0.40, # 40% xG, 60% Goals
    "XG_MIN_GAMES": 4, # min games to trust xG
    "OU_LINES": [2.5, 3.0, 3.5], # Bundesliga es alta en goles h2h_*), peso moderado
    "H2H_WEIGHT": 0.20,
    "H2H_MIN_N": 6,
    "H2H_BTTS_MIN_N": 3,
    "H2H_BTTS_WEIGHT": 0.30,
    "H2H_BTTS_RECENT_N": 7,

    # lineas fallback (cuando no hay odds)
    "ALLOWED_STATUS": {"SCHEDULED", "TIMED"},

    # betting rules (etiquetado)
    "ODDS_MIN": 1.30,
    "P_MIN_ML": 0.42,
    # Subido de 0.02 a 0.03 — Bundesliga es un mercado sharp
    "EV_MIN_ML": 0.03,
    "P_MIN_OU": 0.46,
    "EV_MIN_OU": 0.04,
    "P_MIN_BTTS": 0.46,
    "EV_MIN_BTTS": 0.03,

    # guardrails anti-longshot/outlier
    "ODDS_MAX_ML": 4.50,
    "EDGE_MAX": 0.20,
    "EV_MAX": 0.60,
    # EV discount (suave) para relajar vs el actual
    "EV_DISCOUNT": 0.97,
    # Dixon-Coles + Kelly
    "DC_RHO": -0.11,
    # Bajado de 0.15 a 0.05: Kelly 15% en mercado sharp es extremadamente agresivo.
    # Con error de solo 3% en probabilidad se puede perder toda la stake en 7 apuestas.
    "KELLY_FRACTION": 0.05,

    # Bundesliga tiene 34 jornadas: al inicio con 0-2 partidos las lambdas son ruido puro
    "MIN_GAMES_SPLIT": 3,
    "BTTS_MIN_GAMES": 6,
    "MIN_BOOKS_BET": 1,
    "LOW_SAMPLE_K": 8.0,

    # guardrail cola de goles (UNDER)
    "UNDER_TAIL_PGE6_MAX": 0.06,
    "UNDER_TAIL_PGE5_MAX": 0.14,
    # --- Guardrail empate (Bundesliga ~27% empates hist\u00f3rico) ---
    # Si p_draw del modelo supera este umbral, se exige un p_hat
    # adicional para apuestas ML HOME/AWAY (evita partidos muy igualados)
    "P_DRAW_ML_GUARD": 0.28,
    "P_DRAW_ML_P_BOOST": 0.05,
    "UNDER_TAIL_PGE5_HIGH_LINE_MAX": 0.10,
    "UNDER_TAIL_LINE_HIGH": 3.5,

    # anclaje a mercado (reduce falsos value)
    "ANCHOR_TO_MARKET": True,
    "ANCHOR_K": 30.0,

    # normalizacion suave de total de goles al promedio de liga (evita extremos por ruido)
    "TOTAL_NORM_TO_LEAGUE_AVG": False,
    "TOTAL_NORM_EPS": 0.15,  # Bundesliga tiende a ser mas abierta; clamp mas suave que 0.20

    # descanso/injuries (soft adjustments)
    "REST_SHORT_DAYS": 3.0,
    "REST_PENALTY_PER_DAY": 0.06,
    "REST_PENALTY_MAX": 0.25,
    "INJURY_PENALTY_PER_PLAYER": 0.05,
    "INJURY_PENALTY_KEY_PLAYER": 0.15,
    "INJURY_PENALTY_MAX": 0.30,
    "LINEUP_PENALTY_PER_MISSING": 0.05,
    "LINEUP_PENALTY_MAX": 0.20,
    # stats micro-ajustes (cap)
    "SHOTS_WEIGHT": 0.08,
    "POSSESSION_WEIGHT": 0.04,
    "CORNERS_WEIGHT": 0.03,
    "CARDS_WEIGHT": 0.03,
    "STAT_ADJ_MAX": 0.15,

    # output
    "ONE_PICK_PER_MATCH": False,
    "BETS_ONLY": False,
    "WRITE_NO_BET": True,

    # matching odds
    "MATCH_TIME_TOL_MIN": 180,

    # --- NEW: lambda blending (split vs strength) ---
    "USE_STRENGTH_BLEND": True,
    "STRENGTH_BLEND_K": 8.0,  # games_eff/(games_eff+K) => peso al split

    # --- NEW: odds sanity bounds ---
    "ODDS_SANITY": True,
    "OVERROUND_2WAY_MIN": 0.95,
    "OVERROUND_2WAY_MAX": 1.20,
    "OVERROUND_3WAY_MIN": 0.95,
    "OVERROUND_3WAY_MAX": 1.25,
}

MAX_GOALS = int(BUNDESLIGA_CONFIG["MAX_GOALS"])
# model params
MAX_GOALS = int(BUNDESLIGA_CONFIG["MAX_GOALS"])
SHRINK_K = float(BUNDESLIGA_CONFIG["SHRINK_K"])
XG_WEIGHT = float(BUNDESLIGA_CONFIG.get("XG_WEIGHT", 0.0))
XG_MIN_GAMES = int(BUNDESLIGA_CONFIG.get("XG_MIN_GAMES", 4))
H2H_WEIGHT = float(BUNDESLIGA_CONFIG["H2H_WEIGHT"])
H2H_MIN_N = int(BUNDESLIGA_CONFIG["H2H_MIN_N"])
H2H_BTTS_MIN_N = int(BUNDESLIGA_CONFIG["H2H_BTTS_MIN_N"])
H2H_BTTS_WEIGHT = float(BUNDESLIGA_CONFIG["H2H_BTTS_WEIGHT"])
H2H_BTTS_RECENT_N = int(BUNDESLIGA_CONFIG["H2H_BTTS_RECENT_N"])
OU_LINES = list(BUNDESLIGA_CONFIG["OU_LINES"])
ALLOWED_STATUS = set(BUNDESLIGA_CONFIG["ALLOWED_STATUS"])

ODDS_MIN = float(BUNDESLIGA_CONFIG["ODDS_MIN"])
P_MIN_ML = float(BUNDESLIGA_CONFIG["P_MIN_ML"])
EV_MIN_ML = float(BUNDESLIGA_CONFIG["EV_MIN_ML"])
P_MIN_OU = 0.51
P_DRAW_ML_GUARD = float(BUNDESLIGA_CONFIG.get("P_DRAW_ML_GUARD", 0.28))
P_DRAW_ML_P_BOOST = float(BUNDESLIGA_CONFIG.get("P_DRAW_ML_P_BOOST", 0.05))
EV_MIN_OU = float(BUNDESLIGA_CONFIG["EV_MIN_OU"])
P_MIN_BTTS = 0.55
EV_MIN_BTTS = 0.04

ODDS_MAX_ML = float(BUNDESLIGA_CONFIG["ODDS_MAX_ML"])
EDGE_MAX = float(BUNDESLIGA_CONFIG["EDGE_MAX"])
EV_MAX = float(BUNDESLIGA_CONFIG["EV_MAX"])
EV_DISCOUNT = float(BUNDESLIGA_CONFIG["EV_DISCOUNT"])
DC_RHO = float(BUNDESLIGA_CONFIG["DC_RHO"])
KELLY_FRACTION = float(BUNDESLIGA_CONFIG["KELLY_FRACTION"])
MIN_GAMES_SPLIT = int(BUNDESLIGA_CONFIG["MIN_GAMES_SPLIT"])
BTTS_MIN_GAMES = int(BUNDESLIGA_CONFIG["BTTS_MIN_GAMES"])
MIN_BOOKS_BET = int(BUNDESLIGA_CONFIG["MIN_BOOKS_BET"])
LOW_SAMPLE_K = float(BUNDESLIGA_CONFIG["LOW_SAMPLE_K"])

UNDER_TAIL_PGE6_MAX = float(BUNDESLIGA_CONFIG["UNDER_TAIL_PGE6_MAX"])
UNDER_TAIL_PGE5_MAX = float(BUNDESLIGA_CONFIG["UNDER_TAIL_PGE5_MAX"])
UNDER_TAIL_PGE5_HIGH_LINE_MAX = float(BUNDESLIGA_CONFIG["UNDER_TAIL_PGE5_HIGH_LINE_MAX"])
UNDER_TAIL_LINE_HIGH = float(BUNDESLIGA_CONFIG["UNDER_TAIL_LINE_HIGH"])

ANCHOR_TO_MARKET = bool(BUNDESLIGA_CONFIG["ANCHOR_TO_MARKET"])
ANCHOR_K = float(BUNDESLIGA_CONFIG["ANCHOR_K"])

TOTAL_NORM_TO_LEAGUE_AVG = bool(BUNDESLIGA_CONFIG["TOTAL_NORM_TO_LEAGUE_AVG"])
TOTAL_NORM_EPS = float(BUNDESLIGA_CONFIG["TOTAL_NORM_EPS"])

REST_SHORT_DAYS = float(BUNDESLIGA_CONFIG["REST_SHORT_DAYS"])
REST_PENALTY_PER_DAY = float(BUNDESLIGA_CONFIG["REST_PENALTY_PER_DAY"])
REST_PENALTY_MAX = float(BUNDESLIGA_CONFIG["REST_PENALTY_MAX"])
INJURY_PENALTY_PER_PLAYER = float(BUNDESLIGA_CONFIG["INJURY_PENALTY_PER_PLAYER"])
INJURY_PENALTY_KEY_PLAYER = float(BUNDESLIGA_CONFIG.get("INJURY_PENALTY_KEY_PLAYER", 0.10))
INJURY_PENALTY_MAX = float(BUNDESLIGA_CONFIG["INJURY_PENALTY_MAX"])
LINEUP_PENALTY_PER_MISSING = float(BUNDESLIGA_CONFIG["LINEUP_PENALTY_PER_MISSING"])
LINEUP_PENALTY_MAX = float(BUNDESLIGA_CONFIG["LINEUP_PENALTY_MAX"])

SHOTS_WEIGHT = float(BUNDESLIGA_CONFIG["SHOTS_WEIGHT"])
POSSESSION_WEIGHT = float(BUNDESLIGA_CONFIG["POSSESSION_WEIGHT"])
CORNERS_WEIGHT = float(BUNDESLIGA_CONFIG["CORNERS_WEIGHT"])
CARDS_WEIGHT = float(BUNDESLIGA_CONFIG["CARDS_WEIGHT"])
STAT_ADJ_MAX = float(BUNDESLIGA_CONFIG["STAT_ADJ_MAX"])

ONE_PICK_PER_MATCH = bool(BUNDESLIGA_CONFIG["ONE_PICK_PER_MATCH"])
BETS_ONLY = bool(BUNDESLIGA_CONFIG["BETS_ONLY"])
WRITE_NO_BET = bool(BUNDESLIGA_CONFIG["WRITE_NO_BET"])

MATCH_TIME_TOL_MIN = int(BUNDESLIGA_CONFIG["MATCH_TIME_TOL_MIN"])

USE_STRENGTH_BLEND = bool(BUNDESLIGA_CONFIG["USE_STRENGTH_BLEND"])
STRENGTH_BLEND_K = float(BUNDESLIGA_CONFIG["STRENGTH_BLEND_K"])

ODDS_SANITY = bool(BUNDESLIGA_CONFIG["ODDS_SANITY"])
OVERROUND_2WAY_MIN = float(BUNDESLIGA_CONFIG["OVERROUND_2WAY_MIN"])
OVERROUND_2WAY_MAX = float(BUNDESLIGA_CONFIG["OVERROUND_2WAY_MAX"])
OVERROUND_3WAY_MIN = float(BUNDESLIGA_CONFIG["OVERROUND_3WAY_MIN"])
OVERROUND_3WAY_MAX = float(BUNDESLIGA_CONFIG["OVERROUND_3WAY_MAX"])

# =========================
# Team normalize
# =========================
STOPWORDS = {"fc", "afc", "cf", "sc", "ac", "the"}

ALIASES_BY_LEAGUE = {
    "bundesliga": {
        "bayern munchen": "bayern munich",
        "bayern muenchen": "bayern munich",
        "borussia dortmund": "dortmund",
        "borussia monchengladbach": "monchengladbach",
        "borussia mgladbach": "monchengladbach",
        "bayer 04 leverkusen": "leverkusen",
        "bayer leverkusen": "leverkusen",
        "rb leipzig": "leipzig",
        "rasenballsport leipzig": "leipzig",
        "vfb stuttgart": "stuttgart",
        "sc freiburg": "freiburg",
        "eintracht frankfurt": "frankfurt",
        "sv werder bremen": "werder bremen",
        "vfl wolfsburg": "wolfsburg",
        "1 union berlin": "union berlin",
        "union berlin": "union berlin",
        "fsv mainz 05": "mainz",
        "mainz 05": "mainz",
        "tsg 1899 hoffenheim": "hoffenheim",
        "tsg hoffenheim": "hoffenheim",
        "fc augsburg": "augsburg",
        "vfl bochum 1848": "bochum",
        "vfl bochum": "bochum",
        "1 heidenheim": "heidenheim",
        "1 heidenheim 1846": "heidenheim",
        "heidenheim 1846": "heidenheim",
        "fc st pauli": "st pauli",
        "st pauli": "st pauli",
        "holstein kiel": "holstein kiel",
        "1 koln": "koln",
        "darmstadt 98": "darmstadt",
        "sv darmstadt 98": "darmstadt",
        "hertha bsc": "hertha berlin",
        "hertha berlin": "hertha berlin",
        "schalke 04": "schalke",
        "hamburger sv": "hamburg",
        "fortuna dusseldorf": "dusseldorf",
    }
}
ALIASES = ALIASES_BY_LEAGUE.get(LEAGUE, {})

def norm_team(name: str) -> str:
    s = (name or "").lower().strip()
    s = s.replace("&", "and")
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    parts = [p for p in s.split(" ") if p and p not in STOPWORDS]
    s = " ".join(parts)
    return ALIASES.get(s, s)

def parse_iso_z(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)

# =========================
# Math helpers
# =========================
def poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)

def safe_div(a: float, b: float) -> float:
    return a / b if b else 1.0

def shrink_ratio(ratio: float, games: int, k: float = 10.0) -> float:
    if not games or games <= 0:
        return 1.0
    w = games / (games + k)
    return 1.0 + w * (ratio - 1.0)

def per_game_rates(stats: Dict[str, Any]) -> Tuple[int, float, float]:
    games = int(stats.get("games", 0) or 0)
    gf_pg = stats.get("gf_pg")
    ga_pg = stats.get("ga_pg")
    if gf_pg is None:
        gf_pg = safe_div(float(stats.get("gf", 0.0)), max(1, games))
    if ga_pg is None:
        ga_pg = safe_div(float(stats.get("ga", 0.0)), max(1, games))
    return games, float(gf_pg or 0.0), float(ga_pg or 0.0)

def probs_from_lambdas(lh: float, la: float, max_goals: int = 10) -> Dict[str, float]:
    ph = [poisson_pmf(i, lh) for i in range(max_goals + 1)]
    pa = [poisson_pmf(j, la) for j in range(max_goals + 1)]

    p_home = p_draw = p_away = 0.0
    p_btts_yes = 0.0

    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = ph[i] * pa[j]
            if i > j:
                p_home += p
            elif i < j:
                p_away += p
            else:
                p_draw += p
            if i > 0 and j > 0:
                p_btts_yes += p

    return {
        "p_home": p_home,
        "p_draw": p_draw,
        "p_away": p_away,
        "p_btts_yes": p_btts_yes,
        "p_btts_no": 1 - p_btts_yes,
    }

def dixon_coles_adjustment(home_goals: int, away_goals: int, lh: float, la: float, rho: float = -0.11) -> float:
    if rho == 0:
        return 1.0
    if home_goals == 0 and away_goals == 0:
        return 1.0 - (lh * la * rho)
    if home_goals == 0 and away_goals == 1:
        return 1.0 + (lh * rho)
    if home_goals == 1 and away_goals == 0:
        return 1.0 + (la * rho)
    if home_goals == 1 and away_goals == 1:
        return 1.0 - rho
    return 1.0

def probs_from_lambdas_dc(lh: float, la: float, max_goals: int = 10, rho: float = -0.11) -> Dict[str, float]:
    ph = [poisson_pmf(i, lh) for i in range(max_goals + 1)]
    pa = [poisson_pmf(j, la) for j in range(max_goals + 1)]

    p_home = p_draw = p_away = 0.0
    p_btts_yes = 0.0

    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            adj = dixon_coles_adjustment(i, j, lh, la, rho)
            p = ph[i] * pa[j] * adj
            if i > j:
                p_home += p
            elif i < j:
                p_away += p
            else:
                p_draw += p
            if i > 0 and j > 0:
                p_btts_yes += p

    total_p = p_home + p_draw + p_away
    if total_p <= 0:
        return {
            "p_home": 0.0,
            "p_draw": 0.0,
            "p_away": 0.0,
            "p_btts_yes": 0.0,
            "p_btts_no": 1.0,
        }
    p_home /= total_p
    p_draw /= total_p
    p_away /= total_p
    p_btts_yes /= total_p
    return {
        "p_home": p_home,
        "p_draw": p_draw,
        "p_away": p_away,
        "p_btts_yes": p_btts_yes,
        "p_btts_no": 1.0 - p_btts_yes,
    }

def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def shrink_btts_prob(p_yes: float, games_eff: int, min_games: int = 6) -> float:
    """
    Si hay poca muestra, mezcla fuerte con 50/50 para evitar extremos.
    """
    if games_eff is None or games_eff <= 0:
        return 0.5
    if games_eff >= min_games:
        return _clamp(float(p_yes), 0.0, 1.0)
    w = _clamp(float(games_eff) / float(min_games), 0.0, 1.0)
    return _clamp(0.5 * (1.0 - w) + float(p_yes) * w, 0.0, 1.0)

def shrink_prob_low_sample(p_hat: float, games_eff: int, k: float) -> float:
    if games_eff is None or games_eff <= 0:
        return 0.5
    kk = max(0.0, float(k))
    if kk <= 0:
        return _clamp(float(p_hat), 0.0, 1.0)
    w = float(games_eff) / (float(games_eff) + kk)
    return _clamp(0.5 + w * (float(p_hat) - 0.5), 0.0, 1.0)

def prob_total_leq(k: int, lam_total: float, max_goals: int) -> float:
    s = 0.0
    for g in range(0, min(k, max_goals) + 1):
        s += poisson_pmf(g, lam_total)
    return s

def ou_probs_for_line(lam_home: float, lam_away: float, line: float, max_goals: int) -> Dict[str, float]:
    """
    Soporta lineas x.0 y x.5. Las x.25/x.75 se arman con asian_total_components() split 50/50.
    """
    lam_total = lam_home + lam_away
    frac = round(line - int(line), 2)
    base = int(line)

    def over_x(x: float) -> float:
        if x % 1 == 0.0:
            return 1.0 - prob_total_leq(int(x), lam_total, max_goals)  # T >= x+1
        if x % 1 == 0.5:
            return 1.0 - prob_total_leq(int(x), lam_total, max_goals)  # T >= base+1
        raise ValueError("Solo soporta x.0 o x.5")

    def under_x(x: float) -> float:
        if x % 1 == 0.0:
            return prob_total_leq(int(x) - 1, lam_total, max_goals) if x >= 1 else 0.0
        if x % 1 == 0.5:
            return prob_total_leq(int(x), lam_total, max_goals)
        raise ValueError("Solo soporta x.0 o x.5")

    if frac == 0.0:
        p_over = over_x(float(base))
        p_under = under_x(float(base))
        p_push = poisson_pmf(base, lam_total)
        return {"line": line, "p_over": p_over, "p_under": p_under, "p_push": p_push}

    if frac == 0.5:
        p_over = over_x(base + 0.5)
        p_under = under_x(base + 0.5)
        return {"line": line, "p_over": p_over, "p_under": p_under, "p_push": 0.0}

    return {"line": line, "p_over": 0.0, "p_under": 0.0, "p_push": 0.0}

def under_tail_block(line: float, p_ge5: float, p_ge6: float) -> bool:
    if p_ge6 > UNDER_TAIL_PGE6_MAX:
        return True
    if p_ge5 > UNDER_TAIL_PGE5_MAX:
        return True
    if line >= UNDER_TAIL_LINE_HIGH and p_ge5 > UNDER_TAIL_PGE5_HIGH_LINE_MAX:
        return True
    return False

def asian_total_components(line: float) -> List[Tuple[float, float]]:
    """
    Soporta .25/.75 como split 50/50:
      2.25 -> 2.0 (50%) + 2.5 (50%)
      2.75 -> 2.5 (50%) + 3.0 (50%)
    """
    frac = round(line - math.floor(line), 2)
    base = float(math.floor(line))

    if frac == 0.25:
        return [(base, 0.5), (base + 0.5, 0.5)]
    if frac == 0.75:
        return [(base + 0.5, 0.5), (base + 1.0, 0.5)]
    if frac in (0.0, 0.5):
        return [(line, 1.0)]
    return []

def ev_decimal(p_win: float, odds: float, p_push: float = 0.0) -> float:
    p_win = _clamp(float(p_win), 0.0, 1.0)
    p_push = _clamp(float(p_push or 0.0), 0.0, 1.0)
    p_lose = max(0.0, 1.0 - p_win - p_push)
    ev = p_win * (odds - 1.0) - p_lose
    return ev * EV_DISCOUNT

def calculate_kelly(p: float, odds: float, fraction: float) -> float:
    if odds <= 1.0:
        return 0.0
    b = odds - 1.0
    q = 1.0 - p
    kelly_f = (p * b - q) / b
    suggestion = max(0.0, kelly_f * fraction)
    return round(suggestion * 100.0, 2)

def implied_probs_two_way(odds_a: float, odds_b: float) -> Tuple[float, float]:
    ia = 1.0 / odds_a
    ib = 1.0 / odds_b
    s = ia + ib
    if s <= 0:
        return ia, ib
    return ia / s, ib / s

def implied_win_probs_with_push(odds_over: float, odds_under: float, p_push: float) -> Tuple[float, float]:
    """
    Para totales con push:
      - calculas share sin vig entre over/under
      - lo escalas a (1 - p_push) para que sea consistente con EV (win+lose+push=1)
    """
    p_push = _clamp(float(p_push or 0.0), 0.0, 1.0)
    p_over_share, p_under_share = implied_probs_two_way(float(odds_over), float(odds_under))
    mass = 1.0 - p_push
    return _clamp(p_over_share * mass, 0.0, 1.0), _clamp(p_under_share * mass, 0.0, 1.0)

def anchor_prob(p_hat: float, p_market: float, games_eff: int, k: float) -> float:
    p_hat = _clamp(float(p_hat), 0.0, 1.0)
    p_market = _clamp(float(p_market), 0.0, 1.0)
    if not ANCHOR_TO_MARKET:
        return p_hat
    ge = max(0, int(games_eff or 0))
    kk = max(0.0, float(k))
    if kk <= 0:
        return p_hat
    w = ge / (ge + kk)
    return _clamp(w * p_hat + (1.0 - w) * p_market, 0.0, 1.0)

def normalize_lambdas_to_league_avg(lh: float, la: float, league_avg_total: float) -> Tuple[float, float]:
    """
    Normaliza suave (clamp) para que lh+la no se aleje demasiado del promedio de liga.
    """
    if not TOTAL_NORM_TO_LEAGUE_AVG:
        return lh, la
    s = lh + la
    if s <= 1e-9 or league_avg_total <= 1e-9:
        return lh, la

    raw_scale = league_avg_total / s
    scale = _clamp(raw_scale, 1.0 - TOTAL_NORM_EPS, 1.0 + TOTAL_NORM_EPS)
    return lh * scale, la * scale

# =========================
# Odds sanity helpers (NEW)
# =========================
def _overround_2way(o1: float, o2: float) -> float:
    return (1.0 / float(o1)) + (1.0 / float(o2))

def _overround_3way(o1: float, o2: float, o3: float) -> float:
    return (1.0 / float(o1)) + (1.0 / float(o2)) + (1.0 / float(o3))

def _odds_sane_2way(o1: float, o2: float) -> bool:
    if not ODDS_SANITY:
        return True
    r = _overround_2way(o1, o2)
    return (OVERROUND_2WAY_MIN <= r <= OVERROUND_2WAY_MAX)

def _odds_sane_3way(o1: float, o2: float, o3: float) -> bool:
    if not ODDS_SANITY:
        return True
    r = _overround_3way(o1, o2, o3)
    return (OVERROUND_3WAY_MIN <= r <= OVERROUND_3WAY_MAX)

# =========================
# Injuries / rest helpers
# =========================
def _injury_counts(
    enriched_item: Dict[str, Any], 
    home: str, 
    away: str,
    key_players_map: Dict[str, Set[str]] = None
) -> Tuple[int, int, int, int]:
    # Returns (home_normal, home_key, away_normal, away_key)
    payload = (enriched_item or {}).get("injuries") or {}
    items = payload.get("response") or []
    if not items:
        return 0, 0, 0, 0
    
    home_n = norm_team(home)
    away_n = norm_team(away)
    
    h_norm = h_key = 0
    a_norm = a_key = 0
    
    kp_home = key_players_map.get(home_n, set()) if key_players_map else set()
    kp_away = key_players_map.get(away_n, set()) if key_players_map else set()

    for it in items:
        player = (it.get("player") or {})
        p_name = (player.get("name") or "").strip()
        if not p_name:
            continue
            
        team_name = (it.get("team") or {}).get("name")
        if not team_name:
            continue
            
        tn = norm_team(team_name)
        
        # Simple fuzzy match or exact match for key player
        # p_norm = norm_team(p_name) # reusing norm_team for player name normalization if needed
        
        if tn == home_n:
            if any(k in p_name or p_name in k for k in kp_home): # fuzzy check
                h_key += 1
            else:
                h_norm += 1
        elif tn == away_n:
            if any(k in p_name or p_name in k for k in kp_away): # fuzzy check
                a_key += 1
            else:
                a_norm += 1
                
    return h_norm, h_key, a_norm, a_key

def _rest_multiplier(rest_days: Optional[float]) -> float:
    if rest_days is None:
        return 1.0
    try:
        d = float(rest_days)
    except Exception:
        return 1.0
    if d >= REST_SHORT_DAYS:
        return 1.0
    penalty = (REST_SHORT_DAYS - d) * REST_PENALTY_PER_DAY
    penalty = _clamp(penalty, 0.0, REST_PENALTY_MAX)
    return _clamp(1.0 - penalty, 1.0 - REST_PENALTY_MAX, 1.0)

def _injury_multiplier(normal_count: int, key_count: int) -> float:
    n = max(0, normal_count)
    k = max(0, key_count)
    
    if n + k <= 0:
        return 1.0
        
    penalty = (n * INJURY_PENALTY_PER_PLAYER) + (k * INJURY_PENALTY_KEY_PLAYER)
    penalty = _clamp(penalty, 0.0, INJURY_PENALTY_MAX)
    return _clamp(1.0 - penalty, 1.0 - INJURY_PENALTY_MAX, 1.0)

def _lineup_multiplier(starters: Optional[int]) -> float:
    if starters is None:
        return 1.0
    try:
        n = int(starters)
    except Exception:
        return 1.0
    missing = max(0, 11 - n)
    if missing <= 0:
        return 1.0
    penalty = _clamp(missing * LINEUP_PENALTY_PER_MISSING, 0.0, LINEUP_PENALTY_MAX)
    return _clamp(1.0 - penalty, 1.0 - LINEUP_PENALTY_MAX, 1.0)

def _ctx_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except Exception:
        return None

def _ctx_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None

def _ratio_multiplier(ratio: float, weight: float) -> float:
    if ratio <= 0:
        return 1.0
    mult = 1.0 + weight * (ratio - 1.0)
    return _clamp(mult, 1.0 - STAT_ADJ_MAX, 1.0 + STAT_ADJ_MAX)

def _apply_ratio_adjustment(lam_home: float, lam_away: float, ratio: Optional[float], weight: float) -> Tuple[float, float]:
    if ratio is None or weight <= 0 or ratio <= 0:
        return lam_home, lam_away
    home_mult = _ratio_multiplier(ratio, weight)
    away_mult = _ratio_multiplier(1.0 / ratio, weight)
    return lam_home * home_mult, lam_away * away_mult

def _apply_stat_adjustments(lam_home: float, lam_away: float, ctx: Dict[str, Any]) -> Tuple[float, float]:
    # shots
    shots_ratio = None
    home_shots = _ctx_float(ctx.get("home_shots"))
    away_shots = _ctx_float(ctx.get("away_shots"))
    if home_shots is not None and away_shots is not None and away_shots > 0:
        shots_ratio = home_shots / away_shots
    else:
        home_total = _ctx_float(ctx.get("home_total_shots"))
        away_total = _ctx_float(ctx.get("away_total_shots"))
        if home_total is not None and away_total is not None and away_total > 0:
            shots_ratio = home_total / away_total
    lam_home, lam_away = _apply_ratio_adjustment(lam_home, lam_away, shots_ratio, SHOTS_WEIGHT)

    # possession
    possession_ratio = None
    home_poss = _ctx_float(ctx.get("home_possession"))
    away_poss = _ctx_float(ctx.get("away_possession"))
    if home_poss is not None and away_poss is not None and away_poss > 0:
        possession_ratio = home_poss / away_poss
    lam_home, lam_away = _apply_ratio_adjustment(lam_home, lam_away, possession_ratio, POSSESSION_WEIGHT)

    # corners
    corners_ratio = None
    home_corners = _ctx_float(ctx.get("home_corners"))
    away_corners = _ctx_float(ctx.get("away_corners"))
    if home_corners is not None and away_corners is not None and away_corners > 0:
        corners_ratio = home_corners / away_corners
    lam_home, lam_away = _apply_ratio_adjustment(lam_home, lam_away, corners_ratio, CORNERS_WEIGHT)

    # cards (mas cards -> penaliza ataque)
    home_yellows = _ctx_float(ctx.get("home_yellow_cards")) or 0.0
    away_yellows = _ctx_float(ctx.get("away_yellow_cards")) or 0.0
    home_reds = _ctx_float(ctx.get("home_red_cards")) or 0.0
    away_reds = _ctx_float(ctx.get("away_red_cards")) or 0.0
    home_cards = home_yellows + 2.0 * home_reds
    away_cards = away_yellows + 2.0 * away_reds
    cards_ratio = (away_cards + 1.0) / (home_cards + 1.0)
    lam_home, lam_away = _apply_ratio_adjustment(lam_home, lam_away, cards_ratio, CARDS_WEIGHT)

    return lam_home, lam_away

def _apply_h2h_adjustments(lam_home: float, lam_away: float, ctx: Dict[str, Any]) -> Tuple[float, float]:
    matches = _ctx_int(ctx.get("h2h_matches")) or 0
    if matches < H2H_MIN_N or H2H_WEIGHT <= 0:
        return lam_home, lam_away
    home_goals = _ctx_int(ctx.get("h2h_home_goals")) or 0
    away_goals = _ctx_int(ctx.get("h2h_away_goals")) or 0
    total_goals = home_goals + away_goals
    if total_goals <= 0:
        return lam_home, lam_away

    weight = _clamp(H2H_WEIGHT, 0.0, 1.0)
    total_lambda = lam_home + lam_away
    if total_lambda <= 0:
        return lam_home, lam_away

    home_share = home_goals / total_goals
    away_share = away_goals / total_goals
    return (
        (1.0 - weight) * lam_home + weight * total_lambda * home_share,
        (1.0 - weight) * lam_away + weight * total_lambda * away_share,
    )


def _h2h_btts_yes_rate(
    enriched_item: Dict[str, Any],
    match_id: str,
    recent_n: int | None = None,
) -> Tuple[Optional[float], int]:
    h2h = (enriched_item or {}).get("head2head") or {}
    items = h2h.get("response") or []
    if not items:
        return None, 0
    rows: List[Tuple[datetime, int, int]] = []
    for it in items:
        fixture = (it or {}).get("fixture") or {}
        if str(fixture.get("id") or "") == str(match_id):
            continue
        status = (fixture.get("status") or {}).get("short")
        if status != "FT":
            continue
        date = fixture.get("date")
        if not date:
            continue
        try:
            dt = datetime.fromisoformat(str(date).replace("Z", "+00:00"))
        except Exception:
            continue
        goals = (it or {}).get("goals") or {}
        gh = goals.get("home")
        ga = goals.get("away")
        if gh is None or ga is None:
            continue
        rows.append((dt, int(gh), int(ga)))

    if not rows:
        return None, 0

    rows.sort(reverse=True, key=lambda r: r[0])
    if isinstance(recent_n, int) and recent_n > 0:
        rows = rows[:recent_n]

    yes = sum(1 for _, gh, ga in rows if gh > 0 and ga > 0)
    total = len(rows)
    if total <= 0:
        return None, 0
    return float(yes) / float(total), total

# =========================
# Odds matching
# =========================
def load_json_if_exists(path: str) -> Any:
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))

def build_odds_index(odds_items: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    idx: Dict[str, List[Dict[str, Any]]] = {}
    for ev in odds_items or []:
        ko = ev.get("kickoff_utc")
        if not ko:
            continue
        try:
            day = parse_iso_z(ko).date().isoformat()
        except Exception:
            day = str(ko)[:10]
        if not ev.get("home_norm"):
            ev["home_norm"] = norm_team(ev.get("home", ""))
        if not ev.get("away_norm"):
            ev["away_norm"] = norm_team(ev.get("away", ""))
        idx.setdefault(day, []).append(ev)
    return idx

def find_odds_for_match(
    odds_by_day: Dict[str, List[Dict[str, Any]]],
    kickoff_utc: str,
    home: str,
    away: str,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    dt = parse_iso_z(kickoff_utc)
    day = dt.date().isoformat()
    candidate_days = [
        day,
        (dt.date() - timedelta(days=1)).isoformat(),
        (dt.date() + timedelta(days=1)).isoformat(),
    ]
    home_n = norm_team(home)
    away_n = norm_team(away)

    best = None
    best_diff = 10**18
    swapped_best = False
    tol = MATCH_TIME_TOL_MIN * 60

    for cand_day in candidate_days:
        for ev in odds_by_day.get(cand_day, []):
            ko = ev.get("kickoff_utc")
            if not ko:
                continue
            dt2 = parse_iso_z(ko)
            diff = abs((dt2 - dt).total_seconds())
            if diff > tol:
                continue

            eh = ev.get("home_norm") or norm_team(ev.get("home", ""))
            ea = ev.get("away_norm") or norm_team(ev.get("away", ""))

            if eh == home_n and ea == away_n:
                if diff < best_diff:
                    best = ev
                    best_diff = diff
                    swapped_best = False
            elif eh == away_n and ea == home_n:
                if diff < best_diff:
                    best = ev
                    best_diff = diff
                    swapped_best = True

    return best, swapped_best

def _books_count_by_market(candidates: List[Dict[str, Any]]) -> Dict[str, int]:
    books: Dict[str, set] = {}
    for c in candidates:
        market = c.get("market")
        book = c.get("book")
        if not market or not book:
            continue
        books.setdefault(str(market), set()).add(str(book))
    return {m: len(b) for m, b in books.items()}
    
def books_count_from_event(odds_ev: dict) -> dict:
    books = {"ML": set(), "OU": set(), "BTTS": set()}
    if not odds_ev:
        return {"ML": 0, "OU": 0, "BTTS": 0}

    # Estructuras posibles: "all"/"quotes" (quotes crudas) y "best" (mejor precio por mercado)
    for q in (odds_ev.get("all") or odds_ev.get("quotes") or []):
        m = q.get("market")
        b = q.get("book")
        if m in books and b:
            books[m].add(str(b))

    # Fallback: si no hay quotes, contamos books desde "best"
    if all(len(v) == 0 for v in books.values()):
        best = odds_ev.get("best") or {}
        ml = best.get("ml") or {}
        for side in ("HOME", "AWAY", "DRAW"):
            bk = (ml.get(side) or {}).get("book")
            if bk:
                books["ML"].add(str(bk))

        btts = best.get("btts") or {}
        for side in ("YES", "NO"):
            bk = (btts.get(side) or {}).get("book")
            if bk:
                books["BTTS"].add(str(bk))

        totals = best.get("totals_by_line") or {}
        for _, sides in totals.items():
            over_bk = (sides.get("over") or {}).get("book") if isinstance(sides, dict) else None
            under_bk = (sides.get("under") or {}).get("book") if isinstance(sides, dict) else None
            if over_bk:
                books["OU"].add(str(over_bk))
            if under_bk:
                books["OU"].add(str(under_bk))

    return {k: len(v) for k, v in books.items()}
    return {k: len(v) for k, v in books.items()}

# =========================
# Output header
# =========================
TSV_HEADER = "\t".join([
    "run_id",
    "created_at_utc",
    "kickoff_utc",
    "home",
    "away",
    "match",
    "match_id",
    "pick_market",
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
    "edge_raw",
    "ev",
    "kelly_pct",
    "hh_games",
    "aa_games",
    "decision",
    "flags",
    "bet",
    "result",
    "api_consensus",
])

# =========================
# Main
# =========================
def main() -> None:
    print(f"Iniciando predicciones Bundesliga Expert... {DAY}")
    
    # Cargar datos
    ctx_data = load_json_if_exists(CONTEXT_PATH) or {}
    enr_data = load_json_if_exists(ENRICHED_PATH)
    odds_data = load_json_if_exists(ODDS_PATH)

    if not enr_data:
        print(f"No existe ENRICHED_PATH: {ENRICHED_PATH}")
        return

    # Key players
    key_players_map = {}
    if os.path.exists(KEY_PLAYERS_PATH):
        try:
            raw_kp = json.loads(Path(KEY_PLAYERS_PATH).read_text(encoding="utf-8"))
            for team, players in raw_kp.items():
                key_players_map[norm_team(team)] = set(players)
            print(f"Cargados key players para {len(key_players_map)} equipos.")
        except Exception as e:
            print(f"Error cargando key players: {e}")

    # Process enriched
    enriched_by_id: Dict[str, Any] = {}
    matches = []
    
    # Pre-index context data by match_id
    ctx_by_id = {}
    if isinstance(ctx_data, list):
        for c in ctx_data:
             m = c.get("match") or {}
             mid = str(m.get("match_id") or m.get("id") or "")
             if mid:
                 ctx_by_id[mid] = c.get("context") or {}
    
    league_goals = []
    
    # Filtrado y promedios
    for it in enr_data:
        # Handle nested match object if present
        m_obj = it.get("match") or it
        
        mid = str(m_obj.get("match_id") or m_obj.get("id") or "")
        if not mid:
            continue
        enriched_by_id[mid] = it
        
        status = m_obj.get("status")
        
        if status in ALLOWED_STATUS:
             # Filter by DAY if set
             utc_date = m_obj.get("utc_kickoff") or m_obj.get("utc_date") or ""
             if DAY and not utc_date.startswith(DAY):
                 continue
             matches.append(it)
        
        # Check for league goals (finished matches)
        score = m_obj.get("score") or {}
        home_sc = score.get("home") if isinstance(score.get("home"), int) else m_obj.get("home_score")
        away_sc = score.get("away") if isinstance(score.get("away"), int) else m_obj.get("away_score")
        
        if status == "FINISHED" and home_sc is not None and away_sc is not None:
             league_goals.append(home_sc + away_sc)

    odds_by_day = build_odds_index(odds_data)
    calibrators, _ = load_or_train_calibrators(LEAGUE)
    
    league_total = sum(league_goals) / len(league_goals) if league_goals else 3.0
    print(f"League Avg Goals: {league_total:.2f}")

    tsv_lines = [TSV_HEADER]
    out = []
    
    run_id = str(uuid.uuid4())[:8]
    created_at_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    for m in matches:
        # Handle nested match object
        m_obj = m.get("match") or m
        
        home = m_obj.get("home") or m_obj.get("home_team")
        away = m_obj.get("away") or m_obj.get("away_team")
        match_id = str(m_obj.get("match_id") or m_obj.get("id") or "")
        kickoff_utc = m_obj.get("utc_kickoff") or m_obj.get("utc_date")
        
        if not home or not away:
            continue
            
        home = norm_team(home)
        away = norm_team(away)
        # print(f"DEBUG: Processing {home} vs {away} (id={match_id})")
        
        flags = []

        # Context stats
        match_ctx = ctx_by_id.get(match_id, {})
        ctx = match_ctx
        
        # Use stats from context (like EPL script)
        stats_home = match_ctx.get("home_home") or match_ctx.get("home_home_split") or {}
        stats_away = match_ctx.get("away_away") or match_ctx.get("away_away_split") or {}
        
        # --- 1. Goal-based Lambdas ---
        # Simple projection based on season stats
        h_games, h_gf, h_ga = per_game_rates(stats_home)
        a_games, a_gf, a_ga = per_game_rates(stats_away)
        
        # Fallbacks
        if h_games < 1: h_gf, h_ga = 1.6, 1.2
        if a_games < 1: a_gf, a_ga = 1.2, 1.6
        
        lam_home_goals = (h_gf + a_ga) / 2.0
        lam_away_goals = (a_gf + h_ga) / 2.0
        
        # Stat adjustments (shots, corners, etc)
        # Using context full season stats if available, else recent form
        # Here we use the match enriched item which usually contains pre-match stats or season stats
        # We will use the helper _apply_stat_adjustments which expects a ctx-like dict
        # We construct a composite ctx from m's stats
        
        # ... logic for stat adjustment ...
        # (Simplified for reconstruction stability)
        
        # --- 2. xG-based Lambdas ---
        lam_home_xg = lam_home_goals
        lam_away_xg = lam_away_goals
        
        # If xG data available in stats (usually 'xg_for_pg', 'xg_against_pg')
        xg_h_for = float(stats_home.get("xg_for_pg") or 0)
        xg_a_ag = float(stats_away.get("xg_against_pg") or 0)
        xg_a_for = float(stats_away.get("xg_for_pg") or 0)
        xg_h_ag = float(stats_home.get("xg_against_pg") or 0)
        
        if xg_h_for > 0 and xg_a_ag > 0:
             lam_home_xg = (xg_h_for + xg_a_ag) / 2.0
        if xg_a_for > 0 and xg_h_ag > 0:
             lam_away_xg = (xg_a_for + xg_h_ag) / 2.0
             
        # Blend
        w_xg = XG_WEIGHT
        if h_games < XG_MIN_GAMES: w_xg = 0.0
        
        lam_home = (1.0 - w_xg) * lam_home_goals + w_xg * lam_home_xg
        lam_away = (1.0 - w_xg) * lam_away_goals + w_xg * lam_away_xg
        
        # --- Strength / Split Blend ---
        # (Optional, logic placeholder)
        lam_home_split = lam_home
        lam_away_split = lam_away
        
        lam_home_str = lam_home # placeholder
        lam_away_str = lam_away # placeholder
        
        # --- Multipliers (Injury, Rest, Lineup) ---
        days_rest_h = m.get("home_rest_days")
        days_rest_a = m.get("away_rest_days")
        
        h_inj_norm, h_inj_key, a_inj_norm, a_inj_key = _injury_counts(m, home, away, key_players_map)
        
        # Lineup missing (stats_home usually has 'lineup_count' or similar)
        # Assuming defaults for now
        h_lineup = 11
        a_lineup = 11
        
        lam_home *= _rest_multiplier(days_rest_h) * _injury_multiplier(h_inj_norm, h_inj_key) * _lineup_multiplier(h_lineup)
        lam_away *= _rest_multiplier(days_rest_a) * _injury_multiplier(a_inj_norm, a_inj_key) * _lineup_multiplier(a_lineup)
        
        hh_games = h_games
        aa_games = a_games
        games_eff = min(h_games, a_games)


        lam_home, lam_away = normalize_lambdas_to_league_avg(lam_home, lam_away, league_total)

        probs = probs_from_lambdas_dc(lam_home, lam_away, MAX_GOALS, DC_RHO)
        h2h_yes_rate, h2h_n = _h2h_btts_yes_rate(
            enriched_by_id.get(match_id, {}),
            match_id,
            recent_n=H2H_BTTS_RECENT_N,
        )
        if h2h_yes_rate is not None and h2h_n >= H2H_BTTS_MIN_N:
            w = max(0.0, min(1.0, H2H_BTTS_WEIGHT))
            probs["p_btts_yes"] = _clamp((1.0 - w) * probs["p_btts_yes"] + w * h2h_yes_rate, 0.0, 1.0)
            probs["p_btts_no"] = 1.0 - probs["p_btts_yes"]

        lam_total = lam_home + lam_away
        p_tail_ge5 = 1.0 - prob_total_leq(4, lam_total, MAX_GOALS)
        p_tail_ge6 = 1.0 - prob_total_leq(5, lam_total, MAX_GOALS)

        # odds merge
        odds_ev, swapped = find_odds_for_match(odds_by_day, kickoff_utc, home, away)
        if not odds_ev:
            flags.append("ODDS_NOT_FOUND")
        if swapped:
            flags.append("ODDS_SWAPPED")

        # shrink BTTS si poca muestra
        probs["p_btts_yes"] = shrink_btts_prob(probs["p_btts_yes"], games_eff, min_games=BTTS_MIN_GAMES)
        probs["p_btts_no"] = 1.0 - probs["p_btts_yes"]

        candidates: List[Dict[str, Any]] = []

        # =========================
        # ML candidates
        # =========================
        ml_odds_complete = False
        ml_odds_sane = True
        if odds_ev and odds_ev.get("best", {}).get("ml"):
            ml = odds_ev["best"]["ml"]

            home_key = "AWAY" if swapped else "HOME"
            away_key = "HOME" if swapped else "AWAY"
            side_to_key = {"HOME": home_key, "DRAW": "DRAW", "AWAY": away_key}

            odds_map: Dict[str, Tuple[float, Optional[str]]] = {}
            imp_raw: Dict[str, float] = {}

            for side, key in side_to_key.items():
                q = ml.get(key)
                if not q:
                    continue
                try:
                    odds = float(q["odds"])
                except Exception:
                    continue
                if odds <= 0:
                    continue
                odds_map[side] = (odds, q.get("book"))
                imp_raw[side] = 1.0 / odds

            ml_odds_complete = all(s in odds_map for s in ("HOME", "DRAW", "AWAY"))
            if not ml_odds_complete:
                flags.append("ML_ODDS_INCOMPLETE")

            imp_norm: Dict[str, float] = {}
            if ml_odds_complete:
                oH, _ = odds_map["HOME"]
                oD, _ = odds_map["DRAW"]
                oA, _ = odds_map["AWAY"]
                ml_odds_sane = _odds_sane_3way(oH, oD, oA)
                if not ml_odds_sane:
                    flags.append("ODDS_BROKEN_ML")
                imp_sum = sum(imp_raw.values())
                imp_norm = {k: (v / imp_sum) for k, v in imp_raw.items()} if imp_sum > 0 else {}

            for side in ["HOME", "DRAW", "AWAY"]:
                if side not in odds_map:
                    continue
                odds, book = odds_map[side]
                p_imp_raw = 1.0 / odds
                p_imp_vigfree = float(imp_norm.get(side)) if (ml_odds_complete and ml_odds_sane) else None

                p_hat_raw = float(probs["p_home"] if side == "HOME" else probs["p_draw"] if side == "DRAW" else probs["p_away"])
                # ancla SOLO si odds completas y sanas
                if ml_odds_complete and ml_odds_sane and (p_imp_vigfree is not None):
                    p_hat_model = anchor_prob(p_hat_raw, float(p_imp_vigfree), games_eff, ANCHOR_K)
                else:
                    p_hat_model = p_hat_raw
                p_hat, _ = maybe_calibrate_prob("ML", p_hat_model, calibrators)
                p_hat = shrink_prob_low_sample(p_hat, games_eff, LOW_SAMPLE_K)

                ev = ev_decimal(p_hat, odds, 0.0)
                kelly_pct = calculate_kelly(p_hat, odds, KELLY_FRACTION)
                edge_raw = p_hat - p_imp_raw
                edge_vigfree = (p_hat - float(p_imp_vigfree)) if p_imp_vigfree is not None else None

                # --- Guardrail empate Bundesliga ---
                # Si el modelo ve alta probabilidad de empate y el pick es HOME/AWAY,
                # exigimos un p_hat adicional para no apostar en partidos muy igualados.
                p_min_ml_effective = P_MIN_ML
                if side in ("HOME", "AWAY"):
                    p_draw_model = float(probs.get("p_draw", 0.0))
                    if p_draw_model >= P_DRAW_ML_GUARD:
                        p_min_ml_effective = P_MIN_ML + P_DRAW_ML_P_BOOST

                candidates.append({
                    "market": "ML",
                    "pick": side,
                    "line": None,
                    "p_hat": p_hat,
                    "p_hat_raw": p_hat_raw,
                    "p_hat_model": p_hat_model,
                    "odds": odds,
                    "book": book,
                    "p_implied_raw": p_imp_raw,
                    "p_implied_vigfree": p_imp_vigfree,
                    "edge_raw": edge_raw,
                    "edge_vigfree": edge_vigfree,
                    "ev": ev,
                    "kelly_pct": kelly_pct,
                    # guardrail: p_min efectivo para este candidato
                    "p_min_effective": p_min_ml_effective,
                })


        # =========================
        # OU candidates (incluye .25/.75 y p_implied consistente con push)
        # =========================
        ou_odds_complete_any = False
        if odds_ev and odds_ev.get("best", {}).get("totals_by_line"):
            totals = odds_ev["best"]["totals_by_line"] or {}
            for line_str, sides in totals.items():
                try:
                    line = float(line_str)
                except Exception:
                    continue

                components = asian_total_components(line)
                if not components:
                    continue

                comp_rows: List[Dict[str, float]] = []
                p_over_raw = 0.0
                p_under_raw = 0.0
                p_push_w = 0.0

                for comp_line, w in components:
                    oup = ou_probs_for_line(lam_home, lam_away, comp_line, MAX_GOALS)
                    p_over_c = float(oup["p_over"])
                    p_under_c = float(oup["p_under"])
                    p_push_c = float(oup.get("p_push", 0.0))
                    comp_rows.append({
                        "w": w,
                        "p_over": p_over_c,
                        "p_under": p_under_c,
                        "p_push": p_push_c,
                    })
                    p_over_raw += w * p_over_c
                    p_under_raw += w * p_under_c
                    p_push_w += w * p_push_c

                over_q = (sides or {}).get("over")
                under_q = (sides or {}).get("under")

                odds_over = odds_under = None
                book_over = book_under = None

                if over_q:
                    try:
                        odds_over = float(over_q["odds"])
                        book_over = over_q.get("book")
                    except Exception:
                        odds_over = None

                if under_q:
                    try:
                        odds_under = float(under_q["odds"])
                        book_under = under_q.get("book")
                    except Exception:
                        odds_under = None

                p_imp_over_vigfree = p_imp_under_vigfree = None
                odds_ok_line = True

                if odds_over and odds_under and odds_over > 0 and odds_under > 0:
                    ou_odds_complete_any = True
                    odds_ok_line = _odds_sane_2way(odds_over, odds_under)
                    if not odds_ok_line:
                        flags.append("ODDS_BROKEN_OU")
                        # Skip this line entirely (ev falso)
                        continue
                    # implied por componente (maneja push en .0 y split en .25/.75)
                    for row in comp_rows:
                        imp_over_vf_c, imp_under_vf_c = implied_win_probs_with_push(
                            odds_over, odds_under, row["p_push"]
                        )
                        row["imp_over_vf"] = imp_over_vf_c
                        row["imp_under_vf"] = imp_under_vf_c
                    p_imp_over_vigfree = sum(r["w"] * r["imp_over_vf"] for r in comp_rows)
                    p_imp_under_vigfree = sum(r["w"] * r["imp_under_vf"] for r in comp_rows)

                # OVER
                if odds_over and odds_over > 0:
                    p_imp_raw = 1.0 / odds_over
                    p_imp_vigfree = float(p_imp_over_vigfree) if p_imp_over_vigfree is not None else None

                    p_over_model = 0.0
                    p_over = 0.0
                    ev = 0.0
                    for row in comp_rows:
                        p_over_c = row["p_over"]
                        imp_over_vf_c = row.get("imp_over_vf")
                        p_over_model_c = anchor_prob(p_over_c, float(imp_over_vf_c), games_eff, ANCHOR_K) if (imp_over_vf_c is not None) else p_over_c
                        p_over_c_hat, _ = maybe_calibrate_prob("OU", p_over_model_c, calibrators)
                        p_over_c_hat = shrink_prob_low_sample(p_over_c_hat, games_eff, LOW_SAMPLE_K)
                        p_over_model += row["w"] * p_over_model_c
                        p_over += row["w"] * p_over_c_hat
                        ev += row["w"] * ev_decimal(p_over_c_hat, odds_over, row["p_push"])

                    kelly_pct = calculate_kelly(p_over, odds_over, KELLY_FRACTION)

                    candidates.append({
                        "market": "OU",
                        "pick": "OVER",
                        "line": line,
                        "p_hat": p_over,
                        "p_hat_raw": p_over_raw,
                        "p_hat_model": p_over_model,
                        "odds": odds_over,
                        "book": book_over,
                        "p_implied_raw": p_imp_raw,
                        "p_implied_vigfree": p_imp_vigfree,
                        "edge_raw": p_over - p_imp_raw,
                        "edge_vigfree": (p_over - float(p_imp_vigfree)) if p_imp_vigfree is not None else None,
                        "ev": ev,
                        "kelly_pct": kelly_pct,
                        "p_push": p_push_w,
                    })

                # UNDER
                if odds_under and odds_under > 0:
                    p_imp_raw = 1.0 / odds_under
                    p_imp_vigfree = float(p_imp_under_vigfree) if p_imp_under_vigfree is not None else None

                    p_under_model = 0.0
                    p_under = 0.0
                    ev = 0.0
                    for row in comp_rows:
                        p_under_c = row["p_under"]
                        imp_under_vf_c = row.get("imp_under_vf")
                        p_under_model_c = anchor_prob(p_under_c, float(imp_under_vf_c), games_eff, ANCHOR_K) if (imp_under_vf_c is not None) else p_under_c
                        p_under_c_hat, _ = maybe_calibrate_prob("OU", p_under_model_c, calibrators)
                        p_under_c_hat = shrink_prob_low_sample(p_under_c_hat, games_eff, LOW_SAMPLE_K)
                        p_under_model += row["w"] * p_under_model_c
                        p_under += row["w"] * p_under_c_hat
                        ev += row["w"] * ev_decimal(p_under_c_hat, odds_under, row["p_push"])

                    kelly_pct = calculate_kelly(p_under, odds_under, KELLY_FRACTION)

                    candidates.append({
                        "market": "OU",
                        "pick": "UNDER",
                        "line": line,
                        "p_hat": p_under,
                        "p_hat_raw": p_under_raw,
                        "p_hat_model": p_under_model,
                        "odds": odds_under,
                        "book": book_under,
                        "p_implied_raw": p_imp_raw,
                        "p_implied_vigfree": p_imp_vigfree,
                        "edge_raw": p_under - p_imp_raw,
                        "edge_vigfree": (p_under - float(p_imp_vigfree)) if p_imp_vigfree is not None else None,
                        "ev": ev,
                        "kelly_pct": kelly_pct,
                        "p_push": p_push_w,
                    })

        if odds_ev and odds_ev.get("best", {}).get("totals_by_line") and not ou_odds_complete_any:
            flags.append("OU_ODDS_INCOMPLETE")

        # =========================
        # BTTS candidates
        # =========================
        btts_odds_complete = False
        btts_odds_sane = True
        if odds_ev and odds_ev.get("best", {}).get("btts"):
            btts = odds_ev["best"]["btts"] or {}
            yes_q = btts.get("YES")
            no_q = btts.get("NO")

            odds_yes = odds_no = None
            book_yes = book_no = None

            if yes_q:
                try:
                    odds_yes = float(yes_q["odds"])
                    book_yes = yes_q.get("book")
                except Exception:
                    odds_yes = None

            if no_q:
                try:
                    odds_no = float(no_q["odds"])
                    book_no = no_q.get("book")
                except Exception:
                    odds_no = None

            if odds_yes and odds_no and odds_yes > 0 and odds_no > 0:
                btts_odds_complete = True
                btts_odds_sane = _odds_sane_2way(odds_yes, odds_no)
                if not btts_odds_sane:
                    flags.append("ODDS_BROKEN_BTTS")
                    # no candidates si esta roto
                else:
                    imp_yes_vf, imp_no_vf = implied_probs_two_way(odds_yes, odds_no)

                    # YES
                    p_yes_raw = float(probs["p_btts_yes"])
                    p_imp_raw = 1.0 / odds_yes
                    p_imp_vigfree = float(imp_yes_vf)
                    p_yes_model = anchor_prob(p_yes_raw, p_imp_vigfree, games_eff, ANCHOR_K)
                    p_yes, _ = maybe_calibrate_prob("BTTS", p_yes_model, calibrators)
                    p_yes = shrink_prob_low_sample(p_yes, games_eff, LOW_SAMPLE_K)
                    ev = ev_decimal(p_yes, odds_yes, 0.0)
                    kelly_pct = calculate_kelly(p_yes, odds_yes, KELLY_FRACTION)

                    candidates.append({
                        "market": "BTTS",
                        "pick": "YES",
                        "line": None,
                        "p_hat": p_yes,
                        "p_hat_raw": p_yes_raw,
                        "p_hat_model": p_yes_model,
                        "odds": odds_yes,
                        "book": book_yes,
                        "p_implied_raw": p_imp_raw,
                        "p_implied_vigfree": p_imp_vigfree,
                        "edge_raw": p_yes - p_imp_raw,
                        "edge_vigfree": p_yes - p_imp_vigfree,
                        "ev": ev,
                        "kelly_pct": kelly_pct,
                    })

                    # NO
                    p_no_raw = float(probs["p_btts_no"])
                    p_imp_raw = 1.0 / odds_no
                    p_imp_vigfree = float(imp_no_vf)
                    p_no_model = anchor_prob(p_no_raw, p_imp_vigfree, games_eff, ANCHOR_K)
                    p_no, _ = maybe_calibrate_prob("BTTS", p_no_model, calibrators)
                    p_no = shrink_prob_low_sample(p_no, games_eff, LOW_SAMPLE_K)
                    ev = ev_decimal(p_no, odds_no, 0.0)
                    kelly_pct = calculate_kelly(p_no, odds_no, KELLY_FRACTION)

                    candidates.append({
                        "market": "BTTS",
                        "pick": "NO",
                        "line": None,
                        "p_hat": p_no,
                        "p_hat_raw": p_no_raw,
                        "p_hat_model": p_no_model,
                        "odds": odds_no,
                        "book": book_no,
                        "p_implied_raw": p_imp_raw,
                        "p_implied_vigfree": p_imp_vigfree,
                        "edge_raw": p_no - p_imp_raw,
                        "edge_vigfree": p_no - p_imp_vigfree,
                        "ev": ev,
                        "kelly_pct": kelly_pct,
                    })
            else:
                flags.append("BTTS_ODDS_INCOMPLETE")

        books_count_by_market = books_count_from_event(odds_ev) if odds_ev else {}

        # =========================
        # decision logic
        # =========================
        def pick_best(
            market: str,
            cand_list: List[Dict[str, Any]],
            books_count_by_market: Dict[str, int],
            ml_odds_complete: bool,
            ml_odds_sane: bool,
            btts_odds_complete: bool,
            btts_odds_sane: bool,
        ) -> Tuple[Dict[str, Any], str]:
            def _append_suffix(current: Optional[str], suffix: str) -> str:
                if not current:
                    return suffix
                parts = current.split("_")
                if suffix in parts:
                    return current
                return f"{current}_{suffix}"

            # Helper for robust scoring (User feedback applied)
            def _smart_score(x: dict) -> float:
                ev_val = x.get("ev")
                p_val = x.get("p_hat")
                if ev_val is None or p_val is None:
                    return -1e9
                try:
                    ev_f = float(ev_val)
                    p_f = float(p_val)
                except Exception:
                    return -1e9

                if ev_f <= 0:
                    return -1e9

                # OU .0 lines: use effective probability (remove push mass) to avoid over-penalizing
                if x.get("market") == "OU":
                    line_val = x.get("line")
                    if line_val is not None:
                        try:
                            l_float = float(line_val)
                            # Check if integer line (e.g., 2.0, 3.0)
                            if abs(l_float - round(l_float)) < 1e-9:
                                p_push = float(x.get("p_push") or 0.0)
                                # Denom is the non-push mass
                                denom = max(1e-9, 1.0 - p_push)
                                # Scale p up to conditional probability (P(Win | !Push))
                                p_f = max(0.0, min(1.0, p_f / denom))
                        except Exception:
                            pass

                p_f = max(0.0, min(1.0, p_f))
                # Score = EV * sqrt(P_effective)
                return ev_f * math.sqrt(p_f)

            if market == "ML":
                p_min = P_MIN_ML
                ev_min = EV_MIN_ML
            elif market == "BTTS":
                p_min = P_MIN_BTTS
                ev_min = EV_MIN_BTTS
            else:
                p_min = P_MIN_OU
                ev_min = EV_MIN_OU

            # flags logic extracted
            flags: List[str] = []
            
            # book quality
            books_count = books_count_by_market.get(market, 0)
            if books_count < MIN_BOOKS_BET:
                flags.append("LOW_BOOKS")

            # odds completeness/sanity flags
            if market == "ML":
                if not ml_odds_complete:
                    flags.append("ODDS_INCOMPLETE")
                if not ml_odds_sane:
                    flags.append("ODDS_BROKEN")
            if market == "BTTS":
                if not btts_odds_complete:
                    flags.append("ODDS_INCOMPLETE")
                if not btts_odds_sane:
                    flags.append("ODDS_BROKEN")

            bettable: List[Dict[str, Any]] = []
            for c in cand_list:
                odds = c.get("odds")
                ev = c.get("ev")
                p_hat = c.get("p_hat")
                if market == "OU" and str(c.get("pick")) == "UNDER":
                    line_val = c.get("line")
                    if line_val is not None and under_tail_block(float(line_val), p_tail_ge5, p_tail_ge6):
                        # flags.append("TAIL_BLOCK") # logic specific to candidate
                        pass
                if odds is None or ev is None or p_hat is None:
                    continue

                # minimos
                if odds < ODDS_MIN:
                    continue
                if market == "ML" and odds > ODDS_MAX_ML:
                    continue
                # Usar p_min efectivo del candidato (incluye boost por p_draw alta en BL)
                p_min_c = float(c.get("p_min_effective") or p_min)
                if float(p_hat) < p_min_c:
                    continue
                if float(ev) < ev_min:
                    edge_vf = c.get("edge_vigfree")
                    edge_raw = c.get("edge_raw")
                    edge_check = edge_vf if edge_vf is not None else edge_raw
                    if edge_check is None or float(edge_check) <= 0.0:
                        continue

                # outliers
                if odds >= 3.0:
                    edge_vf = c.get("edge_vigfree")
                    edge_raw = c.get("edge_raw")
                    edge_check = edge_vf if edge_vf is not None else edge_raw
                    if edge_check is not None and float(edge_check) > EDGE_MAX:
                        continue
                    if float(ev) > EV_MAX:
                        continue

                bettable.append(c)

            # bloqueos duros
            if books_count < MIN_BOOKS_BET:
                bettable = []
            if market == "ML" and (not ml_odds_complete or not ml_odds_sane):
                bettable = []
            if market == "BTTS" and (not btts_odds_complete or not btts_odds_sane):
                bettable = []

            if bettable:
                # Equilibrium Refined V2: Robust Smart Score
                best = max(
                    bettable, 
                    key=lambda x: (
                        _smart_score(x), 
                        float(x.get("ev") or -9999.0), 
                        float(x.get("p_hat") or 0.0)
                    )
                )
                return best, "BET", flags

            if cand_list:
                best = max(
                    cand_list,
                    key=lambda x: (
                        _smart_score(x),
                        float(x.get("ev") or -9999.0)
                    ),
                )
                return best, "NO_BET", flags

            # fallback sin odds
            flags.append("NO_ODDS")
            if market == "ML":
                ml_best = max([("HOME", probs["p_home"]), ("DRAW", probs["p_draw"]), ("AWAY", probs["p_away"])], key=lambda x: x[1])
                return ({
                    "market": "ML",
                    "pick": ml_best[0],
                    "line": None,
                    "p_hat": float(ml_best[1]),
                    "p_hat_raw": float(ml_best[1]),
                    "odds": None,
                    "book": None,
                    "p_implied_raw": None,
                    "p_implied_vigfree": None,
                    "edge_raw": None,
                    "edge_vigfree": None,
                    "ev": None,
                }, "LEAN_NO_ODDS", flags)

            if market == "BTTS":
                btts_pick = "YES" if probs["p_btts_yes"] >= probs["p_btts_no"] else "NO"
                p_hat = float(probs["p_btts_yes"] if btts_pick == "YES" else probs["p_btts_no"])
                return ({
                    "market": "BTTS",
                    "pick": btts_pick,
                    "line": None,
                    "p_hat": p_hat,
                    "p_hat_raw": p_hat,
                    "odds": None,
                    "book": None,
                    "p_implied_raw": None,
                    "p_implied_vigfree": None,
                    "edge_raw": None,
                    "edge_vigfree": None,
                    "ev": None,
                }, "LEAN_NO_ODDS", flags)

            best_ou = None
            for line in OU_LINES:
                oup = ou_probs_for_line(lam_home, lam_away, line, MAX_GOALS)
                p_over = float(oup["p_over"])
                p_under = float(oup["p_under"])
                if best_ou is None or max(p_over, p_under) > float(best_ou["p_hat"]):
                    best_ou = {
                        "market": "OU",
                        "pick": "OVER" if p_over >= p_under else "UNDER",
                        "line": line,
                        "p_hat": max(p_over, p_under),
                        "p_hat_raw": max(p_over, p_under),
                        "odds": None,
                        "book": None,
                        "p_implied_raw": None,
                        "p_implied_vigfree": None,
                        "edge_raw": None,
                        "edge_vigfree": None,
                        "ev": None,
                    }
            return best_ou, "LEAN_NO_ODDS", flags

        ml_candidates = [c for c in candidates if c["market"] == "ML"]
        ou_candidates = [c for c in candidates if c["market"] == "OU"]
        btts_candidates = [c for c in candidates if c["market"] == "BTTS"]

        best_ml_pick, ml_decision, ml_flags = pick_best("ML", ml_candidates, books_count_by_market, ml_odds_complete, ml_odds_sane, btts_odds_complete, btts_odds_sane)
        best_ou_pick, ou_decision, ou_flags = pick_best("OU", ou_candidates, books_count_by_market, ml_odds_complete, ml_odds_sane, btts_odds_complete, btts_odds_sane)
        best_btts_pick, btts_decision, btts_flags = pick_best("BTTS", btts_candidates, books_count_by_market, ml_odds_complete, ml_odds_sane, btts_odds_complete, btts_odds_sane)

        def _bet_level_from_kelly(pick: Dict[str, Any]) -> int:
            kelly_pct = pick.get("kelly_pct")
            if kelly_pct is None:
                return 0
            try:
                k = float(kelly_pct)
            except Exception:
                return 0
            if k >= 2.5:
                return 3
            if k >= 1.0:
                return 2
            if k >= 0.1:
                return 1
            return 0

        def _decision_with_kelly(decision: str, pick: Dict[str, Any]) -> str:
            bet_level = _bet_level_from_kelly(pick)
            if bet_level == 0 and str(decision or "").startswith("BET"):
                return "NO_BET_KELLY"
            return decision

        ml_decision = _decision_with_kelly(ml_decision, best_ml_pick)
        ou_decision = _decision_with_kelly(ou_decision, best_ou_pick)
        btts_decision = _decision_with_kelly(btts_decision, best_btts_pick)

        odds_ev, swapped = find_odds_for_match(odds_by_day, kickoff_utc, home, away)
            
        # ... logic ...
        
        candidates = []
        match_label = f"{home} vs {away}"
        pairs = [(best_ml_pick, ml_decision, ml_flags), (best_ou_pick, ou_decision, ou_flags), (best_btts_pick, btts_decision, btts_flags)]
        rows = pairs
        
        if ONE_PICK_PER_MATCH:
            bet_rows = [r for r in pairs if str(r[1] or "").startswith("BET")]
            if bet_rows:
                primary = max(bet_rows, key=lambda r: ((r[0].get("ev") if r[0].get("ev") is not None else -9999.0), (r[0].get("p_hat") if r[0].get("p_hat") is not None else 0.0)))
                rows = [(primary[0], "BET_PRIMARY", primary[2])]
            else:
                if not WRITE_NO_BET:
                    rows = []
                else:
                    best = max(pairs, key=lambda r: ((r[0].get("p_hat") if r[0].get("p_hat") is not None else 0.0)))
                    rows = [best]
        else:
            if not WRITE_NO_BET:
                rows = [r for r in pairs if str(r[1] or "").startswith("BET")]

        if BETS_ONLY:
            rows = [r for r in rows if str(r[1] or "").startswith("BET")]

        if not rows and not WRITE_NO_BET:
            continue

        # primary flag (misma logica de antes)
        def _pick_key(pick: Dict[str, Any]) -> Tuple[Any, Any, Any, Any]:
            return (pick.get("market"), pick.get("pick"), pick.get("line"), pick.get("odds"))

        def _pick_primary(rows_list: List[Tuple[Dict[str, Any], str, List[str]]]) -> Optional[Dict[str, Any]]:
            # New logic: Best EV, subject to min probability guardrail
            # We want value, but not extreme longshots as "primary".
            # Let's demand p_hat >= 0.35 to consider it "primary worthy" if it has great EV.
            
            candidates = []
            for pick, _, _ in rows_list:
                odds = pick.get("odds")
                p_hat = pick.get("p_hat")
                ev = pick.get("ev")
                
                if odds is None or p_hat is None or ev is None:
                    continue
                try:
                    odds_val = float(odds)
                    p_val = float(p_hat)
                    ev_val = float(ev)
                except Exception:
                    continue
                
                # Filter out extreme junk / too risky for primary
                if odds_val < 1.01: # existing sanity
                    continue
                if p_val < 0.35: # Min probability for primary
                    continue
                    
                candidates.append((pick, ev_val, p_val))
            
            if not candidates:
                return None
                
            # Sort by EV descending
            # If EV is very close, prefer higher probability
            candidates.sort(key=lambda x: (x[1], x[2]), reverse=True)
            
            return candidates[0][0]

        primary_pick = _pick_primary(rows)
        primary_key = _pick_key(primary_pick) if primary_pick else None
        saved_keys: Set[Tuple[Any, Any, Any, Any]] = set()

        api_text = format_api_prediction(ctx)

        for best_pick, decision, pick_flags in rows:
            row_books_count = books_count_by_market.get(best_pick.get("market", ""), 0)
            row_flags = list(flags) + (pick_flags or [])
            if row_books_count < MIN_BOOKS_BET:
                row_flags.append("LOW_BOOKS")
            if primary_key and _pick_key(best_pick) == primary_key:
                row_flags.append("PRIMARY")
            best_pick["_final_flags"] = row_flags.copy()
            saved_keys.add(_pick_key(best_pick))
            bet_level = _bet_level_from_kelly(best_pick)
            best_pick["_bet_level"] = bet_level
            best_pick["bet"] = bet_level
            if bet_level == 0 and str(decision or "").startswith("BET"):
                decision = "NO_BET_KELLY"

            p_implied = best_pick.get("p_implied_vigfree") if best_pick.get("p_implied_vigfree") is not None else best_pick.get("p_implied_raw")
            edge = best_pick.get("edge_vigfree") if best_pick.get("edge_vigfree") is not None else best_pick.get("edge_raw")
            edge_raw = best_pick.get("edge_raw")

            tsv_lines.append("\t".join([
                run_id,
                created_at_utc,
                kickoff_utc,
                home,
                away,
                match_label,
                match_id,
                best_pick["market"],
                str(best_pick["pick"]),
                "" if best_pick.get("line") is None else str(best_pick["line"]),
                "" if best_pick.get("odds") is None else f'{float(best_pick["odds"]):.3f}',
                "" if best_pick.get("book") is None else str(best_pick["book"]),
                str(row_books_count),
                f"{lam_home:.4f}",
                f"{lam_away:.4f}",
                f'{probs["p_home"]:.4f}',
                f'{probs["p_draw"]:.4f}',
                f'{probs["p_away"]:.4f}',
                f'{best_pick["p_hat"]:.4f}' if best_pick.get("p_hat") is not None else "",
                f'{float(p_implied):.4f}' if p_implied is not None else "",
                f'{float(edge):.4f}' if edge is not None else "",
                f'{float(edge_raw):.4f}' if edge_raw is not None else "",
                "" if best_pick.get("ev") is None else f'{float(best_pick["ev"]):.4f}',
                "" if best_pick.get("kelly_pct") is None else f'{best_pick["kelly_pct"]:.2f}',
                str(hh_games),
                str(aa_games),
                decision,
                ",".join(sorted(set(row_flags))),
                str(bet_level),
                "",
                api_text,
            ]))

        out.append({
            "match": m,
            "model": {
                "lambda_home": lam_home,
                "lambda_away": lam_away,
                "lambda_home_split": lam_home_split,
                "lambda_away_split": lam_away_split,
                "lambda_home_strength": lam_home_str,
                "lambda_away_strength": lam_away_str,
                "strength_blend_weight": (games_eff / (games_eff + max(0.1, STRENGTH_BLEND_K))) if USE_STRENGTH_BLEND else None,
                "probs": probs,
                "league_avg_total_goals": league_total,
            },
            "quality": {
                "hh_games": hh_games,
                "aa_games": aa_games,
                "games_eff": games_eff,
                "ml_odds_complete": ml_odds_complete,
                "ml_odds_sane": ml_odds_sane,
                "btts_odds_complete": btts_odds_complete,
                "btts_odds_sane": btts_odds_sane,
            },
            "odds_match": {"found": bool(odds_ev), "swapped": swapped, "event": odds_ev},
            "candidates_value": candidates,
            "best_ml_pick": {"decision": ml_decision, "pick": best_ml_pick},
            "best_ou_pick": {"decision": ou_decision, "pick": best_ou_pick},
            "best_btts_pick": {"decision": btts_decision, "pick": best_btts_pick},
            "flags": sorted(set(flags)),
        })

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PATH).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    
    Path(OUT_TSV).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_TSV).write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    print(f"OK -> {OUT_PATH} (items={len(out)})")
    print(f"OK -> {OUT_TSV}")
    if PRINT_PICKS_LOG:
        print("PICKS_LOG_START")
        print("\n".join(tsv_lines))
        print("PICKS_LOG_END")

if __name__ == "__main__":
    main()
