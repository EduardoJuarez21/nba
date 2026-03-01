import json
import math
import os
import re
import unicodedata
import uuid
import sys
from datetime import datetime, timezone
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
LEAGUE = "ligue1"
DATA_DIR = os.getenv("DATA_DIR", "data")
DAY = os.getenv("DAY", "").strip()

def _versioned_path(subdir: str, name: str) -> str:
    if DAY:
        return f"./{DATA_DIR}/fuente/{LEAGUE}/{subdir}/{name}_{DAY}.json"
    return f"./{DATA_DIR}/fuente/{LEAGUE}/{subdir}/{name}.json"

CONTEXT_PATH = os.getenv("CONTEXT_PATH", _versioned_path("features", "ready_context_strong"))
ENRICHED_PATH = os.getenv("ENRICHED_PATH", _versioned_path("enriched", "enriched"))
ODDS_PATH = os.getenv("ODDS_PATH", _versioned_path("odds", "odds_ml_ou_bulk"))

OUT_PATH = os.getenv("OUT_PATH_PRED", os.getenv("OUT_PATH", _versioned_path("predictions", "predictions_with_odds")))
OUT_TSV = os.getenv("OUT_TSV", f"./out/{LEAGUE}/picks_{DAY}.tsv" if DAY else f"./out/{LEAGUE}/picks.tsv")
PRINT_PICKS_LOG = os.getenv("PRINT_PICKS_LOG", "false").lower() == "true"
# =========================
# Paths
# =========================
LEAGUE = "ligue1"
DATA_DIR = os.getenv("DATA_DIR", "data")
DAY = os.getenv("DAY", "").strip()

def _versioned_path(subdir: str, name: str) -> str:
    if DAY:
        return f"./{DATA_DIR}/fuente/{LEAGUE}/{subdir}/{name}_{DAY}.json"
    return f"./{DATA_DIR}/fuente/{LEAGUE}/{subdir}/{name}.json"

CONTEXT_PATH = os.getenv("CONTEXT_PATH", _versioned_path("features", "ready_context_strong"))
ENRICHED_PATH = os.getenv("ENRICHED_PATH", _versioned_path("enriched", "enriched"))
ODDS_PATH = os.getenv("ODDS_PATH", _versioned_path("odds", "odds_ml_ou_bulk"))

OUT_PATH = os.getenv("OUT_PATH_PRED", os.getenv("OUT_PATH", _versioned_path("predictions", "predictions_with_odds")))
OUT_TSV = os.getenv("OUT_TSV", f"./out/{LEAGUE}/picks_{DAY}.tsv" if DAY else f"./out/{LEAGUE}/picks.tsv")
PRINT_PICKS_LOG = os.getenv("PRINT_PICKS_LOG", "false").lower() == "true"

# =========================
# Config (Ligue 1 hardcoded)
# =========================
LIGUE1_CONFIG = {
    "MAX_GOALS": 10,
    "SHRINK_K": 8.0,
    "XG_WEIGHT": 0.40, # New: 40% weight for xG
    "XG_MIN_GAMES": 5,
    "H2H_WEIGHT": 0.20,
    "H2H_MIN_N": 6,
    "H2H_BTTS_MIN_N": 3,
    "H2H_BTTS_WEIGHT": 0.30,
    "H2H_BTTS_RECENT_N": 7,
    "OU_LINES": [2.0, 2.25, 2.5, 2.75, 3.0],  # incluye asian .25/.75
    "ALLOWED_STATUS": {"SCHEDULED", "TIMED"},

    # betting rules (labeling)
    "ODDS_MIN": 1.30,
    "P_MIN_ML": 0.50,
    "EV_MIN_ML": 0.03,  # Subido de 0.02: mercado con suficiente eficiencia para requerir EV minimo creible
    "P_MIN_OU": 0.50,
    "EV_MIN_OU": 0.04,
    "P_MIN_BTTS": 0.48,
    "EV_MIN_BTTS": 0.03,

    # guardrails
    "ODDS_MAX_ML": 4.50,
    "EDGE_MAX": 0.20,
    "EV_MAX": 0.60,
    "MIN_GAMES_SPLIT": 4,

    # market anchor
    "ANCHOR_TO_MARKET": True,
    "ANCHOR_K": 20.0,

    # total normalization
    "TOTAL_NORM_TO_LEAGUE_AVG": False,
    "TOTAL_NORM_EPS": 0.20,

    # rest / injuries / lineup
    "REST_SHORT_DAYS": 3.0,
    "REST_PENALTY_PER_DAY": 0.06,
    "REST_PENALTY_MAX": 0.25,
    "INJURY_PENALTY_PER_PLAYER": 0.04,
    "INJURY_PENALTY_KEY_PLAYER": 0.15, # New: Higher penalty for key players
    "INJURY_PENALTY_MAX": 0.25,
    "LINEUP_PENALTY_PER_MISSING": 0.04,
    "LINEUP_PENALTY_MAX": 0.20,

    # stat adjustments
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

    # BTTS/UNDER conflict: vetar UNDER cuando el modelo predice BTTS_YES alto en líneas bajas
    "BTTS_UNDER_CONFLICT_BTTS_THRESHOLD": 0.53,
    "BTTS_UNDER_CONFLICT_MAX_LINE": 3.25,
}

# -------------------------
# Config unpack
# -------------------------
MAX_GOALS = int(LIGUE1_CONFIG["MAX_GOALS"])
SHRINK_K = float(LIGUE1_CONFIG["SHRINK_K"])
XG_WEIGHT = float(LIGUE1_CONFIG.get("XG_WEIGHT", 0.0))
XG_MIN_GAMES = int(LIGUE1_CONFIG.get("XG_MIN_GAMES", 5))
H2H_WEIGHT = float(LIGUE1_CONFIG["H2H_WEIGHT"])
H2H_MIN_N = int(LIGUE1_CONFIG["H2H_MIN_N"])
H2H_BTTS_MIN_N = int(LIGUE1_CONFIG["H2H_BTTS_MIN_N"])
H2H_BTTS_WEIGHT = float(LIGUE1_CONFIG["H2H_BTTS_WEIGHT"])
H2H_BTTS_RECENT_N = int(LIGUE1_CONFIG["H2H_BTTS_RECENT_N"])
OU_LINES = list(LIGUE1_CONFIG["OU_LINES"])
ALLOWED_STATUS = set(LIGUE1_CONFIG["ALLOWED_STATUS"])

ODDS_MIN = float(LIGUE1_CONFIG["ODDS_MIN"])
P_MIN_ML = 0.42
EV_MIN_ML = float(LIGUE1_CONFIG["EV_MIN_ML"])
P_MIN_OU = 0.51
EV_MIN_OU = float(LIGUE1_CONFIG["EV_MIN_OU"])
P_MIN_BTTS = 0.55
EV_MIN_BTTS = 0.04

ODDS_MAX_ML = float(LIGUE1_CONFIG["ODDS_MAX_ML"])
EDGE_MAX = float(LIGUE1_CONFIG["EDGE_MAX"])
EV_MAX = float(LIGUE1_CONFIG["EV_MAX"])
MIN_GAMES_SPLIT = int(LIGUE1_CONFIG["MIN_GAMES_SPLIT"])

ANCHOR_TO_MARKET = bool(LIGUE1_CONFIG["ANCHOR_TO_MARKET"])
ANCHOR_K = float(LIGUE1_CONFIG["ANCHOR_K"])

TOTAL_NORM_TO_LEAGUE_AVG = bool(LIGUE1_CONFIG["TOTAL_NORM_TO_LEAGUE_AVG"])
TOTAL_NORM_EPS = float(LIGUE1_CONFIG["TOTAL_NORM_EPS"])

REST_SHORT_DAYS = float(LIGUE1_CONFIG["REST_SHORT_DAYS"])
REST_PENALTY_PER_DAY = float(LIGUE1_CONFIG["REST_PENALTY_PER_DAY"])
REST_PENALTY_MAX = float(LIGUE1_CONFIG["REST_PENALTY_MAX"])
INJURY_PENALTY_PER_PLAYER = float(LIGUE1_CONFIG["INJURY_PENALTY_PER_PLAYER"])
INJURY_PENALTY_KEY_PLAYER = float(LIGUE1_CONFIG.get("INJURY_PENALTY_KEY_PLAYER", 0.15))
INJURY_PENALTY_MAX = float(LIGUE1_CONFIG["INJURY_PENALTY_MAX"])
LINEUP_PENALTY_PER_MISSING = float(LIGUE1_CONFIG["LINEUP_PENALTY_PER_MISSING"])
LINEUP_PENALTY_MAX = float(LIGUE1_CONFIG["LINEUP_PENALTY_MAX"])

KEY_PLAYERS_PATH = os.path.join(DATA_DIR, "ligue1_key_players.json")

SHOTS_WEIGHT = float(LIGUE1_CONFIG["SHOTS_WEIGHT"])
POSSESSION_WEIGHT = float(LIGUE1_CONFIG["POSSESSION_WEIGHT"])
CORNERS_WEIGHT = float(LIGUE1_CONFIG["CORNERS_WEIGHT"])
CARDS_WEIGHT = float(LIGUE1_CONFIG["CARDS_WEIGHT"])
STAT_ADJ_MAX = float(LIGUE1_CONFIG["STAT_ADJ_MAX"])

ONE_PICK_PER_MATCH = bool(LIGUE1_CONFIG["ONE_PICK_PER_MATCH"])
BETS_ONLY = bool(LIGUE1_CONFIG["BETS_ONLY"])
WRITE_NO_BET = bool(LIGUE1_CONFIG["WRITE_NO_BET"])

MATCH_TIME_TOL_MIN = int(LIGUE1_CONFIG["MATCH_TIME_TOL_MIN"])
BTTS_UNDER_CONFLICT_BTTS_THRESHOLD = float(LIGUE1_CONFIG.get("BTTS_UNDER_CONFLICT_BTTS_THRESHOLD", 0.53))
BTTS_UNDER_CONFLICT_MAX_LINE = float(LIGUE1_CONFIG.get("BTTS_UNDER_CONFLICT_MAX_LINE", 3.25))

# =========================
# Team normalize
# =========================
STOPWORDS = {"fc", "afc", "cf", "sc", "ac", "the", "club", "de"}

ALIASES_BY_LEAGUE = {
    "ligue1": {
        "paris saint germain": "paris saint germain",
        "psg": "paris saint germain",
        "paris sg": "paris saint germain",
        "olympique marseille": "marseille",
        "olympique de marseille": "marseille",
        "marseille": "marseille",
        "olympique lyonnais": "lyon",
        "lyon": "lyon",
        "as monaco": "monaco",
        "monaco": "monaco",
        "losc lille": "lille",
        "lille": "lille",
        "ogc nice": "nice",
        "nice": "nice",
        "stade rennais": "rennes",
        "rennes": "rennes",
        "rc strasbourg alsace": "strasbourg",
        "strasbourg": "strasbourg",
        "stade de reims": "reims",
        "reims": "reims",
    },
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
    """
    Soporta:
      - "2026-01-08T20:00:00Z"
      - "2026-01-08 20:00:00+00" (offset corto)
      - "2026-01-08 20:00:00+0000"
      - "2026-01-08 20:00:00+00:00"
    Devuelve datetime UTC (aware).
    """
    raw = (s or "").strip()
    if not raw:
        raise ValueError("empty datetime string")
    raw = raw.replace("Z", "+00:00")
    # normaliza " " -> "T" si viene con espacio
    if "T" not in raw and " " in raw:
        raw = raw.replace(" ", "T", 1)
    # +00 -> +00:00
    raw = re.sub(r"([+-]\d{2})$", r"\1:00", raw)
    # +0000 -> +00:00
    raw = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", raw)
    try:
        return datetime.fromisoformat(raw).astimezone(timezone.utc)
    except Exception as e:
        raise ValueError(f"invalid datetime format: {s}") from e

# =========================
# Math helpers
# =========================
def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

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
    games = int((stats or {}).get("games", 0) or 0)
    gf_pg = (stats or {}).get("gf_pg")
    ga_pg = (stats or {}).get("ga_pg")
    if gf_pg is None:
        gf_pg = safe_div(float((stats or {}).get("gf", 0.0)), max(1, games))
    if ga_pg is None:
        ga_pg = safe_div(float((stats or {}).get("ga", 0.0)), max(1, games))
    return games, float(gf_pg or 0.0), float(ga_pg or 0.0)

def probs_from_lambdas(lh: float, la: float, max_goals: int = 10) -> Dict[str, float]:
    lh = max(0.0, float(lh))
    la = max(0.0, float(la))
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
        "p_btts_no": 1.0 - p_btts_yes,
    }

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

def prob_total_leq(k: int, lam_total: float, max_goals: int) -> float:
    s = 0.0
    for g in range(0, min(k, max_goals) + 1):
        s += poisson_pmf(g, lam_total)
    return s

def ou_probs_for_line(lam_home: float, lam_away: float, line: float, max_goals: int) -> Dict[str, float]:
    """
    Soporta lÃ­neas x.0 y x.5 (push en x.0).
    Para x.25/x.75 usar asian_total_components() y combinar.
    """
    lam_total = max(0.0, float(lam_home) + float(lam_away))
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
    p_lose = _clamp(1.0 - p_win - p_push, 0.0, 1.0)
    return p_win * (float(odds) - 1.0) - p_lose

def implied_probs_two_way(odds_a: float, odds_b: float) -> Tuple[float, float]:
    ia = 1.0 / float(odds_a)
    ib = 1.0 / float(odds_b)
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
    s = float(lh) + float(la)
    if s <= 1e-9 or float(league_avg_total) <= 1e-9:
        return lh, la
    raw_scale = float(league_avg_total) / s
    scale = _clamp(raw_scale, 1.0 - TOTAL_NORM_EPS, 1.0 + TOTAL_NORM_EPS)
    return float(lh) * scale, float(la) * scale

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
        
        if tn == home_n:
            if any(k.lower() in p_name.lower() or p_name.lower() in k.lower() for k in kp_home):
                h_key += 1
            else:
                h_norm += 1
        elif tn == away_n:
            if any(k.lower() in p_name.lower() or p_name.lower() in k.lower() for k in kp_away):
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
    mult = 1.0 + float(weight) * (float(ratio) - 1.0)
    return _clamp(mult, 1.0 - STAT_ADJ_MAX, 1.0 + STAT_ADJ_MAX)

def _apply_ratio_adjustment(lam_home: float, lam_away: float, ratio: Optional[float], weight: float) -> Tuple[float, float]:
    if ratio is None or weight <= 0 or ratio <= 0:
        return lam_home, lam_away
    home_mult = _ratio_multiplier(ratio, weight)
    away_mult = _ratio_multiplier(1.0 / ratio, weight)
    return lam_home * home_mult, lam_away * away_mult

def _apply_stat_adjustments(lam_home: float, lam_away: float, ctx: Dict[str, Any]) -> Tuple[float, float]:
    ctx = ctx or {}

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

    # cards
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
    ctx = ctx or {}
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
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None

def build_odds_index(odds_items: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    idx: Dict[str, List[Dict[str, Any]]] = {}
    for ev in odds_items or []:
        ko = ev.get("kickoff_utc")
        if not ko:
            continue
        day = str(ko)[:10]
        idx.setdefault(day, []).append(ev)
    return idx

def find_odds_for_match(
    odds_by_day: Dict[str, List[Dict[str, Any]]],
    kickoff_utc: str,
    home: str,
    away: str,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    # retorna (odds_event, swapped)
    try:
        dt = parse_iso_z(kickoff_utc)
    except Exception:
        return None, False

    day = str(kickoff_utc)[:10]
    home_n = norm_team(home)
    away_n = norm_team(away)

    best = None
    best_diff = 10**18
    swapped_best = False

    for ev in odds_by_day.get(day, []):
        ko = ev.get("kickoff_utc")
        if not ko:
            continue
        try:
            dt2 = parse_iso_z(str(ko))
        except Exception:
            continue
        diff = abs((dt2 - dt).total_seconds())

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

# =========================
# Main
# =========================
def main() -> None:
    print(f"Iniciando Ligue 1 Expert Predictions... {DAY}")
    
    ctx_data = load_json_if_exists(CONTEXT_PATH)
    enr_data = load_json_if_exists(ENRICHED_PATH)
    odds_data = load_json_if_exists(ODDS_PATH) or []

    os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(OUT_TSV) or ".", exist_ok=True)

    headers = [
        "run_id","created_at_utc","kickoff_utc","home","away","match","match_id",
        "pick_market","pick","line","odds","book","books_count",
        "lambda_home","lambda_away","p_home","p_draw","p_away",
        "p_hat","p_implied","edge","edge_raw","ev",
        "hh_games","aa_games","decision","flags","bet","result","api_consensus"
    ]

    if not ctx_data:
        Path(OUT_PATH).write_text(json.dumps([], ensure_ascii=False, indent=2), encoding="utf-8")
        Path(OUT_TSV).write_text("\t".join(headers) + "\n", encoding="utf-8")
        print(f"OK -> {OUT_PATH} (items=0)")
        print(f"OK -> {OUT_TSV}")
        return

    if not enr_data:
        raise SystemExit(f"No existe ENRICHED_PATH: {ENRICHED_PATH}")

    enriched_by_id: Dict[str, Any] = {}
    for it in enr_data or []:
        mid = str(it.get("match_id") or it.get("id") or "")
        if mid:
            enriched_by_id[mid] = it

    odds_by_day = build_odds_index(odds_data)
    
    # Load Key Players
    key_players_map = {}
    if os.path.exists(KEY_PLAYERS_PATH):
        try:
            raw_kp = json.loads(Path(KEY_PLAYERS_PATH).read_text(encoding="utf-8"))
            for team, players in raw_kp.items():
                key_players_map[norm_team(team)] = set(players)
            print(f"Cargados key players para {len(key_players_map)} equipos.")
        except Exception as e:
            print(f"Error cargando key players: {e}")

    calibrators, _ = load_or_train_calibrators(LEAGUE)

    run_id = uuid.uuid4().hex
    created_at_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    out: List[Dict[str, Any]] = []
    tsv_lines: List[str] = ["\t".join(headers)]

    for m in ctx_data:
        match = m.get("match") or m
        status = (match or {}).get("status")
        if status and status not in ALLOWED_STATUS:
            continue
        
        # Filter by DAY if set
        utc_date = (match or {}).get("utcDate") or (match or {}).get("utc_kickoff") or ""
        if DAY and not utc_date.startswith(DAY):
            continue

        home = (match or {}).get("home") or ""
        away = (match or {}).get("away") or ""
        kickoff_utc = utc_date
        match_id = str((match or {}).get("match_id") or (match or {}).get("id") or "")

        if not home or not away or not kickoff_utc:
            continue

        flags: List[str] = []
        ctx = m.get("context") or (match or {}).get("context") or {}

        # promedios de liga (si el contexto lo trae)
        league_total = float(ctx.get("league_avg_total_goals", 2.7))
        lh_gpg = float(ctx.get("league_home_gpg", 1.35))
        la_gpg = float(ctx.get("league_away_gpg", 1.15))

        hh = ctx.get("home_home") or ctx.get("home_home_split") or {}
        aa = ctx.get("away_away") or ctx.get("away_away_split") or {}

        hh_games, hh_gf_pg, hh_ga_pg = per_game_rates(hh)
        aa_games, aa_gf_pg, aa_ga_pg = per_game_rates(aa)

        # ratios vs promedio de liga
        home_attack_raw = safe_div(hh_gf_pg, lh_gpg)
        home_def_raw   = safe_div(hh_ga_pg, la_gpg)
        away_attack_raw = safe_div(aa_gf_pg, la_gpg)
        away_def_raw    = safe_div(aa_ga_pg, lh_gpg)

        # shrink
        home_attack = shrink_ratio(home_attack_raw, hh_games, SHRINK_K)
        home_def    = shrink_ratio(home_def_raw, hh_games, SHRINK_K)
        away_attack = shrink_ratio(away_attack_raw, aa_games, SHRINK_K)
        away_def    = shrink_ratio(away_def_raw, aa_games, SHRINK_K)

        lam_home_goals = lh_gpg * home_attack * away_def
        lam_away_goals = la_gpg * away_attack * home_def
        
        # --- xG Integration ---
        enriched_item = enriched_by_id.get(match_id, {})
        stats_h = enriched_item.get("stats_home") or {}
        stats_a = enriched_item.get("stats_away") or {}
        
        xg_h_for = float(stats_h.get("xg_for_pg") or 0)
        xg_a_ag = float(stats_a.get("xg_against_pg") or 0)
        xg_a_for = float(stats_a.get("xg_for_pg") or 0)
        xg_h_ag = float(stats_h.get("xg_against_pg") or 0)
        
        lam_home_xg = lam_home_goals
        lam_away_xg = lam_away_goals
        
        if xg_h_for > 0 and xg_a_ag > 0:
             # Basic xG projection: AVG(Home_xG_For, Away_xG_Against)
             lam_home_xg = (xg_h_for + xg_a_ag) / 2.0
        if xg_a_for > 0 and xg_h_ag > 0:
             lam_away_xg = (xg_a_for + xg_h_ag) / 2.0
             
        # Blend
        w_xg = XG_WEIGHT
        if hh_games < XG_MIN_GAMES: w_xg = 0.0
        
        lam_home = (1.0 - w_xg) * lam_home_goals + w_xg * lam_home_xg
        lam_away = (1.0 - w_xg) * lam_away_goals + w_xg * lam_away_xg

        # rest/injuries/lineup
        home_rest = ctx.get("home_rest_days")
        away_rest = ctx.get("away_rest_days")
        
        h_inj_norm, h_inj_key, a_inj_norm, a_inj_key = _injury_counts(enriched_item, home, away, key_players_map)
        
        home_lineup = _ctx_int(ctx.get("home_lineup_starters"))
        away_lineup = _ctx_int(ctx.get("away_lineup_starters"))
        
        lam_home *= _rest_multiplier(home_rest) * _injury_multiplier(h_inj_norm, h_inj_key) * _lineup_multiplier(home_lineup)
        lam_away *= _rest_multiplier(away_rest) * _injury_multiplier(a_inj_norm, a_inj_key) * _lineup_multiplier(away_lineup)
        
        if hh_games < MIN_GAMES_SPLIT or aa_games < MIN_GAMES_SPLIT:
             flags.append("LOW_SPLIT_SAMPLE")

        # H2H + stats
        lam_home, lam_away = _apply_h2h_adjustments(lam_home, lam_away, ctx)
        lam_home, lam_away = _apply_stat_adjustments(lam_home, lam_away, ctx)

        # normaliza total a promedio de liga (suave)
        lam_home, lam_away = normalize_lambdas_to_league_avg(lam_home, lam_away, league_total)

        probs = probs_from_lambdas(lam_home, lam_away, MAX_GOALS)
        h2h_yes_rate, h2h_n = _h2h_btts_yes_rate(
            enriched_by_id.get(match_id, {}),
            match_id,
            recent_n=H2H_BTTS_RECENT_N,
        )
        if h2h_yes_rate is not None and h2h_n >= H2H_BTTS_MIN_N:
            w = max(0.0, min(1.0, H2H_BTTS_WEIGHT))
            probs["p_btts_yes"] = _clamp((1.0 - w) * probs["p_btts_yes"] + w * h2h_yes_rate, 0.0, 1.0)
            probs["p_btts_no"] = 1.0 - probs["p_btts_yes"]

        # odds merge
        odds_ev, swapped = find_odds_for_match(odds_by_day, str(kickoff_utc), home, away)
        if not odds_ev:
            flags.append("ODDS_NOT_FOUND")
        if swapped:
            flags.append("ODDS_SWAPPED")

        candidates: List[Dict[str, Any]] = []

        games_eff = min(hh_games, aa_games)
        probs["p_btts_yes"] = shrink_btts_prob(probs["p_btts_yes"], games_eff, min_games=6)
        probs["p_btts_no"] = 1.0 - probs["p_btts_yes"]

        # ---------------- ML candidates ----------------
        ml_odds_complete = False
        if odds_ev and (odds_ev.get("best") or {}).get("ml"):
            ml = odds_ev["best"]["ml"]

            home_key = "AWAY" if swapped else "HOME"
            away_key = "HOME" if swapped else "AWAY"
            side_to_key = {"HOME": home_key, "DRAW": "DRAW", "AWAY": away_key}

            odds_map: Dict[str, Tuple[float, Optional[str]]] = {}
            imp_raw: Dict[str, float] = {}

            for side, key in side_to_key.items():
                q = (ml or {}).get(key)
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
            if not ml_odds_complete and odds_map:
                flags.append("ML_ODDS_INCOMPLETE")

            # si estÃ¡ completo, normalizamos vig en 3-vÃ­as; si no, usamos 1/odds directo
            imp_norm: Dict[str, float] = {}
            if ml_odds_complete:
                imp_sum = sum(imp_raw.values())
                imp_norm = {k: (v / imp_sum) for k, v in imp_raw.items()} if imp_sum > 0 else {}

            for side in ["HOME", "DRAW", "AWAY"]:
                if side not in odds_map:
                    continue
                odds, book = odds_map[side]
                p_imp = float(imp_norm.get(side) or (1.0 / odds))

                p_hat_raw = float(probs["p_home"] if side == "HOME" else probs["p_draw"] if side == "DRAW" else probs["p_away"])
                p_hat_model = anchor_prob(p_hat_raw, p_imp, games_eff, ANCHOR_K) if ml_odds_complete else p_hat_raw
                p_hat, _ = maybe_calibrate_prob("ML", p_hat_model, calibrators)

                ev = ev_decimal(p_hat, odds, 0.0)
                edge_raw = p_hat_raw - p_imp
                edge = p_hat - p_imp

                candidates.append({
                    "market": "ML",
                    "pick": side,
                    "line": None,
                    "p_hat": p_hat,
                    "p_hat_raw": p_hat_raw,
                    "p_hat_model": p_hat_model,
                    "odds": odds,
                    "book": book,
                    "p_implied": p_imp,
                    "edge": edge,
                    "edge_raw": edge_raw,
                    "ev": ev,
                })

        # ---------------- OU candidates (incluye .25/.75 y p_implied consistente con push) ----------------
        ou_odds_complete_any = False
        if odds_ev and (odds_ev.get("best") or {}).get("totals_by_line"):
            totals = odds_ev["best"]["totals_by_line"] or {}
            for line_str, sides in totals.items():
                try:
                    line = float(line_str)
                except Exception:
                    continue

                components = asian_total_components(line)
                if not components:
                    continue

                p_over_raw = 0.0
                p_under_raw = 0.0
                p_push_w = 0.0
                for comp_line, w in components:
                    oup = ou_probs_for_line(lam_home, lam_away, comp_line, MAX_GOALS)
                    p_over_raw += w * float(oup["p_over"])
                    p_under_raw += w * float(oup["p_under"])
                    p_push_w += w * float(oup.get("p_push", 0.0))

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

                # p_implied win consistente con push (si tenemos ambos lados)
                p_imp_over = p_imp_under = None
                if odds_over and odds_under and odds_over > 0 and odds_under > 0:
                    ou_odds_complete_any = True
                    p_imp_over, p_imp_under = implied_win_probs_with_push(odds_over, odds_under, p_push_w)
                else:
                    # odds incompletas para esta lÃ­nea
                    if odds_over and odds_over > 0:
                        p_imp_over = 1.0 / odds_over
                    if odds_under and odds_under > 0:
                        p_imp_under = 1.0 / odds_under

                if odds_over and odds_over > 0:
                    p_imp = float(p_imp_over) if p_imp_over is not None else (1.0 / odds_over)
                    # ancla solo si tengo ambos lados (mejor proxy de vig)
                    p_over_model = anchor_prob(p_over_raw, p_imp, games_eff, ANCHOR_K) if (odds_under and odds_under > 0) else p_over_raw
                    p_over, _ = maybe_calibrate_prob("OU", p_over_model, calibrators)
                    ev = ev_decimal(p_over, odds_over, p_push_w)
                    edge_raw = p_over_raw - p_imp
                    edge = p_over - p_imp

                    candidates.append({
                        "market": "OU",
                        "pick": "OVER",
                        "line": line,
                        "p_hat": p_over,
                        "p_hat_raw": p_over_raw,
                        "p_hat_model": p_over_model,
                        "odds": odds_over,
                        "book": book_over,
                        "p_implied": p_imp,
                        "edge": edge,
                        "edge_raw": edge_raw,
                        "ev": ev,
                        "p_push": p_push_w,
                    })

                if odds_under and odds_under > 0:
                    p_imp = float(p_imp_under) if p_imp_under is not None else (1.0 / odds_under)
                    p_under_model = anchor_prob(p_under_raw, p_imp, games_eff, ANCHOR_K) if (odds_over and odds_over > 0) else p_under_raw
                    p_under, _ = maybe_calibrate_prob("OU", p_under_model, calibrators)
                    ev = ev_decimal(p_under, odds_under, p_push_w)
                    edge_raw = p_under_raw - p_imp
                    edge = p_under - p_imp

                    under_flags: List[str] = []
                    _p_btts_yes = float(probs.get("p_btts_yes", 0.0))
                    if _p_btts_yes > BTTS_UNDER_CONFLICT_BTTS_THRESHOLD and line <= BTTS_UNDER_CONFLICT_MAX_LINE:
                        under_flags.append("BTTS_CONFLICT")

                    candidates.append({
                        "market": "OU",
                        "pick": "UNDER",
                        "line": line,
                        "p_hat": p_under,
                        "p_hat_raw": p_under_raw,
                        "p_hat_model": p_under_model,
                        "odds": odds_under,
                        "book": book_under,
                        "p_implied": p_imp,
                        "edge": edge,
                        "edge_raw": edge_raw,
                        "ev": ev,
                        "p_push": p_push_w,
                        "flags": under_flags,
                    })

        if odds_ev and (odds_ev.get("best") or {}).get("totals_by_line") and not ou_odds_complete_any:
            flags.append("OU_ODDS_INCOMPLETE")

        # ---------------- BTTS candidates ----------------
        btts_odds_complete = False
        if odds_ev and (odds_ev.get("best") or {}).get("btts"):
            btts = odds_ev["best"]["btts"] or {}
            yes_q = btts.get("YES")
            no_q = btts.get("NO")

            imp_raw: Dict[str, float] = {}
            odds_yes = odds_no = None
            book_yes = book_no = None

            if yes_q:
                try:
                    odds_yes = float(yes_q["odds"])
                    book_yes = yes_q.get("book")
                    if odds_yes and odds_yes > 0:
                        imp_raw["YES"] = 1.0 / odds_yes
                except Exception:
                    odds_yes = None

            if no_q:
                try:
                    odds_no = float(no_q["odds"])
                    book_no = no_q.get("book")
                    if odds_no and odds_no > 0:
                        imp_raw["NO"] = 1.0 / odds_no
                except Exception:
                    odds_no = None

            btts_odds_complete = len(imp_raw) >= 2
            if not btts_odds_complete and (odds_yes or odds_no):
                flags.append("BTTS_ODDS_INCOMPLETE")

            imp_norm: Dict[str, float] = {}
            if btts_odds_complete:
                imp_sum = sum(imp_raw.values())
                if imp_sum > 0:
                    imp_norm = {k: (v / imp_sum) for k, v in imp_raw.items()}

            if odds_yes and odds_yes > 0:
                p_yes_raw = float(probs["p_btts_yes"])
                p_imp = float(imp_norm.get("YES") or (1.0 / odds_yes))
                p_yes_model = anchor_prob(p_yes_raw, p_imp, games_eff, ANCHOR_K)
                p_yes, _ = maybe_calibrate_prob("BTTS", p_yes_model, calibrators)
                ev = ev_decimal(p_yes, odds_yes, 0.0)
                edge_raw = p_yes_raw - p_imp
                edge = p_yes - p_imp

                candidates.append({
                    "market": "BTTS",
                    "pick": "YES",
                    "line": None,
                    "p_hat": p_yes,
                    "p_hat_raw": p_yes_raw,
                    "p_hat_model": p_yes_model,
                    "odds": odds_yes,
                    "book": book_yes,
                    "p_implied": p_imp,
                    "edge": edge,
                    "edge_raw": edge_raw,
                    "ev": ev,
                })

            if odds_no and odds_no > 0:
                p_no_raw = float(probs["p_btts_no"])
                p_imp = float(imp_norm.get("NO") or (1.0 / odds_no))
                p_no_model = anchor_prob(p_no_raw, p_imp, games_eff, ANCHOR_K)
                p_no, _ = maybe_calibrate_prob("BTTS", p_no_model, calibrators)
                ev = ev_decimal(p_no, odds_no, 0.0)
                edge_raw = p_no_raw - p_imp
                edge = p_no - p_imp

                candidates.append({
                    "market": "BTTS",
                    "pick": "NO",
                    "line": None,
                    "p_hat": p_no,
                    "p_hat_raw": p_no_raw,
                    "p_hat_model": p_no_model,
                    "odds": odds_no,
                    "book": book_no,
                    "p_implied": p_imp,
                    "edge": edge,
                    "edge_raw": edge_raw,
                    "ev": ev,
                })

        # ---------------- decision logic ----------------
        def pick_best(
            market: str,
            cand_list: List[Dict[str, Any]],
            ml_quality_ok: bool,
            ml_odds_ok: bool,
            ou_odds_ok_any: bool,
            btts_odds_ok: bool,
        ) -> Tuple[Dict[str, Any], str]:
            if market == "ML":
                p_min = P_MIN_ML
                ev_min = EV_MIN_ML
            elif market == "BTTS":
                p_min = P_MIN_BTTS
                ev_min = EV_MIN_BTTS
            else:
                p_min = P_MIN_OU
                ev_min = EV_MIN_OU

            suffixes: List[str] = []
            if market == "ML":
                if not ml_quality_ok:
                    suffixes.append("LOW_SAMPLE")
                if not ml_odds_ok:
                    suffixes.append("ODDS_INCOMPLETE")
            if market == "OU" and (odds_ev and (odds_ev.get("best") or {}).get("totals_by_line")) and not ou_odds_ok_any:
                suffixes.append("ODDS_INCOMPLETE")
            if market == "BTTS" and (odds_ev and (odds_ev.get("best") or {}).get("btts")) and not btts_odds_ok:
                suffixes.append("ODDS_INCOMPLETE")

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

            bettable: List[Dict[str, Any]] = []
            for c in cand_list:
                odds = c.get("odds")
                ev = c.get("ev")
                p_hat = c.get("p_hat")
                if odds is None or ev is None or p_hat is None:
                    continue

                if float(odds) < ODDS_MIN:
                    continue
                if market == "ML" and float(odds) > ODDS_MAX_ML:
                    continue
                if float(p_hat) < p_min:
                    continue
                if float(ev) < ev_min:
                    continue

                # outliers
                if float(odds) >= 3.0:
                    edge = c.get("edge")
                    if edge is not None and float(edge) > EDGE_MAX:
                        continue
                    if float(ev) > EV_MAX:
                        continue

                if c.get("pick") == "UNDER" and "BTTS_CONFLICT" in c.get("flags", []):
                    continue

                bettable.append(c)

            # bloqueos duros para ML (evita BET por datos frÃ¡giles)
            if market == "ML" and (not ml_quality_ok or not ml_odds_ok):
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
                return best, "BET"

            if cand_list:
                best = max(
                    cand_list,
                    key=lambda x: (
                        _smart_score(x),
                        float(x.get("ev") or -9999.0)
                    ),
                )
                return best, ("NO_BET_" + "_".join(suffixes) if suffixes else "NO_BET")

            # fallback sin odds (lean)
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
                    "p_implied": None,
                    "edge": None,
                    "edge_raw": None,
                    "ev": None,
                }, "LEAN_NO_ODDS")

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
                    "p_implied": None,
                    "edge": None,
                    "edge_raw": None,
                    "ev": None,
                }, "LEAN_NO_ODDS")

            best_ou = None
            for line in OU_LINES:
                comps = asian_total_components(float(line))
                if not comps:
                    continue
                p_over = p_under = 0.0
                for comp_line, w in comps:
                    oup = ou_probs_for_line(lam_home, lam_away, comp_line, MAX_GOALS)
                    p_over += w * float(oup["p_over"])
                    p_under += w * float(oup["p_under"])
                if best_ou is None or max(p_over, p_under) > float(best_ou["p_hat"]):
                    best_ou = {
                        "market": "OU",
                        "pick": "OVER" if p_over >= p_under else "UNDER",
                        "line": float(line),
                        "p_hat": max(p_over, p_under),
                        "p_hat_raw": max(p_over, p_under),
                        "odds": None,
                        "book": None,
                        "p_implied": None,
                        "edge": None,
                        "edge_raw": None,
                        "ev": None,
                    }
            return best_ou, "LEAN_NO_ODDS"

        ml_candidates = [c for c in candidates if c["market"] == "ML"]
        ou_candidates = [c for c in candidates if c["market"] == "OU"]
        btts_candidates = [c for c in candidates if c["market"] == "BTTS"]

        ml_quality_ok = (hh_games >= MIN_GAMES_SPLIT and aa_games >= MIN_GAMES_SPLIT)
        if not ml_quality_ok:
            flags.append("LOW_SAMPLE")

        best_ml_pick, ml_decision = pick_best("ML", ml_candidates, ml_quality_ok, ml_odds_complete, ou_odds_complete_any, btts_odds_complete)
        best_ou_pick, ou_decision = pick_best("OU", ou_candidates, ml_quality_ok, ml_odds_complete, ou_odds_complete_any, btts_odds_complete)
        best_btts_pick, btts_decision = pick_best("BTTS", btts_candidates, ml_quality_ok, ml_odds_complete, ou_odds_complete_any, btts_odds_complete)

        match_label = f"{home} vs {away}"
        pairs = [(best_ml_pick, ml_decision), (best_ou_pick, ou_decision), (best_btts_pick, btts_decision)]
        rows = pairs

        if ONE_PICK_PER_MATCH:
            bet_rows = [r for r in pairs if str(r[1] or "").startswith("BET")]
            if bet_rows:
                primary = max(bet_rows, key=lambda r: ((r[0].get("ev") if r[0].get("ev") is not None else -9999.0), (r[0].get("p_hat") if r[0].get("p_hat") is not None else 0.0)))
                rows = [(primary[0], "BET_PRIMARY")]
            else:
                rows = [] if not WRITE_NO_BET else [max(pairs, key=lambda r: (r[0].get("p_hat") or 0.0))]
        else:
            if not WRITE_NO_BET:
                rows = [r for r in pairs if str(r[1] or "").startswith("BET")]

        if BETS_ONLY:
            rows = [r for r in rows if str(r[1] or "").startswith("BET")]

        if not rows and not WRITE_NO_BET:
            continue

        def _pick_key(pick: Dict[str, Any]) -> Tuple[Any, Any, Any, Any]:
            return (pick.get("market"), pick.get("pick"), pick.get("line"), pick.get("odds"))

        def _pick_primary(rows_list: List[Tuple[Dict[str, Any], str]]) -> Optional[Dict[str, Any]]:
            # New logic: Best EV, subject to min probability guardrail
            # We want value, but not extreme longshots as "primary".
            # Let's demand p_hat >= 0.35 to consider it "primary worthy" if it has great EV.
            
            candidates = []
            for pick, _ in rows_list:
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
        def _bet_level(pick: Dict[str, Any], decision: Optional[str]) -> int:
            d = str(decision or "")
            if not d.startswith("BET"):
                return 3
            if primary_key and _pick_key(pick) == primary_key:
                return 1
            return 2

        books_count = len({c.get("book") for c in candidates if c.get("book")})
        saved_keys: Set[Tuple[Any, Any, Any, Any]] = set()

        api_text = format_api_prediction(ctx)

        for best_pick, decision in rows:
            row_flags = list(flags)
            if primary_key and _pick_key(best_pick) == primary_key:
                row_flags.append("PRIMARY")
            best_pick["_final_flags"] = row_flags.copy()
            saved_keys.add(_pick_key(best_pick))
            flags_str = ",".join(sorted(set(row_flags))) if row_flags else ""
            bet_level = _bet_level(best_pick, decision)
            best_pick["_bet_level"] = bet_level
            best_pick["bet"] = bet_level

            tsv_lines.append("\t".join([
                run_id,
                created_at_utc,
                str(kickoff_utc),
                home,
                away,
                match_label,
                match_id,
                str(best_pick.get("market") or ""),
                str(best_pick.get("pick") or ""),
                "" if best_pick.get("line") is None else str(best_pick.get("line")),
                "" if best_pick.get("odds") is None else f'{float(best_pick["odds"]):.3f}',
                "" if best_pick.get("book") is None else str(best_pick.get("book")),
                str(books_count),
                f"{lam_home:.4f}",
                f"{lam_away:.4f}",
                f'{probs["p_home"]:.4f}',
                f'{probs["p_draw"]:.4f}',
                f'{probs["p_away"]:.4f}',
                f'{best_pick["p_hat"]:.4f}' if best_pick.get("p_hat") is not None else "",
                f'{best_pick["p_implied"]:.4f}' if best_pick.get("p_implied") is not None else "",
                f'{best_pick["edge"]:.4f}' if best_pick.get("edge") is not None else "",
                f'{best_pick["edge_raw"]:.4f}' if best_pick.get("edge_raw") is not None else "",
                "" if best_pick.get("ev") is None else f'{best_pick["ev"]:.4f}',
                str(hh_games),
                str(aa_games),
                str(decision),
                flags_str,
                str(bet_level),
                "",
                api_text,
            ]))

        out.append({
            "match": m,
            "model": {
                "lambda_home": lam_home,
                "lambda_away": lam_away,
                "probs": probs,
                "league_avg_total_goals": league_total,
            },
            "quality": {
                "hh_games": hh_games,
                "aa_games": aa_games,
                "games_eff": games_eff,
                "ml_quality_ok": ml_quality_ok,
                "ml_odds_complete": ml_odds_complete,
                "ou_odds_complete_any": ou_odds_complete_any,
                "btts_odds_complete": btts_odds_complete,
            },
            "odds_match": {"found": bool(odds_ev), "swapped": swapped, "event": odds_ev},
            "candidates_value": candidates,
            "best_ml_pick": {"decision": ml_decision, "pick": best_ml_pick},
            "best_ou_pick": {"decision": ou_decision, "pick": best_ou_pick},
            "best_btts_pick": {"decision": btts_decision, "pick": best_btts_pick},
            "flags": sorted(set(flags)),
        })

    Path(OUT_PATH).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(OUT_TSV).write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    print(f"OK -> {OUT_PATH} (items={len(out)})")
    print(f"OK -> {OUT_TSV}")
    if PRINT_PICKS_LOG:
        print("PICKS_LOG_START")
        print("\n".join(tsv_lines))
        print("PICKS_LOG_END")

if __name__ == "__main__":
    main()

