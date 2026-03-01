# =========================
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
LEAGUE = "mls"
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
OUT_TSV = os.getenv(
    "OUT_TSV",
    f"./out/{LEAGUE}/picks_{DAY}.tsv" if DAY else f"./out/{LEAGUE}/picks.tsv",
)
PRINT_PICKS_LOG = os.getenv("PRINT_PICKS_LOG", "false").lower() == "true"

# =========================
# Config (MLS)
# =========================
MLS_CONFIG = {
    "MAX_GOALS": 10,

    # Shrinkage: 6.0 da más peso a data existente en early season
    # Con 2 juegos: w=2/8=25% modelo (antes 2/10=20%)
    "SHRINK_K": 6.0,
    "XG_WEIGHT": 0.40,
    "XG_MIN_GAMES": 5,
    "H2H_WEIGHT": 0.20,
    "H2H_MIN_N": 3,
    "H2H_RECENT_N": 7,
    "H2H_BTTS_MIN_N": 3,
    "H2H_BTTS_WEIGHT": 0.30,
    "H2H_BTTS_RECENT_N": 7,

    # odds/lines — MLS promedia ~2.9 goles/partido
    "OU_LINES": [2.5, 3.0, 3.5],
    # Permite 4.5 solo si hay valor claro
    "OU_HIGH_LINE_MIN": 4.5,
    "OU_HIGH_P_MIN": 0.55,
    "OU_HIGH_EV_MIN": 0.04,
    "OU_HIGH_EDGE_MIN": 0.03,
    "OU_HIGH_REQUIRE_TWO_SIDED": True,
    # Selecciona la linea OU mas cercana al total esperado
    "OU_LINE_GAP": 0.40,
    "ALLOWED_STATUS": {"SCHEDULED", "TIMED"},

    # betting rules
    "ODDS_MIN": 1.30,
    "P_MIN_ML": 0.42,
    "EV_MIN_ML": 0.02,
    "P_MIN_OU": 0.46,
    "EV_MIN_OU": 0.02,

    # BTTS separado
    "P_MIN_BTTS": 0.48,
    "EV_MIN_BTTS": 0.02,

    # guardrails
    "ODDS_MAX_ML": 4.50,
    "EDGE_MAX": 0.20,
    "EV_MAX": 0.60,
    # EV discount (suave) para relajar vs el actual
    "EV_DISCOUNT": 0.97,
    # Dixon-Coles + Kelly
    "DC_RHO": -0.11,
    "KELLY_FRACTION": 0.10,

    # MLS: muestra mínima para activar quality_ok (EV floor relajado si < este valor)
    "MIN_GAMES_SPLIT": 2,

    # anclaje a mercado (evita falsos value con sample corto)
    # 8.0: más independencia del modelo vs mercado para early-season MLS
    # Con anchor_prob floor=1 y ANCHOR_K=8: games_eff=0 → w=1/9=11.1%
    # games_eff=2 → w=2/10=20%, games_eff=5 → w=5/13=38.5%
    "ANCHOR_TO_MARKET": True,
    "ANCHOR_K": 8.0,

    # Forma reciente como señal adicional cuando el split home/away es escaso
    # Se activa cuando hh_games o aa_games < FORM_MIN_GAMES
    "FORM_WEIGHT": 0.20,      # peso máximo de la forma reciente sobre las lambdas base
    "FORM_MIN_GAMES": 3,      # umbral: si el split tiene < N juegos, activamos la forma

    # Normaliza (suave) lambdas al promedio total de goles de liga del contexto
    "TOTAL_NORM_TO_LEAGUE_AVG": False,
    "TOTAL_NORM_EPS": 0.20,

    # descanso/injuries (ajustes suaves)
    "REST_SHORT_DAYS": 3.0,
    "REST_PENALTY_PER_DAY": 0.06,
    "REST_PENALTY_MAX": 0.25,
    "INJURY_PENALTY_PER_PLAYER": 0.03,
    "INJURY_PENALTY_KEY_PLAYER": 0.15,
    "INJURY_PENALTY_MAX": 0.20,
    "LINEUP_PENALTY_PER_MISSING": 0.04,
    "LINEUP_PENALTY_MAX": 0.20,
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
}

# ===== unpack config =====
MAX_GOALS = int(MLS_CONFIG["MAX_GOALS"])
SHRINK_K = float(MLS_CONFIG["SHRINK_K"])
XG_WEIGHT = float(MLS_CONFIG.get("XG_WEIGHT", 0.0))
XG_MIN_GAMES = int(MLS_CONFIG.get("XG_MIN_GAMES", 5))
H2H_WEIGHT = float(MLS_CONFIG["H2H_WEIGHT"])
H2H_MIN_N = int(MLS_CONFIG["H2H_MIN_N"])
H2H_RECENT_N = int(MLS_CONFIG["H2H_RECENT_N"])
H2H_BTTS_MIN_N = int(MLS_CONFIG["H2H_BTTS_MIN_N"])
H2H_BTTS_WEIGHT = float(MLS_CONFIG["H2H_BTTS_WEIGHT"])
H2H_BTTS_RECENT_N = int(MLS_CONFIG["H2H_BTTS_RECENT_N"])
OU_LINES = list(MLS_CONFIG["OU_LINES"])
OU_LINE_MIN = min(OU_LINES) if OU_LINES else None
OU_LINE_MAX = max(OU_LINES) if OU_LINES else None
OU_HIGH_LINE_MIN = float(MLS_CONFIG["OU_HIGH_LINE_MIN"])
OU_HIGH_P_MIN = float(MLS_CONFIG["OU_HIGH_P_MIN"])
OU_HIGH_EV_MIN = float(MLS_CONFIG["OU_HIGH_EV_MIN"])
OU_HIGH_EDGE_MIN = float(MLS_CONFIG["OU_HIGH_EDGE_MIN"])
OU_HIGH_REQUIRE_TWO_SIDED = bool(MLS_CONFIG["OU_HIGH_REQUIRE_TWO_SIDED"])
OU_LINE_GAP = float(MLS_CONFIG["OU_LINE_GAP"])
ALLOWED_STATUS = set(MLS_CONFIG["ALLOWED_STATUS"])

ODDS_MIN = float(MLS_CONFIG["ODDS_MIN"])
P_MIN_ML = float(MLS_CONFIG["P_MIN_ML"])
EV_MIN_ML = float(MLS_CONFIG["EV_MIN_ML"])
P_MIN_OU = float(MLS_CONFIG["P_MIN_OU"])
EV_MIN_OU = float(MLS_CONFIG["EV_MIN_OU"])
P_MIN_BTTS = float(MLS_CONFIG["P_MIN_BTTS"])
EV_MIN_BTTS = float(MLS_CONFIG["EV_MIN_BTTS"])

ODDS_MAX_ML = float(MLS_CONFIG["ODDS_MAX_ML"])
EDGE_MAX = float(MLS_CONFIG["EDGE_MAX"])
EV_MAX = float(MLS_CONFIG["EV_MAX"])
EV_DISCOUNT = float(MLS_CONFIG["EV_DISCOUNT"])
DC_RHO = float(MLS_CONFIG["DC_RHO"])
KELLY_FRACTION = float(MLS_CONFIG["KELLY_FRACTION"])
MIN_GAMES_SPLIT = int(MLS_CONFIG["MIN_GAMES_SPLIT"])

ANCHOR_TO_MARKET = bool(MLS_CONFIG["ANCHOR_TO_MARKET"])
ANCHOR_K = float(MLS_CONFIG["ANCHOR_K"])
FORM_WEIGHT = float(MLS_CONFIG["FORM_WEIGHT"])
FORM_MIN_GAMES = int(MLS_CONFIG["FORM_MIN_GAMES"])

TOTAL_NORM_TO_LEAGUE_AVG = bool(MLS_CONFIG["TOTAL_NORM_TO_LEAGUE_AVG"])
TOTAL_NORM_EPS = float(MLS_CONFIG["TOTAL_NORM_EPS"])

REST_SHORT_DAYS = float(MLS_CONFIG["REST_SHORT_DAYS"])
REST_PENALTY_PER_DAY = float(MLS_CONFIG["REST_PENALTY_PER_DAY"])
REST_PENALTY_MAX = float(MLS_CONFIG["REST_PENALTY_MAX"])
INJURY_PENALTY_PER_PLAYER = float(MLS_CONFIG["INJURY_PENALTY_PER_PLAYER"])
INJURY_PENALTY_KEY_PLAYER = float(MLS_CONFIG.get("INJURY_PENALTY_KEY_PLAYER", 0.15))
INJURY_PENALTY_MAX = float(MLS_CONFIG["INJURY_PENALTY_MAX"])
LINEUP_PENALTY_PER_MISSING = float(MLS_CONFIG["LINEUP_PENALTY_PER_MISSING"])
LINEUP_PENALTY_MAX = float(MLS_CONFIG["LINEUP_PENALTY_MAX"])

KEY_PLAYERS_PATH = os.path.join(DATA_DIR, "mls_key_players.json")
SHOTS_WEIGHT = float(MLS_CONFIG["SHOTS_WEIGHT"])
POSSESSION_WEIGHT = float(MLS_CONFIG["POSSESSION_WEIGHT"])
CORNERS_WEIGHT = float(MLS_CONFIG["CORNERS_WEIGHT"])
CARDS_WEIGHT = float(MLS_CONFIG["CARDS_WEIGHT"])
STAT_ADJ_MAX = float(MLS_CONFIG["STAT_ADJ_MAX"])

ONE_PICK_PER_MATCH = bool(MLS_CONFIG["ONE_PICK_PER_MATCH"])
BETS_ONLY = bool(MLS_CONFIG["BETS_ONLY"])
WRITE_NO_BET = bool(MLS_CONFIG["WRITE_NO_BET"])
MATCH_TIME_TOL_MIN = int(MLS_CONFIG["MATCH_TIME_TOL_MIN"])

# =========================
# Helpers
# =========================
def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def ev_min_by_odds(odds: float, base: float) -> float:
    o = float(odds or 0.0)
    if 1.30 <= o < 1.50:
        return max(base, 0.02)
    if 1.50 <= o < 2.00:
        return max(base, 0.01)
    return max(base, 0.005)

def p_min_ml_for_odds(odds: float) -> float:
    """
    P_MIN dinámico para ML:
      - favoritos: mantenemos el filtro duro
      - underdogs: permitimos p_hat < 0.50 si hay EV/edge real
    """
    o = float(odds or 0.0)
    if o >= 3.0:
        return 0.35
    if o >= 2.40:
        return 0.39
    if o >= 2.00:
        return 0.42
    return P_MIN_ML  # default (favoritos)

def parse_iso_z(s: str) -> datetime:
    """
    Soporta:
      - '2026-01-08 20:00:00+00'
      - '2026-01-08T20:00:00Z'
      - '2026-01-08T20:00:00+00:00'
    """
    if not s:
        raise ValueError("Empty datetime")
    ss = str(s).strip()
    ss = ss.replace("Z", "+00:00")
    # API-Football a veces regresa "+00" (sin minutos)
    if re.search(r"[+-]\d{2}$", ss):
        ss = ss + ":00"
    return datetime.fromisoformat(ss).astimezone(timezone.utc)

# =========================
# Team normalize
# =========================
STOPWORDS = {"fc", "afc", "cf", "sc", "ac", "the", "club", "de", "futbol", "fútbol"}

ALIASES_BY_LEAGUE = {
    "mls": {
        # Eastern Conference
        "atlanta united": "atlanta united",
        "charlotte": "charlotte",
        "chicago fire": "chicago fire",
        "cincinnati": "cincinnati",
        "columbus crew": "columbus",
        "dc united": "dc united",
        "d c united": "dc united",
        "montreal": "montreal",
        "cf montreal": "montreal",
        "club de foot montreal": "montreal",
        "nashville": "nashville",
        "new england revolution": "new england",
        "new york city": "nycfc",
        "new york city fc": "nycfc",
        "new york red bulls": "ny red bulls",
        "red bulls": "ny red bulls",
        "orlando city": "orlando",
        "philadelphia union": "philadelphia",
        "toronto": "toronto",
        "inter miami": "inter miami",
        # Western Conference
        "austin": "austin",
        "colorado rapids": "colorado",
        "dallas": "dallas",
        "fc dallas": "dallas",
        "houston dynamo": "houston",
        "la galaxy": "la galaxy",
        "los angeles galaxy": "la galaxy",
        "lafc": "lafc",
        "los angeles fc": "lafc",
        "minnesota united": "minnesota",
        "portland timbers": "portland",
        "real salt lake": "real salt lake",
        "san jose earthquakes": "san jose",
        "seattle sounders": "seattle",
        "sporting kansas city": "sporting kc",
        "st louis city": "st louis",
        "st louis city sc": "st louis",
        "vancouver whitecaps": "vancouver",
        "san diego": "san diego",
        "san diego fc": "san diego",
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

# =========================
# Math helpers
# =========================
def poisson_pmf(k: int, lam: float) -> float:
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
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
        "p_btts_no": 1.0 - p_btts_yes,
    }

def dixon_coles_adjustment(home_goals: int, away_goals: int, lh: float, la: float, rho: float) -> float:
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
    p_btts_yes = p_btts_yes / total_p
    return {
        "p_home": p_home / total_p,
        "p_draw": p_draw / total_p,
        "p_away": p_away / total_p,
        "p_btts_yes": p_btts_yes,
        "p_btts_no": 1.0 - p_btts_yes,
    }

def shrink_btts_prob(p_yes: float, games_eff: int, min_games: int = 6) -> float:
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

def asian_total_components(line: float) -> List[Tuple[float, float]]:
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

def anchor_prob(p_hat: float, p_market: float, games_eff: int, k: float) -> float:
    p_hat = _clamp(float(p_hat), 0.0, 1.0)
    p_market = _clamp(float(p_market), 0.0, 1.0)
    if not ANCHOR_TO_MARKET:
        return p_hat
    # Floor: always give the model a minimum voice (1 virtual game)
    # so that early-season picks are not 100% market-anchored.
    gs = max(1, int(games_eff or 0))
    kk = max(0.0, float(k))
    if kk <= 0:
        return p_hat
    w = gs / (gs + kk)
    return _clamp(w * p_hat + (1.0 - w) * p_market, 0.0, 1.0)

def normalize_lambdas_to_league_avg(lh: float, la: float, league_avg_total: float) -> Tuple[float, float]:
    if not TOTAL_NORM_TO_LEAGUE_AVG:
        return lh, la
    s = lh + la
    if s <= 1e-9 or league_avg_total <= 1e-9:
        return lh, la
    raw_scale = league_avg_total / s
    scale = _clamp(raw_scale, 1.0 - TOTAL_NORM_EPS, 1.0 + TOTAL_NORM_EPS)
    return lh * scale, la * scale

def implied_probs_two_way(odds_a: float, odds_b: float) -> Tuple[float, float]:
    ia = 1.0 / odds_a
    ib = 1.0 / odds_b
    s = ia + ib
    if s <= 0:
        return ia, ib
    return ia / s, ib / s

def implied_win_probs_with_push(odds_over: float, odds_under: float, p_push: float) -> Tuple[float, float]:
    p_push = _clamp(float(p_push or 0.0), 0.0, 1.0)
    p_over_share, p_under_share = implied_probs_two_way(float(odds_over), float(odds_under))
    mass = 1.0 - p_push
    return _clamp(p_over_share * mass, 0.0, 1.0), _clamp(p_under_share * mass, 0.0, 1.0)

def break_even_p_win(odds: float, p_push: float = 0.0) -> float:
    odds = float(odds or 0.0)
    if odds <= 0:
        return 1.0
    p_push = _clamp(float(p_push or 0.0), 0.0, 1.0)
    return _clamp((1.0 - p_push) / odds, 0.0, 1.0)

def allow_high_ou_line(
    line: float,
    p_hat: Optional[float],
    edge: Optional[float],
    ev: Optional[float],
    two_sided: bool,
) -> bool:
    if line < OU_HIGH_LINE_MIN:
        return True
    if OU_HIGH_REQUIRE_TWO_SIDED and not two_sided:
        return False
    if p_hat is None or edge is None or ev is None:
        return False
    try:
        if float(p_hat) < OU_HIGH_P_MIN:
            return False
        if float(edge) < OU_HIGH_EDGE_MIN:
            return False
        if float(ev) < OU_HIGH_EV_MIN:
            return False
    except Exception:
        return False
    return True

# =========================
# Injuries / rest / lineup / stats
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
        
        is_key = False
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
    penalty = missing * LINEUP_PENALTY_PER_MISSING
    penalty = _clamp(penalty, 0.0, LINEUP_PENALTY_MAX)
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

    possession_ratio = None
    home_poss = _ctx_float(ctx.get("home_possession"))
    away_poss = _ctx_float(ctx.get("away_possession"))
    if home_poss is not None and away_poss is not None and away_poss > 0:
        possession_ratio = home_poss / away_poss
    lam_home, lam_away = _apply_ratio_adjustment(lam_home, lam_away, possession_ratio, POSSESSION_WEIGHT)

    corners_ratio = None
    home_corners = _ctx_float(ctx.get("home_corners"))
    away_corners = _ctx_float(ctx.get("away_corners"))
    if home_corners is not None and away_corners is not None and away_corners > 0:
        corners_ratio = home_corners / away_corners
    lam_home, lam_away = _apply_ratio_adjustment(lam_home, lam_away, corners_ratio, CORNERS_WEIGHT)

    home_yellows = _ctx_float(ctx.get("home_yellow_cards")) or 0.0
    away_yellows = _ctx_float(ctx.get("away_yellow_cards")) or 0.0
    home_reds = _ctx_float(ctx.get("home_red_cards")) or 0.0
    away_reds = _ctx_float(ctx.get("away_red_cards")) or 0.0
    home_cards = home_yellows + 2.0 * home_reds
    away_cards = away_yellows + 2.0 * away_reds
    cards_ratio = (away_cards + 1.0) / (home_cards + 1.0)
    lam_home, lam_away = _apply_ratio_adjustment(lam_home, lam_away, cards_ratio, CARDS_WEIGHT)

    return lam_home, lam_away

# =========================
# H2H helpers (API-Football)
# =========================
def _h2h_summary(
    enriched_item: Dict[str, Any],
    home: str,
    away: str,
    recent_n: int | None = None,
) -> Optional[Dict[str, Any]]:
    h2h = (enriched_item or {}).get("head2head") or {}
    matches = h2h.get("response") or []
    if not matches:
        return None

    home_n = norm_team(home)
    away_n = norm_team(away)

    rows: List[Tuple[datetime, int, int]] = []
    outcomes: List[Tuple[int, int]] = []

    for m in matches:
        teams = m.get("teams") or {}
        goals = m.get("goals") or {}
        fixture = m.get("fixture") or {}
        th = (teams.get("home") or {}).get("name")
        ta = (teams.get("away") or {}).get("name")
        hg = goals.get("home")
        ag = goals.get("away")
        if not th or not ta or not isinstance(hg, int) or not isinstance(ag, int):
            continue

        th_n = norm_team(th)
        ta_n = norm_team(ta)

        if th_n == home_n and ta_n == away_n:
            hgf, agf = hg, ag
        elif th_n == away_n and ta_n == home_n:
            hgf, agf = ag, hg
        else:
            continue
        date = fixture.get("date")
        if date:
            try:
                dt = datetime.fromisoformat(str(date).replace("Z", "+00:00"))
            except Exception:
                dt = None
        else:
            dt = None
        if dt is not None:
            rows.append((dt, hgf, agf))
        else:
            outcomes.append((hgf, agf))

    rows.sort(reverse=True, key=lambda r: r[0])
    if isinstance(recent_n, int) and recent_n > 0:
        rows = rows[:recent_n]
    outcomes.extend([(hgf, agf) for _, hgf, agf in rows])

    n = len(outcomes)
    if n == 0:
        return None

    home_gf = away_gf = 0
    home_w = away_w = draws = 0
    btts_yes = 0
    for hgf, agf in outcomes:
        home_gf += hgf
        away_gf += agf
        if hgf > agf:
            home_w += 1
        elif hgf < agf:
            away_w += 1
        else:
            draws += 1
        if hgf > 0 and agf > 0:
            btts_yes += 1

    return {
        "n": n,
        "home_gf_pg": home_gf / n,
        "away_gf_pg": away_gf / n,
        "home_w": home_w,
        "away_w": away_w,
        "draws": draws,
        "btts_yes": btts_yes,
    }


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

    home_n = norm_team(home)
    away_n = norm_team(away)

    best = None
    best_diff = 10**18
    swapped_best = False
    tol = MATCH_TIME_TOL_MIN * 60

    for ev in odds_by_day.get(day, []):
        ko = ev.get("kickoff_utc")
        if not ko:
            continue
        try:
            dt2 = parse_iso_z(ko)
        except Exception:
            continue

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

# =========================
# Main
# =========================
def main() -> None:
    ctx_data = load_json_if_exists(CONTEXT_PATH)
    enr_data = load_json_if_exists(ENRICHED_PATH)
    odds_data = load_json_if_exists(ODDS_PATH)

    if not ctx_data:
        os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)
        os.makedirs(os.path.dirname(OUT_TSV) or ".", exist_ok=True)
        Path(OUT_PATH).write_text(json.dumps([], ensure_ascii=False, indent=2), encoding="utf-8")
        Path(OUT_TSV).write_text("", encoding="utf-8")
        print(f"OK -> {OUT_PATH} (items=0)")
        print(f"OK -> {OUT_TSV}")
        return

    if not enr_data:
        raise SystemExit(f"No existe ENRICHED_PATH: {ENRICHED_PATH}")

    enriched_by_id: Dict[str, Any] = {}
    for it in enr_data:
        mid = str(it.get("match_id") or it.get("id") or "")
        if mid:
            enriched_by_id[mid] = it

    odds_by_day = build_odds_index(odds_data or [])

    calibrators, _ = load_or_train_calibrators(LEAGUE)

    # Load Key Players
    key_players_map = {}
    if os.path.exists(KEY_PLAYERS_PATH):
        try:
            raw_kp = json.loads(Path(KEY_PLAYERS_PATH).read_text(encoding="utf-8"))
            for team, players in raw_kp.items():
                key_players_map[norm_team(team)] = set(players)
            print(f"Cargados key players para {len(key_players_map)} equipos.")
        except Exception:
            pass

    run_id = uuid.uuid4().hex
    created_at_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    out: List[Dict[str, Any]] = []
    tsv_lines: List[str] = []
    tsv_lines.append("\t".join([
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
    ]))

    for m in ctx_data:
        match = m.get("match") or m
        status = match.get("status")
        if status and status not in ALLOWED_STATUS:
            continue

        home = match.get("home") or ""
        away = match.get("away") or ""
        kickoff_utc = match.get("utc_kickoff") or match.get("utcDate") or ""
        match_id = str(match.get("match_id") or match.get("id") or "")

        if not home or not away or not kickoff_utc:
            continue

        ctx = m.get("context") or match.get("context") or {}

        league_total = float(ctx.get("league_avg_total_goals", 2.6))
        lh_gpg = float(ctx.get("league_home_gpg", 1.30))
        la_gpg = float(ctx.get("league_away_gpg", 1.10))

        hh = ctx.get("home_home") or ctx.get("home_home_split") or {}
        aa = ctx.get("away_away") or ctx.get("away_away_split") or {}

        hh_games, hh_gf_pg, hh_ga_pg = per_game_rates(hh)
        aa_games, aa_gf_pg, aa_ga_pg = per_game_rates(aa)

        home_attack_raw = safe_div(hh_gf_pg, lh_gpg)
        home_def_raw = safe_div(hh_ga_pg, la_gpg)
        away_attack_raw = safe_div(aa_gf_pg, la_gpg)
        away_def_raw = safe_div(aa_ga_pg, lh_gpg)

        home_attack = shrink_ratio(home_attack_raw, hh_games, SHRINK_K)
        home_def = shrink_ratio(home_def_raw, hh_games, SHRINK_K)
        away_attack = shrink_ratio(away_attack_raw, aa_games, SHRINK_K)
        away_def = shrink_ratio(away_def_raw, aa_games, SHRINK_K)

        lam_home_goals = lh_gpg * home_attack * away_def
        lam_away_goals = la_gpg * away_attack * home_def

        # --- Blend con forma reciente cuando el split home/away tiene pocas muestras ---
        # Cuando un equipo lleva pocos partidos en casa / fuera, la forma reciente
        # general (todos sus partidos) es más informativa que el split con muestra bajía.
        home_form_ctx = ctx.get("home_form") or {}
        away_form_ctx = ctx.get("away_form") or {}
        home_form_n = int(home_form_ctx.get("n") or 0)
        away_form_n = int(away_form_ctx.get("n") or 0)

        # gf_pg y ga_pg de la forma reciente (todos los partidos)
        home_form_gf_pg = safe_div(float(home_form_ctx.get("gf") or 0), max(1, home_form_n))
        home_form_ga_pg = safe_div(float(home_form_ctx.get("ga") or 0), max(1, home_form_n))
        away_form_gf_pg = safe_div(float(away_form_ctx.get("gf") or 0), max(1, away_form_n))
        away_form_ga_pg = safe_div(float(away_form_ctx.get("ga") or 0), max(1, away_form_n))

        if hh_games < FORM_MIN_GAMES and home_form_n >= 1:
            # Peso del blend: crece a medida que el split tiene MENOS juegos
            w_form_h = _clamp(FORM_WEIGHT * (1.0 - hh_games / FORM_MIN_GAMES), 0.0, FORM_WEIGHT)
            # Lambda de forma: attack desde gf_pg vs promedio de liga, defense desde ga_pg
            lam_home_from_form = lh_gpg * safe_div(home_form_gf_pg, lh_gpg) * safe_div(away_form_ga_pg, la_gpg)
            lam_home_goals = (1.0 - w_form_h) * lam_home_goals + w_form_h * _clamp(lam_home_from_form, 0.3, 5.0)

        if aa_games < FORM_MIN_GAMES and away_form_n >= 1:
            w_form_a = _clamp(FORM_WEIGHT * (1.0 - aa_games / FORM_MIN_GAMES), 0.0, FORM_WEIGHT)
            lam_away_from_form = la_gpg * safe_div(away_form_gf_pg, la_gpg) * safe_div(home_form_ga_pg, lh_gpg)
            lam_away_goals = (1.0 - w_form_a) * lam_away_goals + w_form_a * _clamp(lam_away_from_form, 0.3, 5.0)

        # --- xG Integration ---
        # Try to get xG stats from enriched item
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
            lam_home_xg = (xg_h_for + xg_a_ag) / 2.0
        if xg_a_for > 0 and xg_h_ag > 0:
            lam_away_xg = (xg_a_for + xg_h_ag) / 2.0

        # Blend xG progresivo: el peso crece suavemente con los juegos disponibles
        # (evita el corte abrupto de 0%→40% al llegar a XG_MIN_GAMES)
        w_xg = XG_WEIGHT * shrink_ratio(1.0, hh_games, k=float(XG_MIN_GAMES)) if (xg_h_for > 0 or xg_a_for > 0) else 0.0
        w_xg = _clamp(w_xg, 0.0, XG_WEIGHT)

        lam_home = (1.0 - w_xg) * lam_home_goals + w_xg * lam_home_xg
        lam_away = (1.0 - w_xg) * lam_away_goals + w_xg * lam_away_xg

        # H2H merge (preferir ctx si viene)
        h2h_matches = _ctx_int(ctx.get("h2h_matches"))
        h2h_home_goals = _ctx_int(ctx.get("h2h_home_goals"))
        h2h_away_goals = _ctx_int(ctx.get("h2h_away_goals"))
        if h2h_matches is not None and h2h_home_goals is not None and h2h_away_goals is not None:
            if h2h_matches >= H2H_MIN_N and H2H_WEIGHT > 0:
                total_goals = h2h_home_goals + h2h_away_goals
                if total_goals > 0:
                    total_lambda = lam_home + lam_away
                    home_share = h2h_home_goals / total_goals
                    away_share = h2h_away_goals / total_goals
                    lam_home = (1.0 - H2H_WEIGHT) * lam_home + H2H_WEIGHT * total_lambda * home_share
                    lam_away = (1.0 - H2H_WEIGHT) * lam_away + H2H_WEIGHT * total_lambda * away_share
        else:
            h2h_info = _h2h_summary(enriched_by_id.get(match_id, {}), home, away, recent_n=H2H_RECENT_N)
            if h2h_info and h2h_info.get("n", 0) >= H2H_MIN_N and H2H_WEIGHT > 0:
                lam_home = (1.0 - H2H_WEIGHT) * lam_home + H2H_WEIGHT * float(h2h_info["home_gf_pg"])
                lam_away = (1.0 - H2H_WEIGHT) * lam_away + H2H_WEIGHT * float(h2h_info["away_gf_pg"])

        # rest / injuries / lineup / stats
        home_rest = ctx.get("home_rest_days")
        away_rest = ctx.get("away_rest_days")
        
        h_inj_norm, h_inj_key, a_inj_norm, a_inj_key = _injury_counts(enriched_item, home, away, key_players_map)
        
        # Fallback to ctx if detailed is empty but ctx has data
        if (h_inj_norm + h_inj_key + a_inj_norm + a_inj_key) == 0:
            ih = _ctx_int(ctx.get("home_injuries"))
            ia = _ctx_int(ctx.get("away_injuries"))
            if ih is not None: h_inj_norm = ih
            if ia is not None: a_inj_norm = ia

        home_lineup = _ctx_int(ctx.get("home_lineup_starters"))
        away_lineup = _ctx_int(ctx.get("away_lineup_starters"))

        lam_home *= _rest_multiplier(home_rest) * _injury_multiplier(h_inj_norm, h_inj_key) * _lineup_multiplier(home_lineup)
        lam_away *= _rest_multiplier(away_rest) * _injury_multiplier(a_inj_norm, a_inj_key) * _lineup_multiplier(away_lineup)
        lam_home, lam_away = _apply_stat_adjustments(lam_home, lam_away, ctx)

        # suaviza totales hacia promedio de liga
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

        odds_ev, swapped = find_odds_for_match(odds_by_day, kickoff_utc, home, away)

        candidates: List[Dict[str, Any]] = []

        games_eff = min(hh_games, aa_games)
        probs["p_btts_yes"] = shrink_btts_prob(probs["p_btts_yes"], games_eff, min_games=6)
        probs["p_btts_no"] = 1.0 - probs["p_btts_yes"]

        base_flags: List[str] = []
        if games_eff < MIN_GAMES_SPLIT:
            base_flags.append("LOW_SAMPLE")
        if not odds_ev:
            base_flags.append("ODDS_NOT_FOUND")
        if swapped:
            base_flags.append("ODDS_SWAPPED")

        # ---------------- ML candidates ----------------
        if odds_ev and odds_ev.get("best", {}).get("ml"):
            ml = odds_ev["best"]["ml"]

            home_key = "AWAY" if swapped else "HOME"
            away_key = "HOME" if swapped else "AWAY"
            side_to_key = {"HOME": home_key, "DRAW": "DRAW", "AWAY": away_key}

            imp_raw: Dict[str, float] = {}
            odds_map: Dict[str, Tuple[float, Optional[str]]] = {}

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

            imp_norm: Dict[str, float] = {}
            if len(imp_raw) >= 3:
                imp_sum = sum(imp_raw.values())
                if imp_sum > 0:
                    imp_norm = {k: (v / imp_sum) for k, v in imp_raw.items()}

            for side in ["HOME", "DRAW", "AWAY"]:
                if side not in odds_map:
                    continue
                odds, book = odds_map[side]

                p_hat_raw = float(
                    probs["p_home"] if side == "HOME" else
                    probs["p_draw"] if side == "DRAW" else
                    probs["p_away"]
                )

                p_fair = imp_norm.get(side)
                p_hat_model = anchor_prob(p_hat_raw, float(p_fair), games_eff, ANCHOR_K) if p_fair is not None else p_hat_raw
                p_hat, was_cal = maybe_calibrate_prob("ML", p_hat_model, calibrators)

                ev = ev_decimal(p_hat, odds, 0.0)
                kelly_pct = calculate_kelly(p_hat, odds, KELLY_FRACTION)

                p_be = break_even_p_win(odds, 0.0)
                edge_raw = p_hat_raw - p_be
                edge = p_hat - p_be

                flags = list(base_flags)
                if len(imp_raw) < 3:
                    flags.append("ML_ODDS_INCOMPLETE")
                if was_cal:
                    flags.append("CALIBRATED")
                # API_DIVERGENCE: alerta cuando nuestro modelo difiere >10% del consenso de API-Football
                api_preds = ctx.get("api_predictions") or {}
                api_key_map = {"HOME": "api_prob_home", "DRAW": "api_prob_draw", "AWAY": "api_prob_away"}
                api_p = api_preds.get(api_key_map.get(side, ""))
                if api_p is not None:
                    try:
                        if abs(p_hat_raw - float(api_p)) > 0.10:
                            flags.append("API_DIVERGENCE")
                    except Exception:
                        pass

                candidates.append({
                    "market": "ML",
                    "pick": side,
                    "line": None,
                    "p_hat": p_hat,
                    "p_hat_raw": p_hat_raw,
                    "p_hat_model": p_hat_model,
                    "odds": odds,
                    "book": book,
                    "p_implied": p_be,
                    "p_fair": p_fair,
                    "edge": edge,
                    "edge_raw": edge_raw,
                    "ev": ev,
                    "kelly_pct": kelly_pct,
                    "flags": flags,
                })

        # ---------------- OU candidates (PATCHED) ----------------
        if odds_ev and odds_ev.get("best", {}).get("totals_by_line"):
            totals = odds_ev["best"]["totals_by_line"] or {}
            lam_total = lam_home + lam_away

            valid_lines: List[Tuple[str, float, Dict[str, Any]]] = []
            for line_str, sides in totals.items():
                try:
                    line = float(line_str)
                except Exception:
                    continue

                # Soporta x.0 / x.5 (si luego quieres 2.25/2.75 lo extendemos)
                if not (abs(line * 2 - round(line * 2)) < 1e-9):
                    continue

                # rango principal configurable (2.0–3.0), pero permite high lines si pasan filtro
                if OU_LINE_MIN is not None and OU_LINE_MAX is not None:
                    if line < OU_LINE_MIN or line > OU_LINE_MAX:
                        if line < OU_HIGH_LINE_MIN:
                            continue

                valid_lines.append((line_str, line, sides))

            if not valid_lines:
                pass
            else:
                # ✅ Recomendación: evalúa las 2 líneas más cercanas (mejor que solo 1)
                valid_lines_sorted = sorted(valid_lines, key=lambda item: abs(lam_total - item[1]))
                closest_lines = valid_lines_sorted[:2]

                # si está demasiado lejos la más cercana, descartamos todo
                if abs(lam_total - closest_lines[0][1]) > OU_LINE_GAP:
                    closest_lines = []

                for _, line, sides in closest_lines:
                    oup = ou_probs_for_line(lam_home, lam_away, line, MAX_GOALS)
                    p_over_raw = float(oup["p_over"])
                    p_under_raw = float(oup["p_under"])
                    p_push = float(oup.get("p_push", 0.0))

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

                    two_sided = bool(odds_over and odds_under and odds_over > 0 and odds_under > 0)

                    # ✅ IMPROVED: implied correcto con push cuando hay ambos lados
                    p_imp_over = p_imp_under = None
                    if two_sided:
                        p_imp_over, p_imp_under = implied_win_probs_with_push(
                            float(odds_over), float(odds_under), p_push
                        )
                    else:
                        # fallback: un solo lado (sin quitar vig, pero mejor que nada)
                        if odds_over and odds_over > 0:
                            p_imp_over = float(1.0 / float(odds_over))
                        if odds_under and odds_under > 0:
                            p_imp_under = float(1.0 / float(odds_under))

                    # -------- OVER --------
                    if odds_over and odds_over > 0 and p_imp_over is not None:
                        p_over_model = anchor_prob(p_over_raw, float(p_imp_over), games_eff, ANCHOR_K)
                        p_hat, was_cal = maybe_calibrate_prob("OU", p_over_model, calibrators)
                        ev = ev_decimal(p_hat, float(odds_over), p_push)
                        kelly_pct = calculate_kelly(p_hat, float(odds_over), KELLY_FRACTION)

                        edge_raw = p_over_raw - float(p_imp_over)
                        edge = p_hat - float(p_imp_over)

                        if not allow_high_ou_line(line, p_hat, edge, ev, two_sided):
                            pass
                        else:
                            flags = list(base_flags)
                            if not two_sided:
                                flags.append("ODDS_ONE_SIDED")
                            if was_cal:
                                flags.append("CALIBRATED")

                            candidates.append({
                                "market": "OU",
                                "pick": "OVER",
                                "line": line,
                                "p_hat": p_hat,
                                "p_hat_raw": p_over_raw,
                                "p_hat_model": p_over_model,
                                "odds": float(odds_over),
                                "book": book_over,
                                "p_implied": float(p_imp_over),
                            "edge": edge,
                            "edge_raw": edge_raw,
                            "ev": ev,
                            "kelly_pct": kelly_pct,
                            "p_push": p_push,
                            "flags": flags,
                        })

                    # -------- UNDER --------
                    if odds_under and odds_under > 0 and p_imp_under is not None:
                        p_under_model = anchor_prob(p_under_raw, float(p_imp_under), games_eff, ANCHOR_K)
                        p_hat, was_cal = maybe_calibrate_prob("OU", p_under_model, calibrators)
                        ev = ev_decimal(p_hat, float(odds_under), p_push)
                        kelly_pct = calculate_kelly(p_hat, float(odds_under), KELLY_FRACTION)

                        edge_raw = p_under_raw - float(p_imp_under)
                        edge = p_hat - float(p_imp_under)

                        if not allow_high_ou_line(line, p_hat, edge, ev, two_sided):
                            pass
                        else:
                            flags = list(base_flags)
                            if not two_sided:
                                flags.append("ODDS_ONE_SIDED")
                            if was_cal:
                                flags.append("CALIBRATED")

                            candidates.append({
                                "market": "OU",
                                "pick": "UNDER",
                                "line": line,
                                "p_hat": p_hat,
                                "p_hat_raw": p_under_raw,
                                "p_hat_model": p_under_model,
                                "odds": float(odds_under),
                                "book": book_under,
                                "p_implied": float(p_imp_under),
                            "edge": edge,
                            "edge_raw": edge_raw,
                            "ev": ev,
                            "kelly_pct": kelly_pct,
                            "p_push": p_push,
                            "flags": flags,
                        })


        # ---------------- BTTS candidates ----------------
        if odds_ev and odds_ev.get("best", {}).get("btts"):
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
                    if odds_yes > 0:
                        imp_raw["YES"] = 1.0 / odds_yes
                except Exception:
                    odds_yes = None

            if no_q:
                try:
                    odds_no = float(no_q["odds"])
                    book_no = no_q.get("book")
                    if odds_no > 0:
                        imp_raw["NO"] = 1.0 / odds_no
                except Exception:
                    odds_no = None

            imp_norm: Dict[str, float] = {}
            if len(imp_raw) >= 2:
                imp_sum = sum(imp_raw.values())
                if imp_sum > 0:
                    imp_norm = {k: (v / imp_sum) for k, v in imp_raw.items()}

            if odds_yes and odds_yes > 0:
                p_yes_raw = float(probs["p_btts_yes"])
                p_fair_yes = imp_norm.get("YES")
                p_yes_model = anchor_prob(p_yes_raw, p_fair_yes, games_eff, ANCHOR_K) if p_fair_yes is not None else p_yes_raw
                p_yes, was_cal = maybe_calibrate_prob("BTTS", p_yes_model, calibrators)
                ev = ev_decimal(p_yes, odds_yes, 0.0)
                kelly_pct = calculate_kelly(p_yes, odds_yes, KELLY_FRACTION)
                p_be = break_even_p_win(odds_yes, 0.0)
                edge_raw = p_yes_raw - p_be
                edge = p_yes - p_be
                flags = list(base_flags)
                if len(imp_raw) < 2:
                    flags.append("ODDS_ONE_SIDED")
                if was_cal:
                    flags.append("CALIBRATED")
                candidates.append({
                    "market": "BTTS",
                    "pick": "YES",
                    "line": None,
                    "p_hat": p_yes,
                    "p_hat_raw": p_yes_raw,
                    "p_hat_model": p_yes_model,
                    "odds": odds_yes,
                    "book": book_yes,
                    "p_implied": p_be,
                    "p_fair": p_fair_yes,
                    "edge": edge,
                    "edge_raw": edge_raw,
                    "ev": ev,
                    "kelly_pct": kelly_pct,
                    "flags": flags,
                })

            if odds_no and odds_no > 0:
                p_no_raw = float(probs["p_btts_no"])
                p_fair_no = imp_norm.get("NO")
                p_no_model = anchor_prob(p_no_raw, p_fair_no, games_eff, ANCHOR_K) if p_fair_no is not None else p_no_raw
                p_no, was_cal = maybe_calibrate_prob("BTTS", p_no_model, calibrators)
                ev = ev_decimal(p_no, odds_no, 0.0)
                kelly_pct = calculate_kelly(p_no, odds_no, KELLY_FRACTION)
                p_be = break_even_p_win(odds_no, 0.0)
                edge_raw = p_no_raw - p_be
                edge = p_no - p_be
                flags = list(base_flags)
                if len(imp_raw) < 2:
                    flags.append("ODDS_ONE_SIDED")
                if was_cal:
                    flags.append("CALIBRATED")
                candidates.append({
                    "market": "BTTS",
                    "pick": "NO",
                    "line": None,
                    "p_hat": p_no,
                    "p_hat_raw": p_no_raw,
                    "p_hat_model": p_no_model,
                    "odds": odds_no,
                    "book": book_no,
                    "p_implied": p_be,
                    "p_fair": p_fair_no,
                    "edge": edge,
                    "edge_raw": edge_raw,
                    "ev": ev,
                    "kelly_pct": kelly_pct,
                    "flags": flags,
                })

        # =========================
        # Selection (UPDATED)
        # =========================
        def pick_best(market: str, cand_list: List[Dict[str, Any]], ml_quality_ok: bool) -> Tuple[Dict[str, Any], str]:
            if market == "ML":
                ev_min = EV_MIN_ML
            elif market == "BTTS":
                ev_min = EV_MIN_BTTS
            else:
                ev_min = EV_MIN_OU

            decision_suffix = None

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
                sides_with_odds = {c.get("pick") for c in cand_list if c.get("odds") is not None}
                if len(sides_with_odds) < 3:
                    decision_suffix = decision_suffix or "ODDS_INCOMPLETE"

            bettable: List[Dict[str, Any]] = []
            for c in cand_list:
                odds = c.get("odds")
                ev = c.get("ev")
                p_hat = c.get("p_hat")
                edge = c.get("edge")

                if odds is None or ev is None or p_hat is None:
                    continue

                try:
                    odds = float(odds)
                    ev = float(ev)
                    p_hat = float(p_hat)
                except Exception:
                    continue

                if odds < ODDS_MIN:
                    continue
                if market == "ML" and odds > ODDS_MAX_ML:
                    continue

                # ML: P_MIN dinámico por odds (permite underdogs con EV>0)
                if market == "ML":
                    p_min = p_min_ml_for_odds(odds)
                elif market == "BTTS":
                    p_min = P_MIN_BTTS
                else:
                    p_min = P_MIN_OU

                if p_hat < p_min:
                    continue
                ev_floor = ev_min_by_odds(odds, ev_min)
                if not ml_quality_ok:
                    ev_floor += 0.01
                if ev < ev_floor:
                    continue

                # guardrails para longshots
                if odds >= 3.0:
                    if edge is not None:
                        try:
                            if float(edge) > EDGE_MAX:
                                continue
                        except Exception:
                            pass
                    if ev > EV_MAX:
                        continue

                bettable.append(c)

            # ✅ elegir por EV primero (luego edge, luego p_hat)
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

            # NO_BET: aún así devuelve el “mejor candidato” por EV/p_hat para logging
            if cand_list:
                best = max(
                    cand_list,
                    key=lambda x: (
                        _smart_score(x),
                        float(x.get("ev") or -9999.0)
                    ),
                )
                if decision_suffix:
                    return best, f"NO_BET_{decision_suffix}"
                return best, "NO_BET"

            # fallback lean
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
                    "flags": list(base_flags),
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
                    "flags": list(base_flags),
                }, "LEAN_NO_ODDS")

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
                        "p_implied": None,
                        "edge": None,
                        "edge_raw": None,
                        "ev": None,
                        "flags": list(base_flags),
                    }
            return best_ou, "LEAN_NO_ODDS"

        ml_candidates = [c for c in candidates if c["market"] == "ML"]
        ou_candidates = [c for c in candidates if c["market"] == "OU"]
        btts_candidates = [c for c in candidates if c["market"] == "BTTS"]

        ml_quality_ok = (hh_games >= MIN_GAMES_SPLIT and aa_games >= MIN_GAMES_SPLIT)

        best_ml_pick, ml_decision = pick_best("ML", ml_candidates, ml_quality_ok)
        best_ou_pick, ou_decision = pick_best("OU", ou_candidates, ml_quality_ok)
        best_btts_pick, btts_decision = pick_best("BTTS", btts_candidates, ml_quality_ok)

        match_label = f"{home} vs {away}"
        rows = [(best_ml_pick, ml_decision), (best_ou_pick, ou_decision), (best_btts_pick, btts_decision)]

        if BETS_ONLY:
            rows = [r for r in rows if str(r[1] or "").startswith("BET")]

        if not rows and not WRITE_NO_BET:
            continue

        def _pick_key(pick: Dict[str, Any]) -> Tuple[Any, Any, Any, Any]:
            return (pick.get("market"), pick.get("pick"), pick.get("line"), pick.get("odds"))

        # UPDATED: PRIMARY por EV (solo entre BET)
        def _pick_primary(rows_list: List[Tuple[Dict[str, Any], str]]) -> Optional[Dict[str, Any]]:
            best_pick = None
            best_score = None
            for pick, decision in rows_list:
                if not str(decision or "").startswith("BET"):
                    continue
                odds = pick.get("odds")
                p_hat = pick.get("p_hat")
                if odds is None or p_hat is None:
                    continue
                try:
                    odds_val = float(odds)
                    p_val = float(p_hat)
                except Exception:
                    continue

                ev_val = pick.get("ev")
                edge_val = pick.get("edge")
                try:
                    ev_val = float(ev_val) if ev_val is not None else -9999.0
                    edge_val = float(edge_val) if edge_val is not None else -9999.0
                except Exception:
                    ev_val, edge_val = -9999.0, -9999.0

                score = (ev_val, edge_val, p_val, odds_val)
                if best_pick is None or (best_score is not None and score > best_score) or best_score is None:
                    best_pick = pick
                    best_score = score
            return best_pick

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
            row_flags = list(best_pick.get("flags") or [])
            if primary_key and _pick_key(best_pick) == primary_key:
                row_flags.append("PRIMARY")
            best_pick["_final_flags"] = row_flags.copy()
            saved_keys.add(_pick_key(best_pick))
            flags_str = ",".join(row_flags)
            bet_level = _bet_level(best_pick, decision)
            best_pick["_bet_level"] = bet_level
            best_pick["bet"] = bet_level

            odds_out = ""
            if best_pick.get("odds") is not None:
                odds_out = f'{float(best_pick["odds"]):.3f}'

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
                odds_out,
                "" if best_pick.get("book") is None else str(best_pick["book"]),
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
                "" if best_pick.get("kelly_pct") is None else f'{best_pick["kelly_pct"]:.2f}',
                str(hh_games),
                str(aa_games),
                decision,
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
            },
            "odds_match": {
                "found": bool(odds_ev),
                "swapped": swapped,
                "event": odds_ev,
            },
            "candidates_value": candidates,
            "best_ml_pick": {"decision": ml_decision, "pick": best_ml_pick},
            "best_ou_pick": {"decision": ou_decision, "pick": best_ou_pick},
            "best_btts_pick": {"decision": btts_decision, "pick": best_btts_pick},
        })

    os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(OUT_TSV) or ".", exist_ok=True)
    Path(OUT_PATH).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(OUT_TSV).write_text("\n".join(tsv_lines), encoding="utf-8")

    print(f"OK -> {OUT_PATH} (items={len(out)})")
    print(f"OK -> {OUT_TSV}")
    if PRINT_PICKS_LOG:
        print("PICKS_LOG_START")
        print("\n".join(tsv_lines))
        print("PICKS_LOG_END")

if __name__ == "__main__":
    main()
