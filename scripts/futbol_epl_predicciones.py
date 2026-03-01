import json
import math
import os
import re
import unicodedata
import uuid
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Set, Tuple, List
from decimal import Decimal
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))
 
from src.calibration import load_or_train_calibrators, maybe_calibrate_prob
from src.api_pred_utils import format_api_prediction
from src.api_pred_utils import format_api_prediction

load_dotenv()

# =========================
# Paths
# =========================
LEAGUE = "epl"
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

KEY_PLAYERS_PATH = os.path.join(DATA_DIR, "epl_key_players.json")
KEY_PLAYERS_PATH = os.path.join(DATA_DIR, "epl_key_players.json")

# =========================
# Config (EPL hardcoded)
# =========================
EPL_CONFIG = {
    "MAX_GOALS": 10,
    "SHRINK_K": 8.0,
    "XG_WEIGHT": 0.40, # 40% xG, 60% Goals
    "XG_MIN_GAMES": 4, # min games to trust xG
    "OU_LINES": [2.0, 2.25, 2.5, 2.75, 3.0],
    "OU_FULL_LINES_ONLY": False,  # incluye Asian lines (.25/.75) — EPL mercado #1 para AH
    "ALLOWED_STATUS": {"TIMED", "SCHEDULED"},

    # === base minima (modelo) ===
    # Tipster: nunca apostar algo que el modelo da <45% — por debajo de eso es ruido
    "P_MIN_ML": 0.45,
    "P_MIN_ML_HOME": 0.47,
    "P_MIN_ML_DRAW": 0.40,
    "P_MIN_ML_AWAY": 0.25,  # bajado de 0.45: permite away underdogs con edge real (ej. p_hat~0.26, edge>3%)
    "P_MIN_OU": 0.52,  # mínimo 52%: cualquier pick debe superar el 50% de break-even
    "P_MIN_BTTS": 0.48,

    # === TIERS (bet=1 / bet=2) ===
    # Tier 1 (apostable)
    "ODDS_MIN_1": 1.55,
    "EV_MIN_ML_1": 0.02,
    "EV_MIN_OU_1": 0.04,
    "EV_MIN_BTTS_1": 0.05,
    "EDGE_MIN_ML_1": 0.015,
    "EDGE_MIN_OU_1": 0.015,
    "EDGE_MIN_BTTS_1": 0.03,

    # Tier 2 (secundario, más volumen)
    "ODDS_MIN_2": 1.40,
    # EPL es ultra-eficiente: 1% EV en ML es ruido. Subido a 0.03 (= cota mínima creíble)
    "EV_MIN_ML_2": 0.03,
    "EV_MIN_OU_2": 0.015,
    "EV_MIN_BTTS_2": 0.02,
    "EDGE_MIN_ML_2": 0.010,   # 0.2% era ruido en EPL; mínimo creíble = 1%
    "EDGE_MIN_OU_2": 0.010,   # idem
    "EDGE_MIN_BTTS_2": 0.01,

    # guardrails
    "ODDS_MAX_ML": 4.50,
    "EDGE_MAX": 0.20,
    "EV_MAX": 0.60,
    # EV discount (suave) para relajar vs el actual
    "EV_DISCOUNT": 0.97,
    # Dixon-Coles + Kelly
    "DC_RHO": -0.11,
    "KELLY_FRACTION": 0.05,
    # EPL tiene 38 jornadas: al inicio de temporada con 0-2 partidos en casa las lambdas son ruido
    "MIN_GAMES_SPLIT": 3,

    # market anchoring
    "ANCHOR_TO_MARKET": True,
    # 25.0: EPL es el mercado más líquido del mundo (Pinnacle/Betfair/Asian markets).
    # El mercado incorpora MÁS información que nuestro modelo → anclar más fuerte.
    # Con 8 juegos: peso modelo = 8/(8+25) = 24% (vs 29% con k=20)
    "ANCHOR_K": 25.0,

    # normalize totals
    "TOTAL_NORM_TO_LEAGUE_AVG": False,
    "TOTAL_NORM_EPS": 0.20,

    # rest/injuries/lineups/stats
    "REST_SHORT_DAYS": 3.0,
    "REST_PENALTY_PER_DAY": 0.06,
    "REST_PENALTY_MAX": 0.25,
    "INJURY_PENALTY_PER_PLAYER": 0.05,
    "INJURY_PENALTY_KEY_PLAYER": 0.15,
    "INJURY_PENALTY_MAX": 0.30,
    "LINEUP_PENALTY_PER_MISSING": 0.05,
    "LINEUP_PENALTY_MAX": 0.20,
    "H2H_WEIGHT": 0.20,
    "H2H_MIN_N": 6,
    "H2H_BTTS_MIN_N": 3,
    "H2H_BTTS_WEIGHT": 0.30,
    "H2H_BTTS_RECENT_N": 7,
    "SHOTS_WEIGHT": 0.08,
    "POSSESSION_WEIGHT": 0.04,
    "CORNERS_WEIGHT": 0.03,
    "CARDS_WEIGHT": 0.03,
    "STAT_ADJ_MAX": 0.15,

    # Big 6 derby adjustment
    # Man City/Arsenal/Liverpool/Chelsea/Man Utd/Tottenham se neutralizan entre sí:
    # ~2.4 goles promedio vs 2.8 de la liga → lambdas 8% más bajas, más 0-0/1-1
    "BIG_SIX_LAMBDA_REDUCTION": 0.92,
    "BIG_SIX_DC_RHO_BOOST": -0.05,  # más correlación baja en scorelines (0-0, 1-1)

    # UCL rotation penalty
    # Equipos con UCL dentro de <=4 días rotan titulares en liga
    "UCL_NEXT_DAYS_THRESHOLD": 4,
    "UCL_ROTATION_PENALTY": 0.06,  # 6% reducción de lambda del equipo que rota

    # BTTS NO lambda filter
    # Datos Jan-Feb 2026 (14 bets): λ_total > 2.0 → WR=27% (3/11), λ_total ≤ 2.0 → WR=60% (6/10)
    # El modelo Poisson subestima BTTS YES cuando ambos equipos tienen ataque moderado-alto
    "BTTS_NO_MAX_TOTAL_LAMBDA": 2.0,

    # BTTS/UNDER conflict veto
    # Si BTTS YES p_hat > threshold Y línea ≤ max_line → apostar UNDER contradice la señal de goles.
    # 2026-02-28: Liverpool-WestHam (7g), Burnley-Brentford (7g), Newcastle-Everton (5g) perdidos
    # con p_btts_yes ~53-56% y UNDER 3.0-3.25. El Poisson no captura sobredispersión en estos juegos.
    "BTTS_UNDER_CONFLICT_BTTS_THRESHOLD": 0.53,
    "BTTS_UNDER_CONFLICT_MAX_LINE": 3.25,

    # output
    "ONE_PICK_PER_MATCH": False,
    "BETS_ONLY": False,
    "WRITE_NO_BET": True,

    # odds match tolerance (minutes)
    "MATCH_TIME_TOL_MIN": 180,
}

# model params
MAX_GOALS = int(EPL_CONFIG["MAX_GOALS"])
SHRINK_K = float(EPL_CONFIG["SHRINK_K"])
XG_WEIGHT = float(EPL_CONFIG.get("XG_WEIGHT", 0.0))
XG_MIN_GAMES = int(EPL_CONFIG.get("XG_MIN_GAMES", 4))
H2H_WEIGHT = float(EPL_CONFIG["H2H_WEIGHT"])
H2H_MIN_N = int(EPL_CONFIG["H2H_MIN_N"])
H2H_BTTS_MIN_N = int(EPL_CONFIG["H2H_BTTS_MIN_N"])
H2H_BTTS_WEIGHT = float(EPL_CONFIG["H2H_BTTS_WEIGHT"])
H2H_BTTS_RECENT_N = int(EPL_CONFIG["H2H_BTTS_RECENT_N"])
OU_LINES = list(EPL_CONFIG["OU_LINES"])
OU_FULL_LINES_ONLY = bool(EPL_CONFIG.get("OU_FULL_LINES_ONLY", True))
ALLOWED_STATUS = set(EPL_CONFIG["ALLOWED_STATUS"])

# base minima
P_MIN_ML = float(EPL_CONFIG["P_MIN_ML"])
P_MIN_ML_HOME = float(EPL_CONFIG.get("P_MIN_ML_HOME", P_MIN_ML))
P_MIN_ML_DRAW = float(EPL_CONFIG.get("P_MIN_ML_DRAW", P_MIN_ML))
P_MIN_ML_AWAY = float(EPL_CONFIG.get("P_MIN_ML_AWAY", P_MIN_ML))
P_MIN_OU = float(EPL_CONFIG["P_MIN_OU"])
P_MIN_BTTS = float(EPL_CONFIG["P_MIN_BTTS"])

# tiers
ODDS_MIN_1 = float(EPL_CONFIG["ODDS_MIN_1"])
ODDS_MIN_2 = float(EPL_CONFIG["ODDS_MIN_2"])

EV_MIN_ML_1 = float(EPL_CONFIG["EV_MIN_ML_1"])
EV_MIN_OU_1 = float(EPL_CONFIG["EV_MIN_OU_1"])
EV_MIN_BTTS_1 = float(EPL_CONFIG["EV_MIN_BTTS_1"])
EDGE_MIN_ML_1 = float(EPL_CONFIG["EDGE_MIN_ML_1"])
EDGE_MIN_OU_1 = float(EPL_CONFIG["EDGE_MIN_OU_1"])
EDGE_MIN_BTTS_1 = float(EPL_CONFIG["EDGE_MIN_BTTS_1"])

EV_MIN_ML_2 = float(EPL_CONFIG["EV_MIN_ML_2"])
EV_MIN_OU_2 = float(EPL_CONFIG["EV_MIN_OU_2"])
EV_MIN_BTTS_2 = float(EPL_CONFIG["EV_MIN_BTTS_2"])
EDGE_MIN_ML_2 = float(EPL_CONFIG["EDGE_MIN_ML_2"])
EDGE_MIN_OU_2 = float(EPL_CONFIG["EDGE_MIN_OU_2"])
EDGE_MIN_BTTS_2 = float(EPL_CONFIG["EDGE_MIN_BTTS_2"])

# guardrails
ODDS_MAX_ML = float(EPL_CONFIG["ODDS_MAX_ML"])
EDGE_MAX = float(EPL_CONFIG["EDGE_MAX"])
EV_MAX = float(EPL_CONFIG["EV_MAX"])
EV_DISCOUNT = float(EPL_CONFIG["EV_DISCOUNT"])
DC_RHO = float(EPL_CONFIG["DC_RHO"])
KELLY_FRACTION = float(EPL_CONFIG["KELLY_FRACTION"])
MIN_GAMES_SPLIT = int(EPL_CONFIG["MIN_GAMES_SPLIT"])

# anchoring
ANCHOR_TO_MARKET = bool(EPL_CONFIG["ANCHOR_TO_MARKET"])
ANCHOR_K = float(EPL_CONFIG["ANCHOR_K"])

# total normalization
TOTAL_NORM_TO_LEAGUE_AVG = bool(EPL_CONFIG["TOTAL_NORM_TO_LEAGUE_AVG"])
TOTAL_NORM_EPS = float(EPL_CONFIG["TOTAL_NORM_EPS"])

# rest/injuries/lineups/stats
REST_SHORT_DAYS = float(EPL_CONFIG["REST_SHORT_DAYS"])
REST_PENALTY_PER_DAY = float(EPL_CONFIG["REST_PENALTY_PER_DAY"])
REST_PENALTY_MAX = float(EPL_CONFIG["REST_PENALTY_MAX"])
INJURY_PENALTY_PER_PLAYER = float(EPL_CONFIG["INJURY_PENALTY_PER_PLAYER"])
INJURY_PENALTY_KEY_PLAYER = float(EPL_CONFIG.get("INJURY_PENALTY_KEY_PLAYER", 0.10))
INJURY_PENALTY_MAX = float(EPL_CONFIG["INJURY_PENALTY_MAX"])
LINEUP_PENALTY_PER_MISSING = float(EPL_CONFIG["LINEUP_PENALTY_PER_MISSING"])
LINEUP_PENALTY_MAX = float(EPL_CONFIG["LINEUP_PENALTY_MAX"])
SHOTS_WEIGHT = float(EPL_CONFIG["SHOTS_WEIGHT"])
POSSESSION_WEIGHT = float(EPL_CONFIG["POSSESSION_WEIGHT"])
CORNERS_WEIGHT = float(EPL_CONFIG["CORNERS_WEIGHT"])
CARDS_WEIGHT = float(EPL_CONFIG["CARDS_WEIGHT"])
STAT_ADJ_MAX = float(EPL_CONFIG["STAT_ADJ_MAX"])

ONE_PICK_PER_MATCH = bool(EPL_CONFIG["ONE_PICK_PER_MATCH"])
BETS_ONLY = bool(EPL_CONFIG["BETS_ONLY"])
WRITE_NO_BET = bool(EPL_CONFIG["WRITE_NO_BET"])

MATCH_TIME_TOL_MIN = int(EPL_CONFIG["MATCH_TIME_TOL_MIN"])

# Big 6 / UCL rotation
BIG_SIX_TEAMS = {"man city", "arsenal", "liverpool", "chelsea", "man united", "tottenham"}
BIG_SIX_LAMBDA_REDUCTION = float(EPL_CONFIG.get("BIG_SIX_LAMBDA_REDUCTION", 0.92))
BIG_SIX_DC_RHO_BOOST = float(EPL_CONFIG.get("BIG_SIX_DC_RHO_BOOST", -0.05))
UCL_NEXT_DAYS_THRESHOLD = int(EPL_CONFIG.get("UCL_NEXT_DAYS_THRESHOLD", 4))
UCL_ROTATION_PENALTY = float(EPL_CONFIG.get("UCL_ROTATION_PENALTY", 0.06))
BTTS_NO_MAX_TOTAL_LAMBDA = float(EPL_CONFIG.get("BTTS_NO_MAX_TOTAL_LAMBDA", 2.0))
BTTS_UNDER_CONFLICT_BTTS_THRESHOLD = float(EPL_CONFIG.get("BTTS_UNDER_CONFLICT_BTTS_THRESHOLD", 0.53))
BTTS_UNDER_CONFLICT_MAX_LINE = float(EPL_CONFIG.get("BTTS_UNDER_CONFLICT_MAX_LINE", 3.25))

# =========================
# Team normalize
# =========================
STOPWORDS = {"fc", "afc", "cf", "sc", "ac", "the", "club", "de", "futbol", "fútbol"}

ALIASES_BY_LEAGUE = {
    "epl": {
        "manchester city": "man city",
        "manchester utd": "man united",
        "manchester united": "man united",
        "tottenham hotspur": "tottenham",
        "spurs": "tottenham",
        "wolverhampton wanderers": "wolves",
        "brighton and hove albion": "brighton",
        "nottingham forest": "nottingham forest",
    },
    "laliga": {},
    "seriea": {},
    "bundesliga": {},
    "ligamx": {},
    "ligue1": {},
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
    if not s:
        raise ValueError("empty datetime")
    x = str(s).strip().replace("Z", "+00:00")
    if re.search(r"[+-]\d{2}$", x):
        x = x + ":00"
    return datetime.fromisoformat(x).astimezone(timezone.utc)

# =========================
# Math helpers
# =========================
def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def poisson_pmf(k: int, lam: float) -> float:
    lam = float(lam or 0.0)
    if lam <= 0.0:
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
            return 1.0 - prob_total_leq(int(x), lam_total, max_goals)
        if x % 1 == 0.5:
            return 1.0 - prob_total_leq(int(x), lam_total, max_goals)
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

def is_full_total_line(line: float) -> bool:
    """True for full goal lines (integers or .5). Quarter lines (.25/.75) are False."""
    d = Decimal(str(line))
    frac = d % 1
    return frac == 0 or frac == Decimal('0.5')

def ev_decimal(p_win: float, odds: float, p_push: float = 0.0) -> float:
    p_win = _clamp(float(p_win), 0.0, 1.0)
    p_push = _clamp(float(p_push or 0.0), 0.0, 1.0)
    p_lose = max(0.0, 1.0 - p_win - p_push)
    ev = p_win * (float(odds) - 1.0) - p_lose
    return ev * EV_DISCOUNT

def calculate_kelly(p: float, odds: float, fraction: float) -> float:
    if odds <= 1.0:
        return 0.0
    b = odds - 1.0
    q = 1.0 - p
    kelly_f = (p * b - q) / b
    suggestion = max(0.0, kelly_f * fraction)
    return round(suggestion * 100.0, 2)

def break_even_p_win(odds: float, p_push: float = 0.0) -> float:
    odds = float(odds or 0.0)
    if odds <= 0:
        return 1.0
    p_push = _clamp(float(p_push or 0.0), 0.0, 1.0)
    return _clamp((1.0 - p_push) / odds, 0.0, 1.0)

def implied_probs_two_way(odds_a: float, odds_b: float) -> Tuple[float, float]:
    ia = 1.0 / float(odds_a)
    ib = 1.0 / float(odds_b)
    s = ia + ib
    if s <= 0:
        return ia, ib
    return ia / s, ib / s

def implied_win_probs_with_push(odds_over: float, odds_under: float, p_push: float) -> Tuple[float, float]:
    p_push = _clamp(float(p_push or 0.0), 0.0, 1.0)
    p_over_share, p_under_share = implied_probs_two_way(odds_over, odds_under)
    mass = 1.0 - p_push
    return _clamp(p_over_share * mass, 0.0, 1.0), _clamp(p_under_share * mass, 0.0, 1.0)

def anchor_prob(p_hat: float, p_market_fair: float, games_eff: int, k: float) -> float:
    p_hat = _clamp(float(p_hat), 0.0, 1.0)
    p_market_fair = _clamp(float(p_market_fair), 0.0, 1.0)
    if not ANCHOR_TO_MARKET:
        return p_hat
    gs = max(0, int(games_eff or 0))
    kk = max(0.0, float(k))
    if kk <= 0:
        return p_hat
    w = gs / (gs + kk)
    return _clamp(w * p_hat + (1.0 - w) * p_market_fair, 0.0, 1.0)

def normalize_lambdas_to_league_avg(lh: float, la: float, league_avg_total: float) -> Tuple[float, float]:
    if not TOTAL_NORM_TO_LEAGUE_AVG:
        return lh, la
    s = lh + la
    if s <= 1e-9 or league_avg_total <= 1e-9:
        return lh, la
    raw_scale = float(league_avg_total) / float(s)
    scale = _clamp(raw_scale, 1.0 - TOTAL_NORM_EPS, 1.0 + TOTAL_NORM_EPS)
    return lh * scale, la * scale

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
    penalty = missing * LINEUP_PENALTY_PER_MISSING
    penalty = _clamp(penalty, 0.0, LINEUP_PENALTY_MAX)
    return _clamp(1.0 - penalty, 1.0 - LINEUP_PENALTY_MAX, 1.0)

def _big6_multiplier(home: str, away: str) -> float:
    """Reduce goal expectation when two Big 6 sides meet.
    Historically ~2.4 goles promedio vs 2.8 de liga — matchups más tácticos/cerrados."""
    if norm_team(home) in BIG_SIX_TEAMS and norm_team(away) in BIG_SIX_TEAMS:
        return BIG_SIX_LAMBDA_REDUCTION
    return 1.0

def _ucl_rotation_multiplier(next_match_days: Optional[float]) -> float:
    """Penaliza equipos que rotan titulares cuando tienen UCL/copa en <=N días."""
    if next_match_days is None:
        return 1.0
    try:
        d = float(next_match_days)
    except Exception:
        return 1.0
    if d <= UCL_NEXT_DAYS_THRESHOLD:
        return 1.0 - UCL_ROTATION_PENALTY
    return 1.0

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
def _h2h_summary(enriched_item: Dict[str, Any], home: str, away: str) -> Optional[Dict[str, Any]]:
    h2h = (enriched_item or {}).get("head2head") or {}
    matches = h2h.get("response") or []
    if not matches:
        return None

    home_n = norm_team(home)
    away_n = norm_team(away)

    n = 0
    home_gf = away_gf = 0

    for m in matches:
        teams = m.get("teams") or {}
        goals = m.get("goals") or {}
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

        n += 1
        home_gf += hgf
        away_gf += agf

    if n == 0:
        return None

    return {
        "n": n,
        "home_gf_pg": home_gf / n,
        "away_gf_pg": away_gf / n,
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

def _uniq_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out

# =========================
# Tiers helpers
# =========================
def _tier_thresholds(market: str, tier: int) -> Tuple[float, float, float]:
    """
    returns: (odds_min, ev_min, edge_min)
    """
    if tier == 1:
        if market == "ML":
            return ODDS_MIN_1, EV_MIN_ML_1, EDGE_MIN_ML_1
        if market == "OU":
            return ODDS_MIN_1, EV_MIN_OU_1, EDGE_MIN_OU_1
        return ODDS_MIN_1, EV_MIN_BTTS_1, EDGE_MIN_BTTS_1

    # tier 2
    if market == "ML":
        return ODDS_MIN_2, EV_MIN_ML_2, EDGE_MIN_ML_2
    if market == "OU":
        return ODDS_MIN_2, EV_MIN_OU_2, EDGE_MIN_OU_2
    return ODDS_MIN_2, EV_MIN_BTTS_2, EDGE_MIN_BTTS_2

def _passes_common_filters(market: str, c: Dict[str, Any]) -> Tuple[bool, str]:
    # Keep all candidates; this only gates tier-eligibility.
    if market == "ML":
        pick = str(c.get("pick", "")).upper()
        p_min = P_MIN_ML
        if pick == "HOME":
            p_min = P_MIN_ML_HOME
        elif pick == "DRAW":
            p_min = P_MIN_ML_DRAW
        elif pick == "AWAY":
            p_min = P_MIN_ML_AWAY
        if float(c["p_hat"]) < p_min:
            return False, f"P_MIN_ML_{pick or 'UNK'}"
        return True, ""

    if market == "OU":
        if OU_FULL_LINES_ONLY and not is_full_total_line(float(c["line"])):
            return False, "OU_NON_FULL_LINE"
        if float(c["p_hat"]) < P_MIN_OU:
            return False, "P_MIN_OU"
        if c.get("pick") == "UNDER" and "BTTS_CONFLICT" in c.get("flags", []):
            return False, "BTTS_UNDER_CONFLICT"
        return True, ""

    if market == "BTTS":
        if float(c["p_hat"]) < P_MIN_BTTS:
            return False, "P_MIN_BTTS"
        return True, ""

    return True, ""

def _classify_tier(market: str, c: Dict[str, Any]) -> int:
    """Returns 1, 2, or 3 (3 = no bet / not tier-eligible).
    Side-effect: stores c['tier_reason'] when tier == 3.
    """
    ok, reason = _passes_common_filters(market, c)
    if not ok:
        c["tier_reason"] = reason
        return 3

    odds = float(c["odds"])
    ev = float(c["ev"])
    edge = float(c["edge"])

    # tier 1 — las tres condiciones son obligatorias (EPL es ultra-eficiente)
    o_min, ev_min, ed_min = _tier_thresholds(market, 1)
    if odds >= o_min and edge >= ed_min and ev >= ev_min:
        c["tier_reason"] = ""
        return 1

    # tier 2
    o_min, ev_min, ed_min = _tier_thresholds(market, 2)
    if odds >= o_min and edge >= ed_min and ev >= ev_min:
        c["tier_reason"] = ""
        return 2

    c["tier_reason"] = "THRESHOLDS"
    return 3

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
        Path(OUT_TSV).write_text(TSV_HEADER + "\n", encoding="utf-8")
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

    key_players_map = {}
    if os.path.exists(KEY_PLAYERS_PATH):
        try:
            raw_kp = json.loads(Path(KEY_PLAYERS_PATH).read_text(encoding="utf-8"))
            for team, players in raw_kp.items():
                key_players_map[norm_team(team)] = set(players)
        except Exception:
            pass

    calibrators, _ = load_or_train_calibrators(LEAGUE)

    run_id = uuid.uuid4().hex
    created_at_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    out: List[Dict[str, Any]] = []
    tsv_lines: List[str] = [TSV_HEADER]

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

        lam_home = lh_gpg * home_attack * away_def
        lam_away = la_gpg * away_attack * home_def

        # --- xG Integration ---
        # Fallback: if xG data is missing, we use weighted form goals or just goals
        # But if we have xG, we blend.
        
        h_xg_stats = ctx.get("home_xg") or {}
        a_xg_stats = ctx.get("away_xg") or {}

        # Extract xG averages (pg = per game), prefer weighted
        h_xg_for = _ctx_float(h_xg_stats.get("weighted_xg_for_pg") or h_xg_stats.get("xg_for_pg"))
        h_xg_ag = _ctx_float(h_xg_stats.get("weighted_xg_against_pg") or h_xg_stats.get("xg_against_pg"))
        a_xg_for = _ctx_float(a_xg_stats.get("weighted_xg_for_pg") or a_xg_stats.get("xg_for_pg"))
        a_xg_ag = _ctx_float(a_xg_stats.get("weighted_xg_against_pg") or a_xg_stats.get("xg_against_pg"))
        
        # Check if we have valid xG data to use
        has_xg = (h_xg_for is not None and h_xg_ag is not None and a_xg_for is not None and a_xg_ag is not None)
        
        if XG_WEIGHT > 0 and has_xg:
            # Normalize using League Goals Avg as proxy for League xG Avg
            h_att_xg_raw = safe_div(h_xg_for, lh_gpg)
            h_def_xg_raw = safe_div(h_xg_ag, la_gpg)
            a_att_xg_raw = safe_div(a_xg_for, la_gpg)
            a_def_xg_raw = safe_div(a_xg_ag, lh_gpg)

            h_att_xg = shrink_ratio(h_att_xg_raw, XG_MIN_GAMES * 3, SHRINK_K)
            h_def_xg = shrink_ratio(h_def_xg_raw, XG_MIN_GAMES * 3, SHRINK_K)
            a_att_xg = shrink_ratio(a_att_xg_raw, XG_MIN_GAMES * 3, SHRINK_K)
            a_def_xg = shrink_ratio(a_def_xg_raw, XG_MIN_GAMES * 3, SHRINK_K)
            
            lam_home_xg = lh_gpg * h_att_xg * a_def_xg
            lam_away_xg = la_gpg * a_att_xg * h_def_xg
            
            # Weighted Blend
            lam_home = (1.0 - XG_WEIGHT) * lam_home + XG_WEIGHT * lam_home_xg
            lam_away = (1.0 - XG_WEIGHT) * lam_away + XG_WEIGHT * lam_away_xg

        # --- H2H adjustments ---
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
            h2h_info = _h2h_summary(enriched_by_id.get(match_id, {}), home, away)
            if h2h_info and h2h_info.get("n", 0) >= H2H_MIN_N and H2H_WEIGHT > 0:
                lam_home = (1.0 - H2H_WEIGHT) * lam_home + H2H_WEIGHT * float(h2h_info["home_gf_pg"])
                lam_away = (1.0 - H2H_WEIGHT) * lam_away + H2H_WEIGHT * float(h2h_info["away_gf_pg"])

        # --- rest/injuries/lineups ---
        home_rest = ctx.get("home_rest_days")
        away_rest = ctx.get("away_rest_days")
        
        # Calculate injuries with key player awareness
        h_inj_norm, h_inj_key, a_inj_norm, a_inj_key = _injury_counts(
            enriched_by_id.get(match_id, {}), 
            home, 
            away,
            key_players_map
        )
        
        inj_home = h_inj_norm + h_inj_key
        inj_away = a_inj_norm + a_inj_key

        home_lineup = _ctx_int(ctx.get("home_lineup_starters"))
        away_lineup = _ctx_int(ctx.get("away_lineup_starters"))

        lam_home *= _rest_multiplier(home_rest) * _injury_multiplier(h_inj_norm, h_inj_key) * _lineup_multiplier(home_lineup)
        lam_away *= _rest_multiplier(away_rest) * _injury_multiplier(a_inj_norm, a_inj_key) * _lineup_multiplier(away_lineup)

        lam_home, lam_away = _apply_stat_adjustments(lam_home, lam_away, ctx)

        # --- Big 6 Derby ---
        big6_mult = _big6_multiplier(home, away)
        is_big6_derby = big6_mult < 1.0
        if is_big6_derby:
            lam_home *= big6_mult
            lam_away *= big6_mult

        # --- UCL Rotation ---
        home_ucl_days = _ctx_float(ctx.get("home_days_to_next_ucl") or ctx.get("home_ucl_next_days"))
        away_ucl_days = _ctx_float(ctx.get("away_days_to_next_ucl") or ctx.get("away_ucl_next_days"))
        ucl_home_mult = _ucl_rotation_multiplier(home_ucl_days)
        ucl_away_mult = _ucl_rotation_multiplier(away_ucl_days)
        lam_home *= ucl_home_mult
        lam_away *= ucl_away_mult

        lam_home, lam_away = normalize_lambdas_to_league_avg(lam_home, lam_away, league_total)

        effective_rho = DC_RHO + (BIG_SIX_DC_RHO_BOOST if is_big6_derby else 0.0)
        probs = probs_from_lambdas_dc(lam_home, lam_away, MAX_GOALS, effective_rho)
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

        # evidence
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
        if is_big6_derby:
            base_flags.append("BIG6_DERBY")
        if ucl_home_mult < 1.0:
            base_flags.append("UCL_ROT_HOME")
        if ucl_away_mult < 1.0:
            base_flags.append("UCL_ROT_AWAY")

        candidates: List[Dict[str, Any]] = []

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
            if len(imp_raw) == 3:
                s = sum(imp_raw.values())
                if s > 0:
                    imp_norm = {k: (v / s) for k, v in imp_raw.items()}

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

                flags = base_flags.copy()
                if len(imp_raw) != 3:
                    flags.append("ML_ODDS_INCOMPLETE")
                if was_cal:
                    flags.append("CALIBRATED")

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
                    "edge": edge,
                    "edge_raw": edge_raw,
                    "ev": ev,
                    "kelly_pct": kelly_pct,
                    "flags": flags,
                })

        # ---------------- OU candidates ----------------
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

                two_sided = bool(odds_over and odds_under and odds_over > 0 and odds_under > 0)
                p_fair_over = p_fair_under = None
                if two_sided:
                    p_fair_over, p_fair_under = implied_win_probs_with_push(odds_over, odds_under, p_push_w)

                if odds_over and odds_over > 0:
                    p_hat_model = anchor_prob(p_over_raw, float(p_fair_over), games_eff, ANCHOR_K) if p_fair_over is not None else p_over_raw
                    p_hat, was_cal = maybe_calibrate_prob("OU", p_hat_model, calibrators)
                    ev = ev_decimal(p_hat, odds_over, p_push_w)
                    kelly_pct = calculate_kelly(p_hat, odds_over, KELLY_FRACTION)
                    p_be = break_even_p_win(odds_over, p_push_w)
                    edge_raw = p_over_raw - p_be
                    edge = p_hat - p_be
                    flags = base_flags.copy()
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
                        "p_hat_model": p_hat_model,
                        "odds": odds_over,
                        "book": book_over,
                        "p_implied": p_be,
                        "edge": edge,
                        "edge_raw": edge_raw,
                        "ev": ev,
                        "kelly_pct": kelly_pct,
                        "p_push": p_push_w,
                        "flags": flags,
                    })

                if odds_under and odds_under > 0:
                    p_hat_model = anchor_prob(p_under_raw, float(p_fair_under), games_eff, ANCHOR_K) if p_fair_under is not None else p_under_raw
                    p_hat, was_cal = maybe_calibrate_prob("OU", p_hat_model, calibrators)
                    ev = ev_decimal(p_hat, odds_under, p_push_w)
                    kelly_pct = calculate_kelly(p_hat, odds_under, KELLY_FRACTION)
                    p_be = break_even_p_win(odds_under, p_push_w)
                    edge_raw = p_under_raw - p_be
                    edge = p_hat - p_be
                    flags = base_flags.copy()
                    if not two_sided:
                        flags.append("ODDS_ONE_SIDED")
                    if was_cal:
                        flags.append("CALIBRATED")
                    # BTTS/UNDER conflict: si BTTS YES es fuerte y la línea es baja,
                    # ambos equipos probablemente anoten → apostar UNDER contradice el modelo.
                    _p_btts_yes = float(probs.get("p_btts_yes", 0.0))
                    if _p_btts_yes > BTTS_UNDER_CONFLICT_BTTS_THRESHOLD and line <= BTTS_UNDER_CONFLICT_MAX_LINE:
                        flags.append("BTTS_CONFLICT")
                    candidates.append({
                        "market": "OU",
                        "pick": "UNDER",
                        "line": line,
                        "p_hat": p_hat,
                        "p_hat_raw": p_under_raw,
                        "p_hat_model": p_hat_model,
                        "odds": odds_under,
                        "book": book_under,
                        "p_implied": p_be,
                        "edge": edge,
                        "edge_raw": edge_raw,
                        "ev": ev,
                        "kelly_pct": kelly_pct,
                        "p_push": p_push_w,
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
            if len(imp_raw) == 2:
                s = sum(imp_raw.values())
                if s > 0:
                    imp_norm = {k: (v / s) for k, v in imp_raw.items()}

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
                flags = base_flags.copy()
                if len(imp_raw) != 2:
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
                flags = base_flags.copy()
                if len(imp_raw) != 2:
                    flags.append("ODDS_ONE_SIDED")
                if was_cal:
                    flags.append("CALIBRATED")
                # BTTS NO: solo cuando λ_home + λ_away ≤ 2.0
                # Datos Jan-Feb 2026: con λ_total > 2.0 → WR=27% (3/11 bets), pérdida sistemática
                # El bypass por EV alto fue eliminado: EV alto no predice BTTS NO correctamente
                _lam_total = lam_home + lam_away
                if _lam_total <= BTTS_NO_MAX_TOTAL_LAMBDA:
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
                        "edge": edge,
                        "edge_raw": edge_raw,
                        "ev": ev,
                        "kelly_pct": kelly_pct,
                        "flags": flags,
                    })

        def pick_best(market: str, cand_list: List[Dict[str, Any]], ml_quality_ok: bool) -> Tuple[Dict[str, Any], str, int]:
            required_sides = 3 if market == "ML" else None  # BTTS: no requiere ambos lados — YES puede apostarse con odds incompletos

            decision_suffix = None
            if market == "ML" and not ml_quality_ok:
                decision_suffix = "LOW_SAMPLE"

            odds_complete = True
            if required_sides is not None:
                sides_with_odds = {c.get("pick") for c in cand_list if c.get("odds") is not None}
                if len(sides_with_odds) < required_sides:
                    odds_complete = False
                    decision_suffix = decision_suffix or "ODDS_INCOMPLETE"

            if market == "ML" and not ml_quality_ok:
                odds_complete = False

            if not odds_complete:
                if cand_list:
                    best = max(cand_list, key=lambda x: (x.get("ev", -9999.0), x.get("edge", -9999.0), x.get("p_hat", 0.0)))
                    return best, f"NO_BET_{decision_suffix}", 3
                # fallback lean
                return ({
                    "market": market,
                    "pick": "HOME",
                    "line": None,
                    "p_hat": None,
                    "odds": None,
                    "book": None,
                    "p_implied": None,
                    "edge": None,
                    "edge_raw": None,
                    "ev": None,
                    "flags": base_flags.copy(),
                }, f"NO_BET_{decision_suffix}", 3)

            # classify tiers
            tier1 = []
            tier2 = []
            for c in cand_list:
                t = _classify_tier(market, c)
                if t == 1:
                    tier1.append(c)
                elif t == 2:
                    tier2.append(c)

            def best_by_value(items: List[Dict[str, Any]]) -> Dict[str, Any]:
                # EV-first, luego edge, luego p_hat
                return max(items, key=lambda x: (x.get("ev", -9999.0), x.get("edge", -9999.0), x.get("p_hat", 0.0)))

            if tier1:
                best = best_by_value(tier1)
                return best, "BET", 1

            if tier2:
                best = best_by_value(tier2)
                return best, "BET_2", 2

            # no bet: mostrar el "mejor" candidato (EV-first) solo informativo
            if cand_list:
                best = best_by_value(cand_list)
                if decision_suffix:
                    return best, f"NO_BET_{decision_suffix}", 3
                return best, "NO_BET", 3

            # fallback lean sin odds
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
                    "flags": base_flags.copy(),
                }, "LEAN_NO_ODDS", 3)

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
                    "flags": base_flags.copy(),
                }, "LEAN_NO_ODDS", 3)

            best_ou = None
            for line in OU_LINES:
                # Asian lines (.25/.75) deben descomponerse igual que en el flujo principal
                components = asian_total_components(line)
                if not components:
                    continue
                p_over_raw = p_under_raw = 0.0
                for comp_line, w in components:
                    oup = ou_probs_for_line(lam_home, lam_away, comp_line, MAX_GOALS)
                    p_over_raw += w * float(oup["p_over"])
                    p_under_raw += w * float(oup["p_under"])
                if best_ou is None or max(p_over_raw, p_under_raw) > float(best_ou["p_hat"]):
                    best_ou = {
                        "market": "OU",
                        "pick": "OVER" if p_over_raw >= p_under_raw else "UNDER",
                        "line": line,
                        "p_hat": max(p_over_raw, p_under_raw),
                        "p_hat_raw": max(p_over_raw, p_under_raw),
                        "odds": None,
                        "book": None,
                        "p_implied": None,
                        "edge": None,
                        "edge_raw": None,
                        "ev": None,
                        "flags": base_flags.copy(),
                    }
            return best_ou, "LEAN_NO_ODDS", 3

        # annotate candidates for audit/analysis
        for c in candidates:
            if c.get("market") == "OU":
                c["ou_full_line"] = is_full_total_line(float(c["line"]))
            else:
                c["ou_full_line"] = None
            c["tier"] = _classify_tier(str(c["market"]), c)
            c["decision_suggested"] = ("BET" if c["tier"] == 1 else ("BET_2" if c["tier"] == 2 else "NO_BET"))

        ml_candidates = [c for c in candidates if c["market"] == "ML"]
        ou_candidates = [c for c in candidates if c["market"] == "OU"]
        btts_candidates = [c for c in candidates if c["market"] == "BTTS"]

        ml_quality_ok = (hh_games >= MIN_GAMES_SPLIT and aa_games >= MIN_GAMES_SPLIT)

        best_ml_pick, ml_decision, _ = pick_best("ML", ml_candidates, ml_quality_ok)
        best_ou_pick, ou_decision, _ = pick_best("OU", ou_candidates, ml_quality_ok)
        best_btts_pick, btts_decision, _ = pick_best("BTTS", btts_candidates, ml_quality_ok)

        match_label = f"{home} vs {away}"

        pairs: List[Tuple[Dict[str, Any], str]] = [
            (best_ml_pick, ml_decision),
            (best_ou_pick, ou_decision),
            (best_btts_pick, btts_decision),
        ]

        if ONE_PICK_PER_MATCH:
            bet_rows = [r for r in pairs if str(r[1] or "").startswith("BET")]
            if bet_rows:
                primary = max(
                    bet_rows,
                    key=lambda r: (
                        (r[0].get("ev") if r[0].get("ev") is not None else -9999.0),
                        (r[0].get("p_hat") if r[0].get("p_hat") is not None else 0.0),
                    ),
                )
                rows: List[Tuple[Dict[str, Any], str]] = [(primary[0], "BET_PRIMARY")]
            else:
                if not WRITE_NO_BET:
                    rows = []
                else:
                    def _pri(dec: str) -> int:
                        d = str(dec or "")
                        if d.startswith("NO_BET"):
                            return 1
                        if d.startswith("LEAN"):
                            return 0
                        return 0

                    best = max(
                        pairs,
                        key=lambda r: (
                            _pri(r[1]),
                            (r[0].get("p_hat") if r[0].get("p_hat") is not None else 0.0),
                        ),
                    )
                    rows = [best]
        else:
            rows = pairs
            if not WRITE_NO_BET:
                rows = [r for r in rows if str(r[1] or "").startswith("BET")]

        if BETS_ONLY:
            rows = [r for r in rows if str(r[1] or "").startswith("BET")]

        if not rows and not WRITE_NO_BET:
            continue

        def _pick_key(pick: Dict[str, Any]) -> Tuple[Any, Any, Any, Any]:
            return (pick.get("market"), pick.get("pick"), pick.get("line"), pick.get("odds"))

        def _pick_primary(rows_list: List[Tuple[Dict[str, Any], str]]) -> Optional[Dict[str, Any]]:
            best_pick = None
            best_p = None
            for pick, _ in rows_list:
                odds = pick.get("odds")
                p_hat = pick.get("p_hat")
                if odds is None or p_hat is None:
                    continue
                try:
                    odds_val = float(odds)
                    p_val = float(p_hat)
                except Exception:
                    continue
                if odds_val < 1.6:
                    continue
                if best_pick is None or p_val > best_p:
                    best_pick = pick
                    best_p = p_val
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

        ml_bet = _bet_level(best_ml_pick, ml_decision)
        ou_bet = _bet_level(best_ou_pick, ou_decision)
        btts_bet = _bet_level(best_btts_pick, btts_decision)

        books_count = len({c.get("book") for c in candidates if c.get("book")})

        for best_pick, decision in rows:
            row_flags = list(best_pick.get("flags") or base_flags.copy())
            if primary_key:
                key = (best_pick.get("market"), best_pick.get("pick"), best_pick.get("line"), best_pick.get("odds"))
                if key == primary_key:
                    row_flags.append("PRIMARY")

            flags_str = ",".join(_uniq_keep_order(row_flags))
            bet_level = _bet_level(best_pick, decision)

            odds_val = best_pick.get("odds")
            odds_str = ""
            if odds_val is not None:
                try:
                    odds_str = f"{float(odds_val):.3f}"
                except Exception:
                    odds_str = str(odds_val)

            api_text = format_api_prediction(ctx)

            tsv_lines.append(
                "\t".join([
                    run_id,
                    created_at_utc,
                    kickoff_utc,
                    home,
                    away,
                    match_label,
                    match_id,
                    str(best_pick.get("market") or ""),
                    str(best_pick.get("pick") or ""),
                    "" if best_pick.get("line") is None else str(best_pick.get("line")),
                    odds_str,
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
                    "" if best_pick.get("kelly_pct") is None else f'{best_pick["kelly_pct"]:.2f}',
                    str(hh_games),
                    str(aa_games),
                    str(decision),
                    flags_str,
                    str(bet_level),
                    "",
                    api_text,
                ])
            )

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
            "best_ml_pick": {"decision": ml_decision, "bet": ml_bet, "pick": best_ml_pick},
            "best_ou_pick": {"decision": ou_decision, "bet": ou_bet, "pick": best_ou_pick},
            "best_btts_pick": {"decision": btts_decision, "bet": btts_bet, "pick": best_btts_pick},
        })

    os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(OUT_TSV) or ".", exist_ok=True)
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
