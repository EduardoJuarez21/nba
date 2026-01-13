import json
import math
import os
import re
import unicodedata
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple, List
from pathlib import Path
from dotenv import load_dotenv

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

# =========================
# Config (EPL hardcoded)
# =========================
# Nota:
# - Tokens/URLs (Odds API, Football-Data, DB, Telegram) siguen viniendo de .env por seguridad.
# - Reglas/modelo para EPL se configuran aquí (sin depender de variables de entorno).

EPL_CONFIG = {'MAX_GOALS': 10,
 'SHRINK_K': 10.0,
 'OU_LINES': [2.0, 2.5, 3.0],
 'ALLOWED_STATUS': {'TIMED', 'SCHEDULED'},
 'ODDS_MIN': 1.3,
 'P_MIN_ML': 0.5,
 'EV_MIN_ML': 0.03,
 'P_MIN_OU': 0.54,
 'EV_MIN_OU': 0.02,
 # BTTS (si no lo defines, se usan defaults seguros abajo)
 'P_MIN_BTTS': 0.62,
 'EV_MIN_BTTS': 0.05,
 'ODDS_MAX_ML': 4.5,
 'EDGE_MAX': 0.2,
 'EV_MAX': 0.6,
 'MIN_GAMES_SPLIT': 6,
 'ANCHOR_TO_MARKET': True,
 'ANCHOR_K': 20.0,
 'REST_SHORT_DAYS': 3.0,
 'REST_PENALTY_PER_DAY': 0.06,
 'REST_PENALTY_MAX': 0.25,
 'INJURY_PENALTY_PER_PLAYER': 0.03,
 'INJURY_PENALTY_MAX': 0.2,
 'LINEUP_PENALTY_PER_MISSING': 0.04,
 'LINEUP_PENALTY_MAX': 0.2,
 'H2H_WEIGHT': 0.2,
 'H2H_MIN_N': 6,
 'SHOTS_WEIGHT': 0.08,
 'POSSESSION_WEIGHT': 0.04,
 'CORNERS_WEIGHT': 0.03,
 'CARDS_WEIGHT': 0.03,
 'STAT_ADJ_MAX': 0.15,
 'ONE_PICK_PER_MATCH': False,
 'BETS_ONLY': False,
 'WRITE_NO_BET': True,
 'MATCH_TIME_TOL_MIN': 180,
 'TOTAL_NORM_TO_LEAGUE_AVG': True,
 'TOTAL_NORM_EPS': 0.2}

# modelo
MAX_GOALS = int(EPL_CONFIG["MAX_GOALS"])
SHRINK_K = float(EPL_CONFIG["SHRINK_K"])
H2H_WEIGHT = float(EPL_CONFIG["H2H_WEIGHT"])
H2H_MIN_N = int(EPL_CONFIG["H2H_MIN_N"])
OU_LINES = list(EPL_CONFIG["OU_LINES"])
ALLOWED_STATUS = set(EPL_CONFIG["ALLOWED_STATUS"])

# reglas BET
ODDS_MIN = float(EPL_CONFIG["ODDS_MIN"])
P_MIN_ML = float(EPL_CONFIG["P_MIN_ML"])
EV_MIN_ML = float(EPL_CONFIG["EV_MIN_ML"])
P_MIN_OU = float(EPL_CONFIG["P_MIN_OU"])
EV_MIN_OU = float(EPL_CONFIG["EV_MIN_OU"])

# ✅ evita KeyError si no están en config
P_MIN_BTTS = float(EPL_CONFIG.get("P_MIN_BTTS", 0.52))
EV_MIN_BTTS = float(EPL_CONFIG.get("EV_MIN_BTTS", 0.02))

# guardrails
ODDS_MAX_ML = float(EPL_CONFIG["ODDS_MAX_ML"])
EDGE_MAX = float(EPL_CONFIG["EDGE_MAX"])
EV_MAX = float(EPL_CONFIG["EV_MAX"])
MIN_GAMES_SPLIT = int(EPL_CONFIG["MIN_GAMES_SPLIT"])

ANCHOR_TO_MARKET = bool(EPL_CONFIG["ANCHOR_TO_MARKET"])
ANCHOR_K = float(EPL_CONFIG["ANCHOR_K"])

TOTAL_NORM_TO_LEAGUE_AVG = bool(EPL_CONFIG["TOTAL_NORM_TO_LEAGUE_AVG"])
TOTAL_NORM_EPS = float(EPL_CONFIG["TOTAL_NORM_EPS"])

REST_SHORT_DAYS = float(EPL_CONFIG["REST_SHORT_DAYS"])
REST_PENALTY_PER_DAY = float(EPL_CONFIG["REST_PENALTY_PER_DAY"])
REST_PENALTY_MAX = float(EPL_CONFIG["REST_PENALTY_MAX"])
INJURY_PENALTY_PER_PLAYER = float(EPL_CONFIG["INJURY_PENALTY_PER_PLAYER"])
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

# =========================
# Team normalize
# =========================
STOPWORDS = {"fc", "afc", "cf", "sc", "ac", "the", "club", "de", "futbol", "fútbol"}

ALIASES_BY_LEAGUE = {'epl': {'manchester city': 'man city',
         'manchester utd': 'man united',
         'manchester united': 'man united',
         'tottenham hotspur': 'tottenham',
         'spurs': 'tottenham',
         'wolverhampton wanderers': 'wolves',
         'brighton and hove albion': 'brighton',
         'nottingham forest': 'nottingham forest'},
 'laliga': {'rc celta de vigo': 'celta vigo',
            'sevilla fc': 'sevilla',
            'levante ud': 'levante',
            'real madrid cf': 'real madrid',
            'real betis balompie': 'real betis',
            'real betis balompié': 'real betis',
            'deportivo alaves': 'alaves',
            'deportivo alavés': 'alaves',
            'real oviedo': 'oviedo',
            'rcd mallorca': 'mallorca',
            'girona fc': 'girona',
            'real sociedad de futbol': 'real sociedad',
            'real sociedad de fútbol': 'real sociedad',
            'club atletico de madrid': 'atletico madrid',
            'club atlético de madrid': 'atletico madrid',
            'valencia cf': 'valencia',
            'athletic club': 'athletic bilbao',
            'rcd espanyol de barcelona': 'espanyol',
            'fc barcelona': 'barcelona'},
 'seriea': {'como 1907': 'como',
            'udinese calcio': 'udinese',
            'genoa cfc': 'genoa',
            'ac pisa 1909': 'pisa',
            'us sassuolo calcio': 'sassuolo',
            'parma calcio 1913': 'parma',
            'juventus fc': 'juventus',
            'us lecce': 'lecce',
            'ss lazio': 'lazio',
            'ssc napoli': 'napoli',
            'acf fiorentina': 'fiorentina',
            'us cremonese': 'cremonese',
            'internazionale milano': 'inter milan',
            'fc internazionale milano': 'inter milan',
            'bologna 1909': 'bologna',
            'bologna fc 1909': 'bologna',
            'hellas verona fc': 'hellas verona',
            'torino fc': 'torino'},
 'bundesliga': {'bayern munchen': 'bayern munich',
                'bayern muenchen': 'bayern munich',
                'borussia dortmund': 'dortmund',
                'borussia monchengladbach': 'monchengladbach',
                'borussia mgladbach': 'monchengladbach',
                'bayer 04 leverkusen': 'leverkusen',
                'bayer leverkusen': 'leverkusen',
                'rb leipzig': 'leipzig',
                'rasenballsport leipzig': 'leipzig',
                'vfb stuttgart': 'stuttgart',
                'sc freiburg': 'freiburg',
                'eintracht frankfurt': 'frankfurt',
                'sv werder bremen': 'werder bremen',
                'vfl wolfsburg': 'wolfsburg',
                '1 union berlin': 'union berlin',
                'fsv mainz 05': 'mainz',
                'mainz 05': 'mainz',
                'tsg 1899 hoffenheim': 'hoffenheim',
                'tsg hoffenheim': 'hoffenheim',
                'fc augsburg': 'augsburg',
                'vfl bochum 1848': 'bochum',
                'vfl bochum': 'bochum',
                '1 heidenheim': 'heidenheim',
                '1 heidenheim 1846': 'heidenheim',
                'heidenheim 1846': 'heidenheim',
                'fc st pauli': 'st pauli',
                'st pauli': 'st pauli',
                'holstein kiel': 'holstein kiel',
                '1 koln': 'koln',
                'darmstadt 98': 'darmstadt',
                'sv darmstadt 98': 'darmstadt',
                'hertha bsc': 'hertha berlin',
                'hertha berlin': 'hertha berlin',
                'schalke 04': 'schalke',
                'hamburger sv': 'hamburg',
                'fortuna dusseldorf': 'dusseldorf'},
 'ligamx': {'tigres uanl': 'tigres',
            'uanl tigres': 'tigres',
            'club america': 'america',
            'amrica': 'america',
            'américa': 'america',
            'club guadalajara': 'guadalajara',
            'guadalajara': 'guadalajara',
            'chivas': 'guadalajara',
            'cruz azul': 'cruz azul',
            'pumas unam': 'pumas',
            'unam pumas': 'pumas',
            'atl tico san luis': 'atletico san luis',
            'atlético san luis': 'atletico san luis',
            'queretaro': 'queretaro',
            'querétaro': 'queretaro',
            'necaxa': 'necaxa',
            'pachuca': 'pachuca',
            'leon': 'leon',
            'león': 'leon',
            'monterrey': 'monterrey',
            'rayados': 'monterrey',
            'toluca': 'toluca',
            'santos laguna': 'santos',
            'santos': 'santos',
            'tijuana': 'tijuana',
            'xolos': 'tijuana',
            'mazatlan': 'mazatlan',
            'mazatlán': 'mazatlan',
            'juarez': 'juarez',
            'juárez': 'juarez',
            'atlas': 'atlas',
            'puebla': 'puebla'},
 'ligue1': {}}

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
    # soporta "2026-01-08 20:00:00+00:00" o "2026-01-08T20:00:00Z"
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

def prob_total_leq(k: int, lam_total: float, max_goals: int) -> float:
    s = 0.0
    for g in range(0, min(k, max_goals) + 1):
        s += poisson_pmf(g, lam_total)
    return s

def ou_probs_for_line(lam_home: float, lam_away: float, line: float, max_goals: int) -> Dict[str, float]:
    """
    Para líneas .0 y .5. (Las .25/.75 las armamos afuera con split 50/50)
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

def asian_total_components(line: float) -> List[Tuple[float, float]]:
    """
    ✅ Soporta .25 y .75 como split 50/50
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
    p_win = max(0.0, min(1.0, p_win))
    p_push = max(0.0, min(1.0, p_push))
    p_lose = max(0.0, 1.0 - p_win - p_push)
    return p_win * (odds - 1.0) - p_lose

def anchor_prob(p_hat: float, p_market: float, games_sum: int, k: float) -> float:
    p_hat = max(0.0, min(1.0, float(p_hat)))
    p_market = max(0.0, min(1.0, float(p_market)))
    if not ANCHOR_TO_MARKET:
        return p_hat
    gs = max(0, int(games_sum or 0))
    kk = max(0.0, float(k))
    if kk <= 0:
        return p_hat
    w = gs / (gs + kk)
    return max(0.0, min(1.0, w * p_hat + (1.0 - w) * p_market))

def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def normalize_lambdas_to_league_avg(lh: float, la: float, league_avg_total: float) -> Tuple[float, float]:
    """
    ✅ Normaliza (suave) para que lh+la no se aleje demasiado del promedio de liga.
    Evita overs/unders extremos por ruido de ratios.
    """
    if not TOTAL_NORM_TO_LEAGUE_AVG:
        return lh, la
    s = lh + la
    if s <= 1e-9 or league_avg_total <= 1e-9:
        return lh, la

    raw_scale = league_avg_total / s
    # no dejes escalar demasiado (ej. 0.8–1.2 si eps=0.20)
    scale = _clamp(raw_scale, 1.0 - TOTAL_NORM_EPS, 1.0 + TOTAL_NORM_EPS)
    return lh * scale, la * scale

def implied_probs_two_way(odds_a: float, odds_b: float) -> Tuple[float, float]:
    """
    Devuelve probabilidades sin vig (normalizadas entre 2 lados).
    OJO: esto solo es 'entre lados'; no contempla push.
    """
    ia = 1.0 / odds_a
    ib = 1.0 / odds_b
    s = ia + ib
    if s <= 0:
        return ia, ib
    return ia / s, ib / s

def implied_win_probs_with_push(odds_over: float, odds_under: float, p_push: float) -> Tuple[float, float]:
    """
    Para Totales con push (líneas .0 / derivados .25/.75 ponderados):
    - primero saca "share" sin vig entre over/under
    - luego lo escala a (1 - p_push) para que over_win + under_win + push = 1 (consistente con EV).
    """
    p_push = _clamp(float(p_push or 0.0), 0.0, 1.0)
    p_over_share, p_under_share = implied_probs_two_way(float(odds_over), float(odds_under))
    mass = 1.0 - p_push
    return _clamp(p_over_share * mass, 0.0, 1.0), _clamp(p_under_share * mass, 0.0, 1.0)

# =========================
# Injuries / rest helpers
# =========================
def _injury_counts(enriched_item: Dict[str, Any], home: str, away: str) -> Tuple[int, int]:
    payload = (enriched_item or {}).get("injuries") or {}
    items = payload.get("response") or []
    if not items:
        return 0, 0
    home_n = norm_team(home)
    away_n = norm_team(away)
    h = a = 0
    for it in items:
        team = (it.get("team") or {}).get("name")
        if not team:
            continue
        tn = norm_team(team)
        if tn == home_n:
            h += 1
        elif tn == away_n:
            a += 1
    return h, a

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

def _injury_multiplier(count: int) -> float:
    try:
        n = int(count)
    except Exception:
        return 1.0
    if n <= 0:
        return 1.0
    penalty = n * INJURY_PENALTY_PER_PLAYER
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

def _apply_ratio_adjustment(
    lam_home: float,
    lam_away: float,
    ratio: Optional[float],
    weight: float,
) -> Tuple[float, float]:
    if ratio is None or weight <= 0:
        return lam_home, lam_away
    if ratio <= 0:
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
    home_w = away_w = draws = 0
    btts_yes = 0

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
        if hgf > agf:
            home_w += 1
        elif hgf < agf:
            away_w += 1
        else:
            draws += 1
        if hgf > 0 and agf > 0:
            btts_yes += 1

    if n == 0:
        return None

    return {
        "n": n,
        "home_gf_pg": home_gf / n,
        "away_gf_pg": away_gf / n,
        "home_w": home_w,
        "away_w": away_w,
        "draws": draws,
        "btts_yes": btts_yes,
    }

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
        day = ko[:10]
        idx.setdefault(day, []).append(ev)
    return idx

def find_odds_for_match(
    odds_by_day: Dict[str, List[Dict[str, Any]]],
    kickoff_utc: str,
    home: str,
    away: str,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    dt = parse_iso_z(kickoff_utc)
    day = kickoff_utc[:10]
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
    "hh_games",
    "aa_games",
    "decision",
    "flags",
    "result",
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
        inj_home = _ctx_int(ctx.get("home_injuries"))
        inj_away = _ctx_int(ctx.get("away_injuries"))
        if inj_home is None or inj_away is None:
            inj_home, inj_away = _injury_counts(enriched_by_id.get(match_id, {}), home, away)
        home_lineup = _ctx_int(ctx.get("home_lineup_starters"))
        away_lineup = _ctx_int(ctx.get("away_lineup_starters"))
        lam_home *= _rest_multiplier(home_rest) * _injury_multiplier(inj_home) * _lineup_multiplier(home_lineup)
        lam_away *= _rest_multiplier(away_rest) * _injury_multiplier(inj_away) * _lineup_multiplier(away_lineup)

        lam_home, lam_away = _apply_stat_adjustments(lam_home, lam_away, ctx)
        lam_home, lam_away = normalize_lambdas_to_league_avg(lam_home, lam_away, league_total)

        probs = probs_from_lambdas(lam_home, lam_away, MAX_GOALS)

        odds_ev, swapped = find_odds_for_match(odds_by_day, kickoff_utc, home, away)

        # flags base por match
        base_flags: List[str] = []
        if not odds_ev:
            base_flags.append("ODDS_NOT_FOUND")
        if swapped:
            base_flags.append("ODDS_SWAPPED")

        candidates: List[Dict[str, Any]] = []

        games_sum = hh_games + aa_games
        # ✅ anclaje por evidencia efectiva (evita sobreconfianza cuando un split es grande y el otro pequeño)
        games_eff = min(hh_games, aa_games)

        ml_odds_complete = None
        btts_odds_complete = None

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

            ml_odds_complete = (len(odds_map) == 3)

            imp_sum = sum(imp_raw.values())
            imp_norm = {k: (v / imp_sum) for k, v in imp_raw.items()} if imp_sum > 0 else {}

            for side in ["HOME", "DRAW", "AWAY"]:
                if side not in odds_map:
                    continue
                odds, book = odds_map[side]
                # si odds incompleto, imp_norm puede ser engañoso; seguimos pero pick_best bloqueará BET
                p_imp = float(imp_norm.get(side) or (1.0 / odds))

                p_hat_raw = float(
                    probs["p_home"] if side == "HOME" else
                    probs["p_draw"] if side == "DRAW" else
                    probs["p_away"]
                )
                p_hat = anchor_prob(p_hat_raw, p_imp, games_eff, ANCHOR_K)
                ev = ev_decimal(p_hat, odds, 0.0)

                edge_raw = p_hat_raw - p_imp
                edge = p_hat - p_imp

                candidates.append({
                    "market": "ML",
                    "pick": side,
                    "line": None,
                    "p_hat": p_hat,
                    "p_hat_raw": p_hat_raw,
                    "odds": odds,
                    "book": book,
                    "p_implied": p_imp,
                    "edge": edge,
                    "edge_raw": edge_raw,
                    "ev": ev,
                })

        # ---------------- OU candidates (incluye .25/.75) ----------------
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

                # calcula prob OVER/UNDER y PUSH ponderados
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

                # ✅ p_implied (win) consistente con push (si tenemos ambos lados)
                p_imp_over = p_imp_under = None
                if odds_over and odds_under and odds_over > 0 and odds_under > 0:
                    p_imp_over, p_imp_under = implied_win_probs_with_push(odds_over, odds_under, p_push_w)
                else:
                    if odds_over and odds_over > 0:
                        p_imp_over = 1.0 / odds_over
                    if odds_under and odds_under > 0:
                        p_imp_under = 1.0 / odds_under

                if odds_over and odds_over > 0:
                    p_imp = float(p_imp_over) if p_imp_over is not None else (1.0 / odds_over)
                    p_over = anchor_prob(p_over_raw, p_imp, games_eff, ANCHOR_K)
                    ev = ev_decimal(p_over, odds_over, p_push_w)

                    edge_raw = p_over_raw - p_imp
                    edge = p_over - p_imp

                    candidates.append({
                        "market": "OU",
                        "pick": "OVER",
                        "line": line,
                        "p_hat": p_over,
                        "p_hat_raw": p_over_raw,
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
                    p_under = anchor_prob(p_under_raw, p_imp, games_eff, ANCHOR_K)
                    ev = ev_decimal(p_under, odds_under, p_push_w)

                    edge_raw = p_under_raw - p_imp
                    edge = p_under - p_imp

                    candidates.append({
                        "market": "OU",
                        "pick": "UNDER",
                        "line": line,
                        "p_hat": p_under,
                        "p_hat_raw": p_under_raw,
                        "odds": odds_under,
                        "book": book_under,
                        "p_implied": p_imp,
                        "edge": edge,
                        "edge_raw": edge_raw,
                        "ev": ev,
                        "p_push": p_push_w,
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

            btts_odds_complete = bool(odds_yes and odds_no and odds_yes > 0 and odds_no > 0)

            imp_sum = sum(imp_raw.values())
            imp_norm = {k: (v / imp_sum) for k, v in imp_raw.items()} if imp_sum > 0 else {}

            if odds_yes and odds_yes > 0:
                p_imp_yes = float(imp_norm.get("YES") or (1.0 / odds_yes))
                p_yes_raw = float(probs["p_btts_yes"])
                p_yes = anchor_prob(p_yes_raw, p_imp_yes, games_eff, ANCHOR_K)
                ev = ev_decimal(p_yes, odds_yes, 0.0)

                edge_raw = p_yes_raw - p_imp_yes
                edge = p_yes - p_imp_yes

                candidates.append({
                    "market": "BTTS",
                    "pick": "YES",
                    "line": None,
                    "p_hat": p_yes,
                    "p_hat_raw": p_yes_raw,
                    "odds": odds_yes,
                    "book": book_yes,
                    "p_implied": p_imp_yes,
                    "edge": edge,
                    "edge_raw": edge_raw,
                    "ev": ev,
                })

            if odds_no and odds_no > 0:
                p_imp_no = float(imp_norm.get("NO") or (1.0 / odds_no))
                p_no_raw = float(probs["p_btts_no"])
                p_no = anchor_prob(p_no_raw, p_imp_no, games_eff, ANCHOR_K)
                ev = ev_decimal(p_no, odds_no, 0.0)

                edge_raw = p_no_raw - p_imp_no
                edge = p_no - p_imp_no

                candidates.append({
                    "market": "BTTS",
                    "pick": "NO",
                    "line": None,
                    "p_hat": p_no,
                    "p_hat_raw": p_no_raw,
                    "odds": odds_no,
                    "book": book_no,
                    "p_implied": p_imp_no,
                    "edge": edge,
                    "edge_raw": edge_raw,
                    "ev": ev,
                })

        def pick_best(market: str, cand_list: List[Dict[str, Any]], ml_quality_ok: bool) -> Tuple[Dict[str, Any], str]:
            if market == "ML":
                p_min = P_MIN_ML
                ev_min = EV_MIN_ML
                required_sides = 3  # HOME/DRAW/AWAY
            elif market == "BTTS":
                p_min = P_MIN_BTTS
                ev_min = EV_MIN_BTTS
                required_sides = 2  # YES/NO
            else:
                p_min = P_MIN_OU
                ev_min = EV_MIN_OU
                required_sides = None

            decision_suffix = None
            if market == "ML" and not ml_quality_ok:
                decision_suffix = "LOW_SAMPLE"

            odds_complete = True
            if required_sides is not None:
                sides_with_odds = {c.get("pick") for c in cand_list if c.get("odds") is not None}
                if len(sides_with_odds) < required_sides:
                    odds_complete = False
                    decision_suffix = decision_suffix or "ODDS_INCOMPLETE"

            bettable: List[Dict[str, Any]] = []
            for c in cand_list:
                odds = c.get("odds")
                ev = c.get("ev")
                p_hat = c.get("p_hat")
                if odds is None or ev is None or p_hat is None:
                    continue
                if odds < ODDS_MIN:
                    continue
                if market == "ML" and odds > ODDS_MAX_ML:
                    continue
                if p_hat < p_min:
                    continue
                if ev < ev_min:
                    continue

                if odds >= 3.0:
                    edge = c.get("edge")
                    if edge is not None and edge > EDGE_MAX:
                        continue
                    if ev > EV_MAX:
                        continue

                bettable.append(c)

            # ✅ si sample bajo, NO BET para ML
            if market == "ML" and not ml_quality_ok:
                bettable = []

            # ✅ si odds incompleto, NO BET (evita falsos "value" por implied mal calculado)
            if not odds_complete:
                bettable = []

            if bettable:
                # p_hat-first (si quieres EV-first, cambia el key)
                return max(bettable, key=lambda x: (x.get("p_hat", 0.0), x.get("ev", -9999.0))), "BET"

            if cand_list:
                best = max(
                    cand_list,
                    key=lambda x: (
                        x.get("p_hat", 0.0),
                        (x.get("ev") if x.get("ev") is not None else -9999.0),
                    ),
                )
                if decision_suffix:
                    return best, f"NO_BET_{decision_suffix}"
                return best, "NO_BET"

            # fallback: sin odds/candidatos
            if market == "ML":
                ml_best = max(
                    [("HOME", probs["p_home"]), ("DRAW", probs["p_draw"]), ("AWAY", probs["p_away"])],
                    key=lambda x: x[1],
                )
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
                    }
            return best_ou, "LEAN_NO_ODDS"

        ml_candidates = [c for c in candidates if c["market"] == "ML"]
        ou_candidates = [c for c in candidates if c["market"] == "OU"]
        btts_candidates = [c for c in candidates if c["market"] == "BTTS"]
        ml_quality_ok = (hh_games >= MIN_GAMES_SPLIT and aa_games >= MIN_GAMES_SPLIT)

        if not ml_quality_ok:
            base_flags.append("LOW_SAMPLE")
        if ml_odds_complete is False:
            base_flags.append("ML_ODDS_INCOMPLETE")
        if btts_odds_complete is False:
            base_flags.append("BTTS_ODDS_INCOMPLETE")

        best_ml_pick, ml_decision = pick_best("ML", ml_candidates, ml_quality_ok)
        best_ou_pick, ou_decision = pick_best("OU", ou_candidates, ml_quality_ok)
        best_btts_pick, btts_decision = pick_best("BTTS", btts_candidates, ml_quality_ok)

        match_label = f"{home} vs {away}"
        pairs = [(best_ml_pick, ml_decision), (best_ou_pick, ou_decision), (best_btts_pick, btts_decision)]

        rows = pairs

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
                rows = [(primary[0], "BET_PRIMARY")]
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

                    best = max(pairs, key=lambda r: (_pri(r[1]), (r[0].get("p_hat") if r[0].get("p_hat") is not None else 0.0)))
                    rows = [best]
        else:
            if not WRITE_NO_BET:
                rows = [r for r in pairs if str(r[1] or "").startswith("BET")]

        if BETS_ONLY:
            rows = [r for r in rows if str(r[1] or "").startswith("BET")]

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

        books_count = len({c.get("book") for c in candidates if c.get("book")})

        for best_pick, decision in rows:
            row_flags = base_flags.copy()
            if "ODDS_INCOMPLETE" in str(decision):
                row_flags.append("ODDS_INCOMPLETE")
            if "LOW_SAMPLE" in str(decision):
                row_flags.append("LOW_SAMPLE")
            if best_pick.get("odds") is None:
                row_flags.append("NO_ODDS")
            if primary_key and _pick_key(best_pick) == primary_key:
                row_flags.append("PRIMARY")

            flags_str = ";".join(_uniq_keep_order(row_flags))

            tsv_lines.append(
                "\t".join([
                    run_id,
                    created_at_utc,
                    kickoff_utc,
                    home,
                    away,
                    match_label,
                    best_pick["market"],
                    str(best_pick["pick"]),
                    "" if best_pick.get("line") is None else str(best_pick["line"]),
                    "" if best_pick.get("odds") is None else f'{best_pick["odds"]:.3f}',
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
                    str(hh_games),
                    str(aa_games),
                    str(decision),
                    flags_str,
                    "",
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
                "ml_quality_ok": ml_quality_ok,
                "games_sum": games_sum,
                "games_eff": games_eff,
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
    Path(OUT_TSV).write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    print(f"OK -> {OUT_PATH} (items={len(out)})")
    print(f"OK -> {OUT_TSV}")
    if PRINT_PICKS_LOG:
        print("PICKS_LOG_START")
        print("\n".join(tsv_lines))
        print("PICKS_LOG_END")

if __name__ == "__main__":
    main()
