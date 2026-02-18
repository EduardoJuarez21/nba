# -*- coding: utf-8 -*-
"""
futbol_predicciones_patched_v2.py

Modelo genérico por liga (config por variables de entorno), alineado a los scripts "patched":

Mejoras vs tu versión:
- parse_iso_z tolerante (Z, +00, +0000, " " vs "T")
- load_json_if_exists robusto (si JSON corrupto => None)
- OU soporta líneas .0/.5/.25/.75 vía asian_total_components() (split 50/50)
- p_implied para OU con push consistente (win+lose=1-push) cuando hay ambos lados
- Anclaje a mercado usa games_eff (min split) para evitar "falsa confianza" por sumar games
- ML BET requiere: sample mínimo + odds 3-vías completas (HOME/DRAW/AWAY) => evita ML frágil
- Guardrails: edge/ev outliers aplicados sobre edge ANCLADO (y guarda edge_raw en JSON)
- NO_BET_* suffix acumula razones (LOW_SAMPLE + ODDS_INCOMPLETE)
- TSV siempre se escribe con header (aunque no haya ctx)
"""
import json
import math
import os
import re
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from dotenv import load_dotenv

load_dotenv()

# =========================
# Paths
# =========================
LEAGUE = os.getenv("LEAGUE", "epl")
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

# =========================
# Config (modelo + betting rules)
# =========================
def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    return float(raw) if raw else default


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    return int(raw) if raw else default


def _env_str(key: str, default: str) -> str:
    raw = os.getenv(key)
    return raw if raw else default


def _league_float(suffix: str, default: float) -> float:
    raw = os.getenv(f"{LEAGUE.upper()}_{suffix}")
    return float(raw) if raw else _env_float(suffix, default)


def _league_int(suffix: str, default: int) -> int:
    raw = os.getenv(f"{LEAGUE.upper()}_{suffix}")
    return int(raw) if raw else _env_int(suffix, default)


def _league_str(suffix: str, default: str) -> str:
    raw = os.getenv(f"{LEAGUE.upper()}_{suffix}")
    return raw if raw else _env_str(suffix, default)


def _parse_float_list(raw: str) -> List[float]:
    return [float(x.strip()) for x in (raw or "").split(",") if x.strip()]


MAX_GOALS = _league_int("MAX_GOALS", 10)
SHRINK_K = _league_float("SHRINK_K", 10.0)
H2H_WEIGHT = _league_float("H2H_WEIGHT", 0.20)
H2H_MIN_N = _league_int("H2H_MIN_N", 6)

OU_LINES_STR = _league_str("OU_LINES", "2.0,2.25,2.5,2.75,3.0")
OU_LINES = _parse_float_list(OU_LINES_STR)

ALLOWED_STATUS_STR = _league_str("ALLOWED_STATUS", "SCHEDULED,TIMED")
ALLOWED_STATUS = {s.strip() for s in ALLOWED_STATUS_STR.split(",") if s.strip()}

# reglas para decidir BET/NO BET
ODDS_MIN = _league_float("ODDS_MIN", 1.30)
P_MIN = _league_float("P_MIN", 0.50)
EV_MIN = _league_float("EV_MIN", 0.0)

P_MIN_ML = _league_float("P_MIN_ML", P_MIN)
EV_MIN_ML = _league_float("EV_MIN_ML", EV_MIN)

P_MIN_OU = _league_float("P_MIN_OU", max(P_MIN, 0.54))
EV_MIN_OU = _league_float("EV_MIN_OU", EV_MIN)

P_MIN_BTTS = _league_float("P_MIN_BTTS", max(P_MIN, 0.62))
EV_MIN_BTTS = _league_float("EV_MIN_BTTS", EV_MIN)

# guardrails anti-longshot / anti-outlier
ODDS_MAX_ML = _league_float("ODDS_MAX_ML", 4.50)
EDGE_MAX = _league_float("EDGE_MAX", 0.20)
EV_MAX = _league_float("EV_MAX", 0.60)

# calidad minima de sample home/away (para permitir ML)
MIN_GAMES_SPLIT = _league_int("MIN_GAMES_SPLIT", 4)

# anclaje opcional a mercado (reduce falsos value cuando el sample es bajo)
ANCHOR_TO_MARKET = _league_str("ANCHOR_TO_MARKET", "1") == "1"
ANCHOR_K = _league_float("ANCHOR_K", 20.0)

# rest / injuries / lineups
REST_SHORT_DAYS = _league_float("REST_SHORT_DAYS", 3.0)
REST_PENALTY_PER_DAY = _league_float("REST_PENALTY_PER_DAY", 0.06)
REST_PENALTY_MAX = _league_float("REST_PENALTY_MAX", 0.25)
INJURY_PENALTY_PER_PLAYER = _league_float("INJURY_PENALTY_PER_PLAYER", 0.03)
INJURY_PENALTY_MAX = _league_float("INJURY_PENALTY_MAX", 0.20)
LINEUP_PENALTY_PER_MISSING = _league_float("LINEUP_PENALTY_PER_MISSING", 0.04)
LINEUP_PENALTY_MAX = _league_float("LINEUP_PENALTY_MAX", 0.20)

# stat adjustments
SHOTS_WEIGHT = _league_float("SHOTS_WEIGHT", 0.08)
POSSESSION_WEIGHT = _league_float("POSSESSION_WEIGHT", 0.04)
CORNERS_WEIGHT = _league_float("CORNERS_WEIGHT", 0.03)
CARDS_WEIGHT = _league_float("CARDS_WEIGHT", 0.03)
STAT_ADJ_MAX = _league_float("STAT_ADJ_MAX", 0.15)

# salida
ONE_PICK_PER_MATCH = _league_str("ONE_PICK_PER_MATCH", "0") == "1"
BETS_ONLY = _league_str("BETS_ONLY", "0") == "1"
WRITE_NO_BET = _league_str("WRITE_NO_BET", "1") == "1"

# matching odds
MATCH_TIME_TOL_MIN = _league_int("MATCH_TIME_TOL_MIN", 180)  # 3h tolerancia

# =========================
# Team normalize
# =========================
STOPWORDS = {"fc", "afc", "cf", "sc", "ac", "the", "club", "de"}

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
    "facup": {
        "manchester city": "man city",
        "manchester utd": "man united",
        "manchester united": "man united",
        "tottenham hotspur": "tottenham",
        "spurs": "tottenham",
        "wolverhampton wanderers": "wolves",
        "brighton and hove albion": "brighton",
        "nottingham forest": "nottingham forest",
    },
    "laliga": {
        "rc celta de vigo": "celta vigo",
        "sevilla fc": "sevilla",
        "levante ud": "levante",
        "real madrid cf": "real madrid",
        "real betis balompie": "real betis",
        "real betis balompié": "real betis",
        "deportivo alaves": "alaves",
        "deportivo alavés": "alaves",
        "real oviedo": "oviedo",
        "rcd mallorca": "mallorca",
        "girona fc": "girona",
        "real sociedad de futbol": "real sociedad",
        "real sociedad de fútbol": "real sociedad",
        "club atletico de madrid": "atletico madrid",
        "club atlético de madrid": "atletico madrid",
        "valencia cf": "valencia",
        "athletic club": "athletic bilbao",
        "rcd espanyol de barcelona": "espanyol",
        "fc barcelona": "barcelona",
    },
    "seriea": {
        "como 1907": "como",
        "udinese calcio": "udinese",
        "genoa cfc": "genoa",
        "ac pisa 1909": "pisa",
        "us sassuolo calcio": "sassuolo",
        "parma calcio 1913": "parma",
        "juventus fc": "juventus",
        "us lecce": "lecce",
        "ss lazio": "lazio",
        "ssc napoli": "napoli",
        "acf fiorentina": "fiorentina",
        "us cremonese": "cremonese",
        "internazionale milano": "inter milan",
        "fc internazionale milano": "inter milan",
        "bologna 1909": "bologna",
        "bologna fc 1909": "bologna",
        "hellas verona fc": "hellas verona",
        "torino fc": "torino",
    },
    "ligue1": {
        "paris saint germain": "psg",
        "olympique de marseille": "marseille",
        "olympique marseille": "marseille",
        "olympique lyonnais": "lyon",
        "as monaco": "monaco",
        "losc lille": "lille",
        "ogc nice": "nice",
        "stade rennais": "rennes",
        "rc strasbourg alsace": "strasbourg",
        "stade de reims": "reims",
    },
    "primeiraliga": {
        "sporting cp": "sporting",
        "sporting lisbon": "sporting",
        "fc porto": "porto",
        "sl benfica": "benfica",
        "sport lisboa e benfica": "benfica",
        "sc braga": "braga",
        "sporting braga": "braga",
        "vitoria guimaraes": "vitoria guimaraes",
        "vitoria sc": "vitoria guimaraes",
        "gil vicente fc": "gil vicente",
        "boavista fc": "boavista",
        "rio ave fc": "rio ave",
        "cd nacional": "nacional",
        "estrela amadora": "estrela",
        "estrela da amadora": "estrela",
        "santa clara": "santa clara",
        "moreirense fc": "moreirense",
        "famalicao": "famalicao",
        "fc famalicao": "famalicao",
        "fc arouca": "arouca",
        "estoril praia": "estoril",
        "casa pia ac": "casa pia",
        "farense": "sc farense",
        "sc farense": "sc farense",
    },
    "eredivisie": {
        "ajax amsterdam": "ajax",
        "psv eindhoven": "psv",
        "feyenoord rotterdam": "feyenoord",
        "az alkmaar": "az alkmaar",
        "fc twente enschede": "twente",
        "fc twente": "twente",
        "go ahead eagles": "go ahead eagles",
        "sc heerenveen": "heerenveen",
        "fc groningen": "groningen",
        "fc utrecht": "utrecht",
        "sparta rotterdam": "sparta rotterdam",
        "nec nijmegen": "nec",
        "nac breda": "nac breda",
        "rkc waalwijk": "rkc waalwijk",
        "fortuna sittard": "fortuna sittard",
        "pec zwolle": "pec zwolle",
        "heracles almelo": "heracles",
        "almere city fc": "almere city",
        "willem ii": "willem ii",
    },
    "segundadivision": {
        "ud almeria": "almeria",
        "cd leganes": "leganes",
        "granada cf": "granada",
        "real zaragoza": "zaragoza",
        "sd huesca": "huesca",
        "sporting gijon": "sporting gijon",
        "real sporting": "sporting gijon",
        "racing de santander": "racing santander",
        "real oviedo": "oviedo",
        "cd tenerife": "tenerife",
        "elche cf": "elche",
        "cadiz cf": "cadiz",
        "deportivo la coruna": "deportivo",
        "deportivo de la coruna": "deportivo",
        "albacete balompie": "albacete",
        "cd mirandes": "mirandes",
        "cd castellon": "castellon",
        "burgos cf": "burgos",
        "cordoba cf": "cordoba",
        "levante ud": "levante",
    },
    "brasileirao": {
        "palmeiras": "palmeiras",
        "flamengo": "flamengo",
        "fluminense": "fluminense",
        "botafogo": "botafogo",
        "atletico mineiro": "atletico mineiro",
        "atletico mg": "atletico mineiro",
        "sao paulo": "sao paulo",
        "corinthians": "corinthians",
        "gremio": "gremio",
        "internacional": "internacional",
        "cruzeiro": "cruzeiro",
        "vasco da gama": "vasco",
        "vasco": "vasco",
        "santos": "santos",
        "bahia": "bahia",
        "fortaleza ec": "fortaleza",
        "fortaleza": "fortaleza",
        "bragantino": "rb bragantino",
        "red bull bragantino": "rb bragantino",
        "juventude": "juventude",
        "sport recife": "sport recife",
        "ceara": "ceara",
        "vitoria": "vitoria",
        "mirassol": "mirassol",
    },
    "ligamxfemenil": {
        "club america femenil": "america",
        "america femenil": "america",
        "club america women": "america",
        "tigres uanl femenil": "tigres",
        "tigres femenil": "tigres",
        "cf monterrey femenil": "monterrey",
        "monterrey femenil": "monterrey",
        "guadalajara femenil": "guadalajara",
        "chivas femenil": "guadalajara",
        "pachuca femenil": "pachuca",
        "pumas unam femenil": "pumas",
        "toluca femenil": "toluca",
        "club tijuana femenil": "tijuana",
        "tijuana femenil": "tijuana",
        "santos laguna femenil": "santos",
        "juarez femenil": "juarez",
        "atlas femenil": "atlas",
        "necaxa femenil": "necaxa",
        "queretaro femenil": "queretaro",
        "puebla femenil": "puebla",
        "mazatlan femenil": "mazatlan",
        "atletico san luis femenil": "atletico san luis",
        "cruz azul femenil": "cruz azul",
        "leon femenil": "leon",
    },
    "ligamx": {},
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
      - 2026-01-08T20:00:00Z
      - 2026-01-08 20:00:00+00
      - 2026-01-08 20:00:00+0000
      - 2026-01-08 20:00:00+00:00
    """
    raw = (s or "").strip().replace("Z", "+00:00").replace(" ", "T")
    raw = re.sub(r"([+-]\d{2})$", r"\1:00", raw)          # +00 -> +00:00
    raw = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", raw)   # +0000 -> +00:00
    return datetime.fromisoformat(raw).astimezone(timezone.utc)

# =========================
# Math helpers
# =========================
def poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def safe_div(a: float, b: float) -> float:
    return a / b if b else 1.0


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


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


def shrink_btts_prob(p_yes: float, games_eff: int, min_games: int = 6) -> float:
    p_yes = _clamp(float(p_yes), 0.0, 1.0)
    if games_eff is None or games_eff <= 0:
        return 0.5
    if games_eff >= min_games:
        return p_yes
    w = _clamp(float(games_eff) / float(min_games), 0.0, 1.0)
    return _clamp((1.0 - w) * 0.5 + w * p_yes, 0.0, 1.0)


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
        raise ValueError("Solo soporta x.0 o x.5 internamente")

    def under_x(x: float) -> float:
        if x % 1 == 0.0:
            return prob_total_leq(int(x) - 1, lam_total, max_goals) if x >= 1 else 0.0  # T<=x-1
        if x % 1 == 0.5:
            return prob_total_leq(int(x), lam_total, max_goals)  # T<=base
        raise ValueError("Solo soporta x.0 o x.5 internamente")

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
      - share sin vig entre over/under
      - escalas a (1 - p_push) para consistencia (win+lose+push=1)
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
    penalty = _clamp(n * INJURY_PENALTY_PER_PLAYER, 0.0, INJURY_PENALTY_MAX)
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


def _apply_ratio_adjustment(
    lam_home: float,
    lam_away: float,
    ratio: Optional[float],
    weight: float,
) -> Tuple[float, float]:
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

    # cards: más tarjetas suele penalizar ataque del equipo con más tarjetas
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
    tol = MATCH_TIME_TOL_MIN * 60

    for ev in odds_by_day.get(day, []):
        ko = ev.get("kickoff_utc")
        if not ko:
            continue
        try:
            dt2 = parse_iso_z(str(ko))
        except Exception:
            continue
        diff = abs((dt2 - dt).total_seconds())
        if diff > tol:
            continue

        eh = ev.get("home_norm") or norm_team(ev.get("home", ""))
        ea = ev.get("away_norm") or norm_team(ev.get("away", ""))

        if eh == home_n and ea == away_n:
            if diff < best_diff:
                best, best_diff, swapped_best = ev, diff, False
        elif eh == away_n and ea == home_n:
            if diff < best_diff:
                best, best_diff, swapped_best = ev, diff, True

    return best, swapped_best


def _books_count_from_event(odds_ev: Optional[Dict[str, Any]]) -> Optional[int]:
    if not odds_ev:
        return None
    for k in ("books_count", "booksCount", "bookmakers_count", "bookmakersCount"):
        v = odds_ev.get(k)
        if v is not None:
            try:
                return int(v)
            except Exception:
                pass
    books: set[str] = set()
    try:
        best = odds_ev.get("best") or {}
        ml = best.get("ml") or {}
        for side in ("HOME", "DRAW", "AWAY"):
            q = ml.get(side)
            if isinstance(q, dict) and q.get("book"):
                books.add(str(q.get("book")))
        totals = best.get("totals_by_line") or {}
        for _, sides in (totals or {}).items():
            sides = sides or {}
            for key in ("over", "under", "OVER", "UNDER"):
                q = sides.get(key)
                if isinstance(q, dict) and q.get("book"):
                    books.add(str(q.get("book")))
        btts = best.get("btts") or {}
        for key in ("YES", "NO"):
            q = btts.get(key)
            if isinstance(q, dict) and q.get("book"):
                books.add(str(q.get("book")))
    except Exception:
        return None
    return len(books) if books else None

# =========================
# Main
# =========================
def main() -> None:
    ctx_data = load_json_if_exists(CONTEXT_PATH)
    enr_data = load_json_if_exists(ENRICHED_PATH)
    odds_data = load_json_if_exists(ODDS_PATH)

    run_id = uuid.uuid4().hex
    created_at_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    header = [
        "run_id","created_at_utc","kickoff_utc","home","away","match","match_id",
        "pick_market","pick","line","odds","book","books_count",
        "lambda_home","lambda_away","p_home","p_draw","p_away",
        "p_hat","p_implied","edge","ev","hh_games","aa_games",
        "decision","flags","bet","result",
    ]

    os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(OUT_TSV) or ".", exist_ok=True)

    if not ctx_data:
        Path(OUT_PATH).write_text(json.dumps([], ensure_ascii=False, indent=2), encoding="utf-8")
        Path(OUT_TSV).write_text("\n".join(["\t".join(header)]), encoding="utf-8")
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

    out: List[Dict[str, Any]] = []
    tsv_lines: List[str] = ["\t".join(header)]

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

        hh = ctx.get("home_home") or ctx.get("home_home_split") or {}
        aa = ctx.get("away_away") or ctx.get("away_away_split") or {}

        lh_gpg = float(ctx.get("league_home_gpg", 1.35))
        la_gpg = float(ctx.get("league_away_gpg", 1.15))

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

        lam_home, lam_away = _apply_h2h_adjustments(lam_home, lam_away, ctx)
        lam_home, lam_away = _apply_stat_adjustments(lam_home, lam_away, ctx)

        probs = probs_from_lambdas(lam_home, lam_away, MAX_GOALS)

        odds_ev, swapped = find_odds_for_match(odds_by_day, kickoff_utc, home, away)
        books_count = _books_count_from_event(odds_ev)
        books_count_str = "" if books_count is None else str(int(books_count))

        candidates: List[Dict[str, Any]] = []
        games_eff = min(hh_games, aa_games)
        probs["p_btts_yes"] = shrink_btts_prob(probs["p_btts_yes"], games_eff, min_games=6)
        probs["p_btts_no"] = 1.0 - probs["p_btts_yes"]

        # -------- ML candidates --------
        ml_odds_complete = False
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
                    o = float(q["odds"])
                except Exception:
                    continue
                if o <= 0:
                    continue
                odds_map[side] = (o, q.get("book"))
                imp_raw[side] = 1.0 / o

            ml_odds_complete = all(s in odds_map for s in ("HOME", "DRAW", "AWAY"))
            imp_norm: Dict[str, float] = {}
            if ml_odds_complete:
                imp_sum = sum(imp_raw.values())
                if imp_sum > 0:
                    imp_norm = {k: (v / imp_sum) for k, v in imp_raw.items()}

            for side in ("HOME", "DRAW", "AWAY"):
                if side not in odds_map:
                    continue
                o, book = odds_map[side]
                p_imp = float(imp_norm.get(side) or (1.0 / o))
                p_hat_raw = float(probs["p_home"] if side == "HOME" else probs["p_draw"] if side == "DRAW" else probs["p_away"])
                p_hat = anchor_prob(p_hat_raw, p_imp, games_eff, ANCHOR_K) if ml_odds_complete else p_hat_raw
                ev = ev_decimal(p_hat, o, 0.0)
                edge_raw = p_hat_raw - p_imp
                edge = p_hat - p_imp

                candidates.append({
                    "market": "ML","pick": side,"line": None,
                    "p_hat": p_hat,"p_hat_raw": p_hat_raw,
                    "odds": o,"book": book,
                    "p_implied": p_imp,
                    "edge": edge,"edge_raw": edge_raw,
                    "ev": ev,
                })

        # -------- OU candidates (incluye .25/.75) --------
        if odds_ev and odds_ev.get("best", {}).get("totals_by_line"):
            totals = odds_ev["best"]["totals_by_line"] or {}
            for line_str, sides in totals.items():
                try:
                    line = float(line_str)
                except Exception:
                    continue
                comps = asian_total_components(line)
                if not comps:
                    continue

                p_over_raw = 0.0
                p_under_raw = 0.0
                p_push_w = 0.0
                for comp_line, w in comps:
                    oup = ou_probs_for_line(lam_home, lam_away, comp_line, MAX_GOALS)
                    p_over_raw += w * float(oup["p_over"])
                    p_under_raw += w * float(oup["p_under"])
                    p_push_w += w * float(oup.get("p_push", 0.0))

                over_q = (sides or {}).get("over") or (sides or {}).get("OVER")
                under_q = (sides or {}).get("under") or (sides or {}).get("UNDER")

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

                # implied win probs consistentes con push cuando hay ambos lados
                p_imp_over = p_imp_under = None
                if odds_over and odds_under and odds_over > 0 and odds_under > 0:
                    p_imp_over, p_imp_under = implied_win_probs_with_push(odds_over, odds_under, p_push_w)
                else:
                    if odds_over and odds_over > 0:
                        p_imp_over = 1.0 / odds_over
                    if odds_under and odds_under > 0:
                        p_imp_under = 1.0 / odds_under

                if odds_over and odds_over > 0 and p_imp_over is not None:
                    p_over = anchor_prob(p_over_raw, float(p_imp_over), games_eff, ANCHOR_K) if (odds_under and odds_under > 0) else p_over_raw
                    ev = ev_decimal(p_over, odds_over, p_push_w)
                    edge_raw = p_over_raw - float(p_imp_over)
                    edge = p_over - float(p_imp_over)
                    candidates.append({
                        "market":"OU","pick":"OVER","line": line,
                        "p_hat": p_over,"p_hat_raw": p_over_raw,
                        "odds": odds_over,"book": book_over,
                        "p_implied": float(p_imp_over),
                        "edge": edge,"edge_raw": edge_raw,
                        "ev": ev,"p_push": p_push_w,
                    })

                if odds_under and odds_under > 0 and p_imp_under is not None:
                    p_under = anchor_prob(p_under_raw, float(p_imp_under), games_eff, ANCHOR_K) if (odds_over and odds_over > 0) else p_under_raw
                    ev = ev_decimal(p_under, odds_under, p_push_w)
                    edge_raw = p_under_raw - float(p_imp_under)
                    edge = p_under - float(p_imp_under)
                    candidates.append({
                        "market":"OU","pick":"UNDER","line": line,
                        "p_hat": p_under,"p_hat_raw": p_under_raw,
                        "odds": odds_under,"book": book_under,
                        "p_implied": float(p_imp_under),
                        "edge": edge,"edge_raw": edge_raw,
                        "ev": ev,"p_push": p_push_w,
                    })

        # -------- BTTS candidates --------
        btts_odds_complete = False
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

            btts_odds_complete = len(imp_raw) >= 2
            imp_norm: Dict[str, float] = {}
            if btts_odds_complete:
                imp_sum = sum(imp_raw.values())
                if imp_sum > 0:
                    imp_norm = {k: (v / imp_sum) for k, v in imp_raw.items()}

            if odds_yes and odds_yes > 0:
                p_yes_raw = float(probs["p_btts_yes"])
                p_imp = float(imp_norm.get("YES") or (1.0 / odds_yes))
                p_yes = anchor_prob(p_yes_raw, p_imp, games_eff, ANCHOR_K) if btts_odds_complete else p_yes_raw
                ev = ev_decimal(p_yes, odds_yes, 0.0)
                candidates.append({
                    "market":"BTTS","pick":"YES","line": None,
                    "p_hat": p_yes,"p_hat_raw": p_yes_raw,
                    "odds": odds_yes,"book": book_yes,
                    "p_implied": p_imp,
                    "edge": p_yes - p_imp,
                    "edge_raw": p_yes_raw - p_imp,
                    "ev": ev,
                })

            if odds_no and odds_no > 0:
                p_no_raw = float(probs["p_btts_no"])
                p_imp = float(imp_norm.get("NO") or (1.0 / odds_no))
                p_no = anchor_prob(p_no_raw, p_imp, games_eff, ANCHOR_K) if btts_odds_complete else p_no_raw
                ev = ev_decimal(p_no, odds_no, 0.0)
                candidates.append({
                    "market":"BTTS","pick":"NO","line": None,
                    "p_hat": p_no,"p_hat_raw": p_no_raw,
                    "odds": odds_no,"book": book_no,
                    "p_implied": p_imp,
                    "edge": p_no - p_imp,
                    "edge_raw": p_no_raw - p_imp,
                    "ev": ev,
                })

        # ---------------- decision ----------------
        def pick_best(
            market: str,
            cand_list: List[Dict[str, Any]],
            ml_quality_ok: bool,
            ml_odds_complete: bool,
            btts_odds_complete: bool,
        ) -> Tuple[Dict[str, Any], str, List[str]]:
            flags: List[str] = []

            if market == "ML":
                p_min, ev_min = P_MIN_ML, EV_MIN_ML
            elif market == "BTTS":
                p_min, ev_min = P_MIN_BTTS, EV_MIN_BTTS
            else:
                p_min, ev_min = P_MIN_OU, EV_MIN_OU

            reasons: List[str] = []

            if market == "ML":
                if not ml_quality_ok:
                    reasons.append("LOW_SAMPLE")
                    flags.append("ML_LOW_SAMPLE")
                if not ml_odds_complete:
                    reasons.append("ODDS_INCOMPLETE")
                    flags.append("ML_ODDS_INCOMPLETE")

            if market == "BTTS" and not btts_odds_complete and any(c.get("odds") is not None for c in cand_list):
                reasons.append("ODDS_INCOMPLETE")
                flags.append("BTTS_ODDS_INCOMPLETE")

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

                # outliers (longshots)
                if float(odds) >= 3.0:
                    edge = c.get("edge")
                    if edge is not None and float(edge) > EDGE_MAX:
                        continue
                    if float(ev) > EV_MAX:
                        continue

                bettable.append(c)

            # bloqueos duros
            if market == "ML" and (not ml_quality_ok or not ml_odds_complete):
                bettable = []
            if market == "BTTS" and (not btts_odds_complete) and any(c.get("odds") is not None for c in cand_list):
                bettable = []

            if bettable:
                best = max(bettable, key=lambda x: (x.get("p_hat", 0.0), x.get("ev", -9999.0)))
                return best, "BET", flags

            if cand_list:
                best = max(cand_list, key=lambda x: (x.get("p_hat", 0.0), (x.get("ev") if x.get("ev") is not None else -9999.0)))
                if reasons:
                    return best, "NO_BET_" + "_".join(sorted(set(reasons))), flags
                return best, "NO_BET", flags

            # fallback sin odds
            flags.append("NO_ODDS")
            if market == "ML":
                ml_best = max([("HOME", probs["p_home"]), ("DRAW", probs["p_draw"]), ("AWAY", probs["p_away"])], key=lambda x: x[1])
                return ({
                    "market": "ML","pick": ml_best[0],"line": None,
                    "p_hat": float(ml_best[1]),"p_hat_raw": float(ml_best[1]),
                    "odds": None,"book": None,"p_implied": None,"edge": None,"edge_raw": None,"ev": None,
                }, "LEAN_NO_ODDS", flags)

            if market == "BTTS":
                btts_pick = "YES" if probs["p_btts_yes"] >= probs["p_btts_no"] else "NO"
                p_hat = float(probs["p_btts_yes"] if btts_pick == "YES" else probs["p_btts_no"])
                return ({
                    "market":"BTTS","pick": btts_pick,"line": None,
                    "p_hat": p_hat,"p_hat_raw": p_hat,
                    "odds": None,"book": None,"p_implied": None,"edge": None,"edge_raw": None,"ev": None,
                }, "LEAN_NO_ODDS", flags)

            best_ou = None
            for line in OU_LINES:
                comps = asian_total_components(line)
                if not comps:
                    continue
                p_over = p_under = 0.0
                for comp_line, w in comps:
                    oup = ou_probs_for_line(lam_home, lam_away, comp_line, MAX_GOALS)
                    p_over += w * float(oup["p_over"])
                    p_under += w * float(oup["p_under"])
                if best_ou is None or max(p_over, p_under) > float(best_ou["p_hat"]):
                    best_ou = {
                        "market":"OU",
                        "pick":"OVER" if p_over >= p_under else "UNDER",
                        "line": line,
                        "p_hat": max(p_over, p_under),
                        "p_hat_raw": max(p_over, p_under),
                        "odds": None,"book": None,"p_implied": None,"edge": None,"edge_raw": None,"ev": None,
                    }
            return best_ou, "LEAN_NO_ODDS", flags

        ml_candidates = [c for c in candidates if c["market"] == "ML"]
        ou_candidates = [c for c in candidates if c["market"] == "OU"]
        btts_candidates = [c for c in candidates if c["market"] == "BTTS"]

        ml_quality_ok = (hh_games >= MIN_GAMES_SPLIT and aa_games >= MIN_GAMES_SPLIT)

        best_ml_pick, ml_decision, ml_flags = pick_best("ML", ml_candidates, ml_quality_ok, ml_odds_complete, btts_odds_complete)
        best_ou_pick, ou_decision, ou_flags = pick_best("OU", ou_candidates, ml_quality_ok, ml_odds_complete, btts_odds_complete)
        best_btts_pick, btts_decision, btts_flags = pick_best("BTTS", btts_candidates, ml_quality_ok, ml_odds_complete, btts_odds_complete)

        match_label = f"{home} vs {away}"
        pairs: List[Tuple[Dict[str, Any], str, List[str]]] = [
            (best_ml_pick, ml_decision, ml_flags),
            (best_ou_pick, ou_decision, ou_flags),
            (best_btts_pick, btts_decision, btts_flags),
        ]
        rows = [(p, d, fl) for (p, d, fl) in pairs]

        if ONE_PICK_PER_MATCH:
            bet_rows = [r for r in rows if str(r[1] or "").startswith("BET")]
            if bet_rows:
                primary = max(bet_rows, key=lambda r: ((r[0].get("ev") if r[0].get("ev") is not None else -9999.0), (r[0].get("p_hat") if r[0].get("p_hat") is not None else 0.0)))
                rows = [(primary[0], "BET_PRIMARY", primary[2])]
            else:
                if not WRITE_NO_BET:
                    rows = []
                else:
                    best = max(rows, key=lambda r: (r[0].get("p_hat") if r[0].get("p_hat") is not None else 0.0))
                    rows = [best]
        else:
            if not WRITE_NO_BET:
                rows = [r for r in rows if str(r[1] or "").startswith("BET")]

        if BETS_ONLY:
            rows = [r for r in rows if str(r[1] or "").startswith("BET")]

        if not rows and not WRITE_NO_BET:
            continue

        def _pick_key(pick: Dict[str, Any]) -> Tuple[Any, Any, Any, Any]:
            return (pick.get("market"), pick.get("pick"), pick.get("line"), pick.get("odds"))

        def _pick_primary(rows_list: List[Tuple[Dict[str, Any], str, List[str]]]) -> Optional[Dict[str, Any]]:
            best_pick = None
            best_p = None
            for pick, _, _ in rows_list:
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

        base_flags: List[str] = []
        if not odds_ev:
            base_flags.append("ODDS_NOT_FOUND")
        if swapped:
            base_flags.append("ODDS_SWAPPED")

        saved_keys: Set[Tuple[Any, Any, Any, Any]] = set()

        for best_pick, decision, row_flags in rows:
            flags = base_flags + (row_flags or [])
            if primary_key and _pick_key(best_pick) == primary_key:
                flags.append("PRIMARY")
            best_pick["_final_flags"] = flags.copy()
            saved_keys.add(_pick_key(best_pick))
            flags_str = ",".join(sorted(set(flags))) if flags else ""
            bet_level = _bet_level(best_pick, decision)
            best_pick["_bet_level"] = bet_level
            best_pick["bet"] = bet_level

            tsv_lines.append("\t".join([
                run_id,
                created_at_utc,
                str(kickoff_utc),
                str(home),
                str(away),
                match_label,
                match_id,
                str(best_pick.get("market") or ""),
                str(best_pick.get("pick") or ""),
                "" if best_pick.get("line") is None else str(best_pick.get("line")),
                "" if best_pick.get("odds") is None else f'{float(best_pick["odds"]):.3f}',
                "" if best_pick.get("book") is None else str(best_pick.get("book")),
                books_count_str,
                f"{lam_home:.4f}",
                f"{lam_away:.4f}",
                f'{probs["p_home"]:.4f}',
                f'{probs["p_draw"]:.4f}',
                f'{probs["p_away"]:.4f}',
                f'{best_pick["p_hat"]:.4f}' if best_pick.get("p_hat") is not None else "",
                f'{best_pick["p_implied"]:.4f}' if best_pick.get("p_implied") is not None else "",
                f'{best_pick["edge"]:.4f}' if best_pick.get("edge") is not None else "",
                "" if best_pick.get("ev") is None else f'{best_pick["ev"]:.4f}',
                str(hh_games),
                str(aa_games),
                str(decision),
                flags_str,
                str(bet_level),
                "",
            ]))

        out.append({
            "meta": {"run_id": run_id, "created_at_utc": created_at_utc, "league": LEAGUE, "day": DAY or None},
            "match": m,
            "model": {"lambda_home": lam_home, "lambda_away": lam_away, "probs": probs},
            "quality": {"hh_games": hh_games, "aa_games": aa_games, "games_eff": games_eff, "ml_quality_ok": ml_quality_ok, "ml_odds_complete": ml_odds_complete},
            "odds_match": {"found": bool(odds_ev), "swapped": swapped, "event": odds_ev},
            "candidates_value": candidates,
            "best_ml_pick": {"decision": ml_decision, "pick": best_ml_pick},
            "best_ou_pick": {"decision": ou_decision, "pick": best_ou_pick},
            "best_btts_pick": {"decision": btts_decision, "pick": best_btts_pick},
        })

    Path(OUT_PATH).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(OUT_TSV).write_text("\n".join(tsv_lines), encoding="utf-8")

    print(f"OK -> {OUT_PATH} (items={len(out)})")
    print(f"OK -> {OUT_TSV}")

if __name__ == "__main__":
    main()
