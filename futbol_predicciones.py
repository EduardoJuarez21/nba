import json
import math
import os
import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple, List
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# =========================
# Paths
# =========================
LEAGUE = os.getenv("LEAGUE", "epl")
DAY = os.getenv("DAY", "")

def _versioned_path(subdir: str, name: str) -> str:
    if DAY:
        return f"./fuente/{LEAGUE}/{subdir}/{name}_{DAY}.json"
    return f"./fuente/{LEAGUE}/{subdir}/{name}.json"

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
MAX_GOALS = int(os.getenv("MAX_GOALS", "10"))
SHRINK_K = float(os.getenv("SHRINK_K", "10"))
H2H_WEIGHT = float(os.getenv("H2H_WEIGHT", "0.20"))
H2H_MIN_N = int(os.getenv("H2H_MIN_N", "6"))

# líneas OU evaluadas por el modelo (aunque para odds típicamente usarás 2.5 o lo disponible)
OU_LINES_STR = os.getenv("OU_LINES", "2.0,2.5,3.0")
OU_LINES = [float(x.strip()) for x in OU_LINES_STR.split(",") if x.strip()]

ALLOWED_STATUS_STR = os.getenv("ALLOWED_STATUS", "SCHEDULED,TIMED")
ALLOWED_STATUS = {s.strip() for s in ALLOWED_STATUS_STR.split(",") if s.strip()}

# reglas para decidir BET/NO BET
P_MIN = float(os.getenv("P_MIN", "0.00"))
ODDS_MIN = float(os.getenv("ODDS_MIN", "1.30"))
EV_MIN = float(os.getenv("EV_MIN", "0.00"))

# matching odds
MATCH_TIME_TOL_MIN = int(os.getenv("MATCH_TIME_TOL_MIN", "180"))  # 3h tolerancia

# =========================
# Team normalize (igual estilo que tu fetch)
# =========================
STOPWORDS = {"fc", "afc", "cf", "sc", "ac", "the"}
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
            return prob_total_leq(int(x) - 1, lam_total, max_goals) if x >= 1 else 0.0
        if x % 1 == 0.5:
            return prob_total_leq(int(x), lam_total, max_goals)
        raise ValueError("Solo soporta x.0 o x.5 internamente")

    # soporta .0 y .5 (si metes .25/.75 en OU_LINES, tu versión original lo maneja;
    # aquí lo dejamos simple porque Odds API "totals" normalmente viene en .5/.0)
    if frac == 0.0:
        p_over = over_x(float(base))
        p_under = under_x(float(base))
        p_push = poisson_pmf(base, lam_total)
        return {"line": line, "p_over": p_over, "p_under": p_under, "p_push": p_push}

    if frac == 0.5:
        p_over = over_x(base + 0.5)
        p_under = under_x(base + 0.5)
        return {"line": line, "p_over": p_over, "p_under": p_under, "p_push": 0.0}

    # si te llega una línea rara, la ignoramos
    return {"line": line, "p_over": 0.0, "p_under": 0.0, "p_push": 0.0}

def ev_decimal(p_win: float, odds: float, p_push: float = 0.0) -> float:
    # EV en unidades de stake (decimal odds).
    # win: + (odds-1)
    # lose: -1
    # push: 0
    p_win = max(0.0, min(1.0, p_win))
    p_push = max(0.0, min(1.0, p_push))
    p_lose = max(0.0, 1.0 - p_win - p_push)
    return p_win * (odds - 1.0) - p_lose

# =========================
# Odds matching
# =========================
def load_json_if_exists(path: str) -> Any:
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))

def build_odds_index(odds_items: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    # index por día UTC: "YYYY-MM-DD" -> [events...]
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
    # retorna (odds_event, swapped)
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
        tsv_lines: List[str] = []
        tsv_lines.append("\t".join([
            "kickoff_utc",
            "match",
            "pick_market",
            "pick",
            "line",
            "p_hat",
            "odds",
            "book",
            "ev",
            "lambda_home",
            "lambda_away",
            "decision",
        ]))
        Path(OUT_TSV).write_text("\n".join(tsv_lines), encoding="utf-8")
        print(f"OK -> {OUT_PATH} (items=0)")
        print(f"OK -> {OUT_TSV}")
        return
    if not enr_data:
        raise SystemExit(f"No existe ENRICHED_PATH: {ENRICHED_PATH}")

    # enriched map por match_id
    enriched_by_id: Dict[str, Any] = {}
    for it in enr_data:
        mid = str(it.get("match_id") or it.get("id") or "")
        if mid:
            enriched_by_id[mid] = it

    odds_by_day = build_odds_index(odds_data or [])

    out: List[Dict[str, Any]] = []
    tsv_lines: List[str] = []
    tsv_lines.append("\t".join([
        "kickoff_utc",
        "match",
        "pick_market",
        "pick",
        "line",
        "p_hat",
        "odds",
        "book",
        "ev",
        "lambda_home",
        "lambda_away",
        "decision",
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
        league_total = float(ctx.get("league_avg_total_goals", 2.7))

        hh = ctx.get("home_home") or ctx.get("home_home_split") or {}
        aa = ctx.get("away_away") or ctx.get("away_away_split") or {}

        # base league GPG
        lh_gpg = float(ctx.get("league_home_gpg", 1.35))
        la_gpg = float(ctx.get("league_away_gpg", 1.15))

        # ratios (support per-game or total stats)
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

        probs = probs_from_lambdas(lam_home, lam_away, MAX_GOALS)

        # -------- odds merge --------
        odds_ev, swapped = find_odds_for_match(odds_by_day, kickoff_utc, home, away)

        # candidatos value (ML + OU)
        candidates: List[Dict[str, Any]] = []

        # ML candidates
        if odds_ev and odds_ev.get("best", {}).get("ml"):
            ml = odds_ev["best"]["ml"]
            # si swapped, HOME/AWAY se invierten
            home_key = "AWAY" if swapped else "HOME"
            away_key = "HOME" if swapped else "AWAY"

            for side, p_hat, odd_key in [
                ("HOME", probs["p_home"], home_key),
                ("DRAW", probs["p_draw"], "DRAW"),
                ("AWAY", probs["p_away"], away_key),
            ]:
                q = ml.get(odd_key)
                if not q:
                    continue
                odds = float(q["odds"])
                book = q.get("book")
                p_imp = 1.0 / odds if odds > 0 else 0.0
                ev = ev_decimal(p_hat, odds, 0.0)
                candidates.append({
                    "market": "ML",
                    "pick": side,
                    "line": None,
                    "p_hat": p_hat,
                    "odds": odds,
                    "book": book,
                    "p_implied": p_imp,
                    "edge": p_hat - p_imp,
                    "ev": ev,
                })

        # OU candidates (evalúa TODAS las líneas que existan en odds y elige el mejor)
        if odds_ev and odds_ev.get("best", {}).get("totals_by_line"):
            totals = odds_ev["best"]["totals_by_line"] or {}
            for line_str, sides in totals.items():
                try:
                    line = float(line_str)
                except Exception:
                    continue

                # normalmente totals viene en .0 o .5
                if not (abs(line * 2 - round(line * 2)) < 1e-9):
                    continue

                oup = ou_probs_for_line(lam_home, lam_away, line, MAX_GOALS)
                p_over = oup["p_over"]
                p_under = oup["p_under"]
                p_push = oup.get("p_push", 0.0)

                over_q = (sides or {}).get("over")
                if over_q:
                    odds = float(over_q["odds"])
                    book = over_q.get("book")
                    p_imp = 1.0 / odds if odds > 0 else 0.0
                    ev = ev_decimal(p_over, odds, p_push)
                    candidates.append({
                        "market": "OU",
                        "pick": "OVER",
                        "line": line,
                        "p_hat": p_over,
                        "odds": odds,
                        "book": book,
                        "p_implied": p_imp,
                        "edge": p_over - p_imp,
                        "ev": ev,
                        "p_push": p_push,
                    })

                under_q = (sides or {}).get("under")
                if under_q:
                    odds = float(under_q["odds"])
                    book = under_q.get("book")
                    p_imp = 1.0 / odds if odds > 0 else 0.0
                    ev = ev_decimal(p_under, odds, p_push)
                    candidates.append({
                        "market": "OU",
                        "pick": "UNDER",
                        "line": line,
                        "p_hat": p_under,
                        "odds": odds,
                        "book": book,
                        "p_implied": p_imp,
                        "edge": p_under - p_imp,
                        "ev": ev,
                        "p_push": p_push,
                    })

        def pick_best(market: str, cand_list: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], str]:
            bettable = []
            for c in cand_list:
                if c["odds"] is None:
                    continue
                if c["odds"] >= ODDS_MIN and c["p_hat"] >= P_MIN and c["ev"] >= EV_MIN:
                    bettable.append(c)

            if bettable:
                return max(bettable, key=lambda x: x["p_hat"]), "BET"
            if cand_list:
                return max(cand_list, key=lambda x: x["p_hat"]), "NO_BET"

            if market == "ML":
                ml_best = max(
                    [("HOME", probs["p_home"]), ("DRAW", probs["p_draw"]), ("AWAY", probs["p_away"])],
                    key=lambda x: x[1],
                )
                return (
                    {
                        "market": "ML",
                        "pick": ml_best[0],
                        "line": None,
                        "p_hat": ml_best[1],
                        "odds": None,
                        "book": None,
                        "p_implied": None,
                        "edge": None,
                        "ev": None,
                    },
                    "LEAN_NO_ODDS",
                )

            best_ou = None
            for line in OU_LINES:
                oup = ou_probs_for_line(lam_home, lam_away, line, MAX_GOALS)
                p_over = oup["p_over"]
                p_under = oup["p_under"]
                if best_ou is None or max(p_over, p_under) > best_ou["p_hat"]:
                    best_ou = {
                        "market": "OU",
                        "pick": "OVER" if p_over >= p_under else "UNDER",
                        "line": line,
                        "p_hat": max(p_over, p_under),
                        "odds": None,
                        "book": None,
                        "p_implied": None,
                        "edge": None,
                        "ev": None,
                    }
            return best_ou, "LEAN_NO_ODDS"

        ml_candidates = [c for c in candidates if c["market"] == "ML"]
        ou_candidates = [c for c in candidates if c["market"] == "OU"]

        best_ml_pick, ml_decision = pick_best("ML", ml_candidates)
        best_ou_pick, ou_decision = pick_best("OU", ou_candidates)

        match_label = f"{home} vs {away}"
        for best_pick, decision in [
            (best_ml_pick, ml_decision),
            (best_ou_pick, ou_decision),
        ]:
            tsv_lines.append("\t".join([
                kickoff_utc,
                match_label,
                best_pick["market"],
                str(best_pick["pick"]),
                "" if best_pick.get("line") is None else str(best_pick["line"]),
                f'{best_pick["p_hat"]:.4f}' if best_pick.get("p_hat") is not None else "",
                "" if best_pick.get("odds") is None else f'{best_pick["odds"]:.3f}',
                "" if best_pick.get("book") is None else str(best_pick["book"]),
                "" if best_pick.get("ev") is None else f'{best_pick["ev"]:.4f}',
                f"{lam_home:.4f}",
                f"{lam_away:.4f}",
                decision,
            ]))
        out.append({
            "match": m,
            "model": {
                "lambda_home": lam_home,
                "lambda_away": lam_away,
                "probs": probs,
            },
            "odds_match": {
                "found": bool(odds_ev),
                "swapped": swapped,
                "event": odds_ev,
            },
            "candidates_value": candidates,
            "best_ml_pick": {
                "decision": ml_decision,
                "pick": best_ml_pick,
            },
            "best_ou_pick": {
                "decision": ou_decision,
                "pick": best_ou_pick,
            },
        })

    os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(OUT_TSV) or ".", exist_ok=True)
    Path(OUT_PATH).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(OUT_TSV).write_text("\n".join(tsv_lines), encoding="utf-8")

    print(f"OK -> {OUT_PATH} (items={len(out)})")
    print(f"OK -> {OUT_TSV}")

if __name__ == "__main__":
    main()
