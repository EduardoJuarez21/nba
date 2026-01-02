import json
import math
import os
from typing import Any, Dict, Optional, Tuple, List

# =========================
# Paths
# =========================
CONTEXT_PATH = os.getenv("CONTEXT_PATH", "./out/epl_ready_context_strong.json")
ENRICHED_PATH = os.getenv("ENRICHED_PATH", "./out/epl_enriched.json")
OUT_PATH = os.getenv("OUT_PATH", "./out/epl_predictions_with_enriched.json")

# =========================
# Config
# =========================
MAX_GOALS = int(os.getenv("MAX_GOALS", "10"))          # truncación Poisson (0..MAX_GOALS)
SHRINK_K = float(os.getenv("SHRINK_K", "10"))          # shrink ratios por muestra
H2H_WEIGHT = float(os.getenv("H2H_WEIGHT", "0.20"))    # ajuste suave con H2H (0 ignora)
H2H_MIN_N = int(os.getenv("H2H_MIN_N", "6"))           # mínimo H2H válidos para ajustar

# líneas OU a evaluar (incluye .25 y .75)
OU_LINES_STR = os.getenv("OU_LINES", "2.0,2.25,2.5,2.75,3.0")
OU_LINES = [float(x.strip()) for x in OU_LINES_STR.split(",") if x.strip()]

# Filtrado por status (para picks prepartido típicamente TIMED/SCHEDULED)
ALLOWED_STATUS_STR = os.getenv("ALLOWED_STATUS", "SCHEDULED,TIMED")
ALLOWED_STATUS = {s.strip() for s in ALLOWED_STATUS_STR.split(",") if s.strip()}


# =========================
# Math helpers
# =========================
def poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)

def safe_div(a: float, b: float) -> float:
    return a / b if b else 1.0

def shrink_ratio(ratio: float, games: int, k: float = 10.0) -> float:
    """
    Shrink hacia 1.0: ratio' = 1 + w*(ratio-1), donde w = games/(games+k)
    """
    if not games or games <= 0:
        return 1.0
    w = games / (games + k)
    return 1.0 + w * (ratio - 1.0)

def probs_from_lambdas(lh: float, la: float, max_goals: int = 10) -> Dict[str, float]:
    ph = [poisson_pmf(i, lh) for i in range(max_goals + 1)]
    pa = [poisson_pmf(j, la) for j in range(max_goals + 1)]

    p_home = p_draw = p_away = 0.0
    p_btts_yes = 0.0

    # Total distribution (para OU multi-línea lo calculamos aparte con lam_total)
    p_over25 = 0.0

    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            p = ph[i] * pa[j]
            if i > j:
                p_home += p
            elif i < j:
                p_away += p
            else:
                p_draw += p

            if i + j >= 3:
                p_over25 += p
            if i > 0 and j > 0:
                p_btts_yes += p

    return {
        "p_home": p_home,
        "p_draw": p_draw,
        "p_away": p_away,
        "p_over25": p_over25,
        "p_under25": 1 - p_over25,
        "p_btts_yes": p_btts_yes,
        "p_btts_no": 1 - p_btts_yes,
    }

def prob_total_leq(k: int, lam_total: float, max_goals: int) -> float:
    """
    P(TotalGoals <= k) con Poisson(lam_total) truncado a max_goals.
    Nota: truncar a 10-12 suele ser ok para fútbol; puedes subir MAX_GOALS si quieres.
    """
    s = 0.0
    for g in range(0, min(k, max_goals) + 1):
        s += poisson_pmf(g, lam_total)
    return s

def ou_probs_for_line(lam_home: float, lam_away: float, line: float, max_goals: int) -> Dict[str, float]:
    """
    Devuelve probabilidades Over/Under para línea .0/.5/.25/.75
    Interpretación quarter-lines como half-stake:
      Over 2.25 = 0.5*Over 2.0 + 0.5*Over 2.5
      Under 2.25 = 0.5*Under 2.0 + 0.5*Under 2.5
      Over 2.75 = 0.5*Over 2.5 + 0.5*Over 3.0
      Under 2.75 = 0.5*Under 2.5 + 0.5*Under 3.0
    """
    lam_total = lam_home + lam_away
    frac = round(line - int(line), 2)
    base = int(line)

    def over_x(x: float) -> float:
        # Over x.0 => P(T >= x+1) (T==x es push)
        # Over x.5 => P(T >= base+1)
        if x % 1 == 0.0:
            return 1.0 - prob_total_leq(int(x), lam_total, max_goals)
        if x % 1 == 0.5:
            return 1.0 - prob_total_leq(int(x), lam_total, max_goals)
        raise ValueError("Solo soporta x.0 o x.5 internamente")

    def under_x(x: float) -> float:
        # Under x.0 => P(T <= x-1) (T==x es push)
        # Under x.5 => P(T <= base)
        if x % 1 == 0.0:
            return prob_total_leq(int(x) - 1, lam_total, max_goals) if x >= 1 else 0.0
        if x % 1 == 0.5:
            return prob_total_leq(int(x), lam_total, max_goals)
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

    if frac == 0.25:
        p_over = 0.5 * over_x(float(base)) + 0.5 * over_x(base + 0.5)
        p_under = 0.5 * under_x(float(base)) + 0.5 * under_x(base + 0.5)
        return {"line": line, "p_over": p_over, "p_under": p_under, "p_push": 0.0}

    if frac == 0.75:
        p_over = 0.5 * over_x(base + 0.5) + 0.5 * over_x(float(base + 1))
        p_under = 0.5 * under_x(base + 0.5) + 0.5 * under_x(float(base + 1))
        return {"line": line, "p_over": p_over, "p_under": p_under, "p_push": 0.0}

    raise ValueError(f"Línea OU no soportada: {line}")


# =========================
# H2H helpers
# =========================
def h2h_metrics(h2h_obj: Dict[str, Any]) -> Dict[str, Optional[float]]:
    matches = (h2h_obj or {}).get("matches") or []
    n = 0
    total_goals = 0
    over25 = 0
    btts = 0

    for m in matches:
        ft = ((m.get("score") or {}).get("fullTime") or {})
        hg, ag = ft.get("home"), ft.get("away")
        if not isinstance(hg, int) or not isinstance(ag, int):
            continue
        n += 1
        g = hg + ag
        total_goals += g
        if g >= 3:
            over25 += 1
        if hg > 0 and ag > 0:
            btts += 1

    if n == 0:
        return {"h2h_n": 0, "h2h_avg_goals": None, "h2h_over25_rate": None, "h2h_btts_rate": None}

    return {
        "h2h_n": n,
        "h2h_avg_goals": total_goals / n,
        "h2h_over25_rate": over25 / n,
        "h2h_btts_rate": btts / n,
    }

def adjust_total_lambda_with_h2h(
    lam_total: float,
    league_total: float,
    h2h_avg: Optional[float],
    w: float,
) -> Tuple[float, Dict[str, Any]]:
    meta = {"applied": False}
    if h2h_avg is None or league_total <= 0:
        return lam_total, meta

    rel = max(0.75, min(1.25, h2h_avg / league_total))
    factor = 1.0 + w * (rel - 1.0)
    meta = {"applied": True, "h2h_avg": h2h_avg, "league_total": league_total, "rel": rel, "factor": factor}
    return lam_total * factor, meta


# =========================
# IO
# =========================
def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    context_items = load_json(CONTEXT_PATH)
    enriched_items = load_json(ENRICHED_PATH)

    # indexa enriched por match_id
    enriched_by_id: Dict[int, Dict[str, Any]] = {}
    for e in enriched_items:
        mid = (e.get("match") or {}).get("match_id")
        if mid is not None:
            enriched_by_id[int(mid)] = e

    out = []
    for it in context_items:
        m = it["match"]
        ctx = it["context"]
        mid = int(m["match_id"])

        enr = enriched_by_id.get(mid)
        detail = enr.get("detail") if enr else None
        h2h = enr.get("head2head") if enr else None

        home_id = ((detail or {}).get("homeTeam") or {}).get("id")
        away_id = ((detail or {}).get("awayTeam") or {}).get("id")

        # base lambdas desde splits (context)
        lh_gpg = float(ctx["league_home_gpg"])
        la_gpg = float(ctx["league_away_gpg"])
        league_total = lh_gpg + la_gpg

        hh = ctx["home_home_split"]
        aa = ctx["away_away_split"]

        home_attack_raw = safe_div(float(hh["gf_pg"]), lh_gpg)
        home_def_raw    = safe_div(float(hh["ga_pg"]), la_gpg)
        away_attack_raw = safe_div(float(aa["gf_pg"]), la_gpg)
        away_def_raw    = safe_div(float(aa["ga_pg"]), lh_gpg)

        home_attack = shrink_ratio(home_attack_raw, int(hh["games"]), SHRINK_K)
        home_def    = shrink_ratio(home_def_raw,    int(hh["games"]), SHRINK_K)
        away_attack = shrink_ratio(away_attack_raw, int(aa["games"]), SHRINK_K)
        away_def    = shrink_ratio(away_def_raw,    int(aa["games"]), SHRINK_K)

        lam_home = lh_gpg * home_attack * away_def
        lam_away = la_gpg * away_attack * home_def

        # H2H adjustment (suave)
        h2h_m = h2h_metrics(h2h or {})
        adj_meta = {"applied": False}
        if h2h_m["h2h_n"] and h2h_m["h2h_n"] >= H2H_MIN_N and H2H_WEIGHT > 0:
            lam_total = lam_home + lam_away
            lam_total_adj, adj_meta = adjust_total_lambda_with_h2h(
                lam_total=lam_total,
                league_total=league_total,
                h2h_avg=h2h_m["h2h_avg_goals"],
                w=H2H_WEIGHT,
            )
            if lam_total > 0:
                scale = lam_total_adj / lam_total
                lam_home *= scale
                lam_away *= scale

        # ML & BTTS probabilities
        probs = probs_from_lambdas(lam_home, lam_away, MAX_GOALS)

        # OU multi-línea (Over + Under) y mejor OU global
        ou_lines: List[Dict[str, Any]] = []
        best_ou_pick = None  # ("OVER2.75" / "UNDER2.0", p_hat)

        for line in OU_LINES:
            oup = ou_probs_for_line(lam_home, lam_away, line, MAX_GOALS)
            p_over = oup["p_over"]
            p_under = oup["p_under"]

            ou_lines.append({
                "line": line,
                "over": {"pick": f"OVER{line}", "p_hat": p_over},
                "under": {"pick": f"UNDER{line}", "p_hat": p_under},
                "p_push": oup.get("p_push", 0.0)
            })

            # mejor side de esa línea
            side_pick = (f"OVER{line}", p_over) if p_over >= p_under else (f"UNDER{line}", p_under)

            # mejor OU global entre todas las líneas
            if (best_ou_pick is None) or (side_pick[1] > best_ou_pick[1]):
                best_ou_pick = side_pick

        # best picks por mercado
        ml_best = max(
            [("HOME", probs["p_home"]), ("DRAW", probs["p_draw"]), ("AWAY", probs["p_away"])],
            key=lambda x: x[1],
        )
        btts_best = max(
            [("BTTS_YES", probs["p_btts_yes"]), ("BTTS_NO", probs["p_btts_no"])],
            key=lambda x: x[1],
        )

        ou_best = best_ou_pick if best_ou_pick else ("OVER2.5", probs["p_over25"])

        # primary entre ML vs OU(best) vs BTTS
        primary = max(
            [
                ("ML", ml_best[0], ml_best[1]),
                ("OU", ou_best[0], ou_best[1]),
                ("BTTS", btts_best[0], btts_best[1]),
            ],
            key=lambda x: x[2],
        )

        out.append({
            "match": m,
            "teams": {"home_id": home_id, "away_id": away_id},
            "context": ctx,
            "enriched": {
                "h2h_metrics": h2h_m,
                "h2h_adjustment": adj_meta,
            },
            "model": {
                "lambda_home": lam_home,
                "lambda_away": lam_away,
                "probs": probs,  # incluye p_over25/p_under25 por compatibilidad
                "best": {
                    "ml": {"pick": ml_best[0], "p_hat": ml_best[1]},
                    "ou": {
                        "lines": ou_lines,  # over/under para cada línea
                        "best": {"pick": ou_best[0], "p_hat": ou_best[1]}
                    },
                    "btts": {"pick": btts_best[0], "p_hat": btts_best[1]},
                },
                "primary_candidate": {"market": primary[0], "pick": primary[1], "p_hat": primary[2]},
            }
        })

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"OK -> {OUT_PATH} (items={len(out)})")


if __name__ == "__main__":
    main()
