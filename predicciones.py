import json
import math
import os
from typing import Any, Dict, Optional, Tuple

# Entradas
CONTEXT_PATH = os.getenv("CONTEXT_PATH", "./out/epl_ready_context_strong.json")
ENRICHED_PATH = os.getenv("ENRICHED_PATH", "./out/epl_enriched.json")

# Salidas
OUT_PATH = os.getenv("OUT_PATH", "./out/epl_predictions_with_enriched.json")

# Config
MAX_GOALS = int(os.getenv("MAX_GOALS", "10"))
SHRINK_K = float(os.getenv("SHRINK_K", "10"))  # shrink de ratios por muestra
H2H_WEIGHT = float(os.getenv("H2H_WEIGHT", "0.20"))  # 0.0 = ignora H2H, 0.2 = suave
H2H_MIN_N = int(os.getenv("H2H_MIN_N", "6"))  # si hay menos H2H validos, no ajusta


def poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam**k) / math.factorial(k)


def probs_from_lambdas(lh: float, la: float, max_goals: int = 10) -> Dict[str, float]:
    ph = [poisson_pmf(i, lh) for i in range(max_goals + 1)]
    pa = [poisson_pmf(j, la) for j in range(max_goals + 1)]

    p_home = p_draw = p_away = 0.0
    p_over25 = 0.0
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


def safe_div(a: float, b: float) -> float:
    return a / b if b else 1.0


def shrink_ratio(ratio: float, games: int, k: float = 10.0) -> float:
    if not games or games <= 0:
        return 1.0
    w = games / (games + k)
    return 1.0 + w * (ratio - 1.0)


def h2h_metrics(h2h_obj: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """
    Calcula metricas desde head2head.matches (lista de juegos previos).
    """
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
        return {
            "h2h_n": 0,
            "h2h_avg_goals": None,
            "h2h_over25_rate": None,
            "h2h_btts_rate": None,
        }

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
    """
    Ajuste suave del total de goles esperado usando H2H:
    - Si h2h_avg > league_total -> sube lam_total un poco
    - Si h2h_avg < league_total -> baja lam_total un poco
    """
    meta = {"applied": False}
    if h2h_avg is None or league_total <= 0:
        return lam_total, meta

    rel = max(0.75, min(1.25, h2h_avg / league_total))
    factor = 1.0 + w * (rel - 1.0)
    meta = {
        "applied": True,
        "h2h_avg": h2h_avg,
        "league_total": league_total,
        "rel": rel,
        "factor": factor,
    }
    return lam_total * factor, meta


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    context_items = load_json(CONTEXT_PATH)
    enriched_items = load_json(ENRICHED_PATH)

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
        if not enr:
            detail = None
            h2h = None
        else:
            detail = enr.get("detail")
            h2h = enr.get("head2head")

        home_id = ((detail or {}).get("homeTeam") or {}).get("id")
        away_id = ((detail or {}).get("awayTeam") or {}).get("id")

        lh_gpg = float(ctx["league_home_gpg"])
        la_gpg = float(ctx["league_away_gpg"])
        league_total = lh_gpg + la_gpg

        hh = ctx["home_home_split"]
        aa = ctx["away_away_split"]

        home_attack_raw = safe_div(float(hh["gf_pg"]), lh_gpg)
        home_def_raw = safe_div(float(hh["ga_pg"]), la_gpg)
        away_attack_raw = safe_div(float(aa["gf_pg"]), la_gpg)
        away_def_raw = safe_div(float(aa["ga_pg"]), lh_gpg)

        home_attack = shrink_ratio(home_attack_raw, int(hh["games"]), SHRINK_K)
        home_def = shrink_ratio(home_def_raw, int(hh["games"]), SHRINK_K)
        away_attack = shrink_ratio(away_attack_raw, int(aa["games"]), SHRINK_K)
        away_def = shrink_ratio(away_def_raw, int(aa["games"]), SHRINK_K)

        lam_home = lh_gpg * home_attack * away_def
        lam_away = la_gpg * away_attack * home_def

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

        probs = probs_from_lambdas(lam_home, lam_away, MAX_GOALS)

        ml_best = max(
            [("HOME", probs["p_home"]), ("DRAW", probs["p_draw"]), ("AWAY", probs["p_away"])],
            key=lambda x: x[1],
        )
        ou_best = max(
            [("OVER2.5", probs["p_over25"]), ("UNDER2.5", probs["p_under25"])],
            key=lambda x: x[1],
        )
        btts_best = max(
            [("BTTS_YES", probs["p_btts_yes"]), ("BTTS_NO", probs["p_btts_no"])],
            key=lambda x: x[1],
        )

        primary = max(
            [
                ("ML", ml_best[0], ml_best[1]),
                ("OU", ou_best[0], ou_best[1]),
                ("BTTS", btts_best[0], btts_best[1]),
            ],
            key=lambda x: x[2],
        )

        out.append(
            {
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
                    "probs": probs,
                    "best": {
                        "ml": {"pick": ml_best[0], "p_hat": ml_best[1]},
                        "ou25": {"pick": ou_best[0], "p_hat": ou_best[1]},
                        "btts": {"pick": btts_best[0], "p_hat": btts_best[1]},
                    },
                    "primary_candidate": {
                        "market": primary[0],
                        "pick": primary[1],
                        "p_hat": primary[2],
                    },
                },
            }
        )

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"OK -> {OUT_PATH} (items={len(out)})")


if __name__ == "__main__":
    main()
