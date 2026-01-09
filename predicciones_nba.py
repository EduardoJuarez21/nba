import json
import math
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

from nba_utils import versioned_path
from services import _db_put_picks, _db_put_picks_rows

LEAGUE = os.getenv("LEAGUE", "nba")
DAY = os.getenv("DAY", "").strip()
if not DAY:
    raise SystemExit("Falta DAY en .env (YYYY-MM-DD)")

CONTEXT_PATH = os.getenv("OUT_PATH_FEATURES", versioned_path(LEAGUE, "features", "ready_context", DAY))
OUT_PATH = os.getenv("OUT_PATH_PRED", versioned_path(LEAGUE, "predictions", "predictions", DAY))
OUT_TSV = os.getenv("OUT_TSV", f"./out/{LEAGUE}/picks_{DAY}.tsv")

# ===== thresholds =====
# P-only defaults (puedes override con .env)
P_MIN = float(os.getenv("P_MIN", "0.60"))
ODDS_MIN = float(os.getenv("ODDS_MIN", "1.30"))
EV_MIN = float(os.getenv("EV_MIN", "0.00"))

# ===== calibration params =====
# Sustituyen el "scale" de la logística con algo más interpretable:
# margen esperado ~ Normal(mu=exp_margin, sigma=MARGIN_SIGMA)
# total esperado  ~ Normal(mu=exp_total,  sigma=TOTAL_SIGMA)
MARGIN_SIGMA = float(os.getenv("NBA_MARGIN_SIGMA", "12.5"))
TOTAL_SIGMA = float(os.getenv("NBA_TOTAL_SIGMA", "15.0"))

# ===== TSV columns =====
TSV_COLS = [
    "run_id",
    "created_at_utc",
    "kickoff_utc",
    "home",
    "away",
    "match",
    "market",
    "pick",
    "line",
    "odds",
    "book",
    "books_count",
    "exp_home",
    "exp_away",
    "exp_total",
    "exp_margin",
    "stake_u",
    "p_hat",
    "p_implied",
    "edge",
    "ev",
    "hh_games",
    "aa_games",
    "decision",
    "flags",
    "result",
]
TSV_HEADER = "\t".join(TSV_COLS)

def _stake_units(p_hat: float | None) -> float:
    if not isinstance(p_hat, (int, float)):
        return 0.0
    if p_hat >= 0.68:
        return 0.20
    if p_hat >= 0.64:
        return 0.15
    if p_hat >= 0.60:
        return 0.10
    return 0.0


# Para compatibilidad (ya no se usan, pero los dejo por si tu .env los trae)
_ = float(os.getenv("NBA_MARGIN_SCALE", "13.0"))
_ = float(os.getenv("NBA_TOTAL_SCALE", "15.0"))


def _read_json(path: str) -> Any:
    if not Path(path).is_file():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _norm_cdf(z: float) -> float:
    # CDF Normal estándar usando erf (sin dependencias externas)
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _ev_decimal(p_win: float, odds: float) -> float:
    p_win = max(0.0, min(1.0, p_win))
    p_lose = 1.0 - p_win
    return p_win * (odds - 1.0) - p_lose


def _p_implied_decimal(odds: float) -> float:
    if not odds or odds <= 0:
        return 0.0
    return 1.0 / odds


def _p_implied_pair(odds_a: float | None, odds_b: float | None) -> Tuple[float | None, float | None]:
    """
    Quita vig normalizando el par:
      pA = (1/oddsA) / ((1/oddsA)+(1/oddsB))
      pB = (1/oddsB) / ((1/oddsA)+(1/oddsB))
    """
    if not odds_a or not odds_b or odds_a <= 0 or odds_b <= 0:
        return None, None
    ia = 1.0 / odds_a
    ib = 1.0 / odds_b
    s = ia + ib
    if s <= 0:
        return None, None
    return ia / s, ib / s


def _as_float(x: Any) -> float | None:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def _expected_points(home: Dict[str, Any], away: Dict[str, Any]) -> Tuple[float, float, str, List[str]]:
    """
    Retorna:
      exp_home, exp_away,
      data_quality: "OK" | "LOW",
      missing: lista de campos faltantes (para flags)
    """
    missing: List[str] = []

    home_pf = _as_float(home.get("pf_pg"))
    home_pa = _as_float(home.get("pa_pg"))
    away_pf = _as_float(away.get("pf_pg"))
    away_pa = _as_float(away.get("pa_pg"))

    if home_pf is None:
        missing.append("HOME_PF")
        home_pf = 110.0
    if home_pa is None:
        missing.append("HOME_PA")
        home_pa = 110.0
    if away_pf is None:
        missing.append("AWAY_PF")
        away_pf = 110.0
    if away_pa is None:
        missing.append("AWAY_PA")
        away_pa = 110.0

    exp_home = (home_pf + away_pa) / 2.0
    exp_away = (away_pf + home_pa) / 2.0

    data_quality = "LOW" if missing else "OK"
    return exp_home, exp_away, data_quality, missing


def _pick_best(candidates: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], str]:
    """
    - BET: pasa thresholds (odds, p_hat)  # EV es informativo
    - si no hay BET, NO_BET con el "mejor" candidato
    desempate por EV.
    """
    if not candidates:
        return {}, "NO_PICK"

    bettable = [
        c
        for c in candidates
        if c.get("odds") is not None
        and c["odds"] >= ODDS_MIN
        and c.get("p_hat") is not None
        and c["p_hat"] >= P_MIN
    ]
    if bettable:
        return max(bettable, key=lambda x: (x["p_hat"], x.get("ev", -9999.0))), "BET"

    return max(candidates, key=lambda x: (x.get("p_hat", 0.0), x.get("ev", -9999.0))), "NO_BET"


def _injuries_suspect(context: Dict[str, Any]) -> bool:
    """
    Si injuries_unknown=False pero:
      - home_injuries y away_injuries están vacíos
      - y counts están en 0 o faltan
    => probablemente no se parseó (sospechoso).
    """
    if bool(context.get("injuries_unknown")):
        return False

    home_inj = context.get("home_injuries") or []
    away_inj = context.get("away_injuries") or []
    if home_inj or away_inj:
        return False

    def _all_zero(flags: Dict[str, Any]) -> bool:
        counts = (flags or {}).get("counts") or {}
        if not isinstance(counts, dict) or not counts:
            return True
        return all((_as_float(v) or 0.0) == 0.0 for v in counts.values())

    hf = context.get("home_injury_flags") or {}
    af = context.get("away_injury_flags") or {}
    return _all_zero(hf) and _all_zero(af)


def _books_count_for_pick(candidates: List[Dict[str, Any]], best_pick: Dict[str, Any]) -> int:
    mkt = best_pick.get("market")
    line = best_pick.get("line")

    def same_bucket(c: Dict[str, Any]) -> bool:
        if c.get("market") != mkt:
            return False
        if mkt in ("TOTAL", "SPREAD"):
            return c.get("line") == line
        # ML (sin line)
        return True

    return len({c.get("book") for c in candidates if same_bucket(c) and c.get("book")})


def main() -> None:
    ctx = _read_json(CONTEXT_PATH) or []
    if not ctx:
        Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
        Path(OUT_TSV).parent.mkdir(parents=True, exist_ok=True)
        Path(OUT_PATH).write_text(json.dumps([], ensure_ascii=False, indent=2), encoding="utf-8")
        Path(OUT_TSV).write_text(TSV_HEADER + "\n", encoding="utf-8")
        print(f"OK -> {OUT_PATH} (items=0)")
        print(f"OK -> {OUT_TSV}")
        return

    run_id = uuid.uuid4().hex
    created_at_utc = datetime.utcnow().isoformat() + "Z"

    out: List[Dict[str, Any]] = []
    tsv_lines = [TSV_HEADER]

    for item in ctx:
        match = item.get("match") or {}
        odds = item.get("odds") or {}
        context = item.get("context") or {}

        home = match.get("home") or ""
        away = match.get("away") or ""
        kickoff = match.get("utc_kickoff") or ""

        home_strength = context.get("home_strength") or {}
        away_strength = context.get("away_strength") or {}

        exp_home, exp_away, data_quality, missing_stats = _expected_points(home_strength, away_strength)
        exp_total = exp_home + exp_away
        exp_margin = exp_home - exp_away

        candidates: List[Dict[str, Any]] = []

        # ======================
        # ML (HOME/AWAY) — p̂ via Normal CDF, p_implied sin vig si hay ambos lados
        # ======================
        ml = (odds.get("best") or {}).get("ml") or {}
        odds_home = float(ml["HOME"]["odds"]) if ml.get("HOME") else None
        odds_away = float(ml["AWAY"]["odds"]) if ml.get("AWAY") else None

        p_imp_home, p_imp_away = _p_implied_pair(odds_home, odds_away)
        # fallback si falta un lado
        if p_imp_home is None and odds_home:
            p_imp_home = _p_implied_decimal(odds_home)
        if p_imp_away is None and odds_away:
            p_imp_away = _p_implied_decimal(odds_away)

        if ml.get("HOME") and odds_home:
            p_hat = _norm_cdf(exp_margin / MARGIN_SIGMA)
            candidates.append(
                {
                    "market": "ML",
                    "pick": "HOME",
                    "line": None,
                    "p_hat": p_hat,
                    "odds": odds_home,
                    "book": ml["HOME"].get("book"),
                    "p_implied": p_imp_home,
                    "edge": (p_hat - p_imp_home) if p_imp_home is not None else None,
                    "ev": _ev_decimal(p_hat, odds_home),
                }
            )

        if ml.get("AWAY") and odds_away:
            p_hat = _norm_cdf((-exp_margin) / MARGIN_SIGMA)
            candidates.append(
                {
                    "market": "ML",
                    "pick": "AWAY",
                    "line": None,
                    "p_hat": p_hat,
                    "odds": odds_away,
                    "book": ml["AWAY"].get("book"),
                    "p_implied": p_imp_away,
                    "edge": (p_hat - p_imp_away) if p_imp_away is not None else None,
                    "ev": _ev_decimal(p_hat, odds_away),
                }
            )

        # ======================
        # TOTAL — p̂ via Normal CDF, p_implied sin vig por línea
        # ======================
        totals = (odds.get("best") or {}).get("totals_by_line") or {}
        for line_str, sides in totals.items():
            line = _as_float(line_str)
            if line is None:
                continue

            odds_over = float(sides["over"]["odds"]) if sides.get("over") else None
            odds_under = float(sides["under"]["odds"]) if sides.get("under") else None

            p_imp_over, p_imp_under = _p_implied_pair(odds_over, odds_under)
            if p_imp_over is None and odds_over:
                p_imp_over = _p_implied_decimal(odds_over)
            if p_imp_under is None and odds_under:
                p_imp_under = _p_implied_decimal(odds_under)

            if sides.get("over") and odds_over:
                p_hat = _norm_cdf((exp_total - line) / TOTAL_SIGMA)
                candidates.append(
                    {
                        "market": "TOTAL",
                        "pick": "OVER",
                        "line": line,
                        "p_hat": p_hat,
                        "odds": odds_over,
                        "book": sides["over"].get("book"),
                        "p_implied": p_imp_over,
                        "edge": (p_hat - p_imp_over) if p_imp_over is not None else None,
                        "ev": _ev_decimal(p_hat, odds_over),
                    }
                )

            if sides.get("under") and odds_under:
                p_hat = _norm_cdf((line - exp_total) / TOTAL_SIGMA)
                candidates.append(
                    {
                        "market": "TOTAL",
                        "pick": "UNDER",
                        "line": line,
                        "p_hat": p_hat,
                        "odds": odds_under,
                        "book": sides["under"].get("book"),
                        "p_implied": p_imp_under,
                        "edge": (p_hat - p_imp_under) if p_imp_under is not None else None,
                        "ev": _ev_decimal(p_hat, odds_under),
                    }
                )

        # ======================
        # SPREAD — p̂ via Normal CDF, p_implied sin vig por línea
        # ======================
        spreads = (odds.get("best") or {}).get("spreads_by_line") or {}
        for line_str, sides in spreads.items():
            line = _as_float(line_str)
            if line is None:
                continue

            home_side = sides.get("home")
            away_side = sides.get("away")

            # odds para normalizar sin vig si existen ambos lados
            odds_home_sp = float(home_side["odds"]) if home_side and home_side.get("odds") is not None else None
            odds_away_sp = float(away_side["odds"]) if away_side and away_side.get("odds") is not None else None
            p_imp_home_sp, p_imp_away_sp = _p_implied_pair(odds_home_sp, odds_away_sp)
            if p_imp_home_sp is None and odds_home_sp:
                p_imp_home_sp = _p_implied_decimal(odds_home_sp)
            if p_imp_away_sp is None and odds_away_sp:
                p_imp_away_sp = _p_implied_decimal(odds_away_sp)

            if home_side and odds_home_sp:
                # line_val YA trae el signo (ej HOME -5.5). fallback -line si viene raro.
                line_val = float(home_side.get("line", -line))
                # HOME cubre si exp_margin + line_val > 0
                p_hat = _norm_cdf((exp_margin + line_val) / MARGIN_SIGMA)
                candidates.append(
                    {
                        "market": "SPREAD",
                        "pick": "HOME",
                        "line": line_val,
                        "p_hat": p_hat,
                        "odds": odds_home_sp,
                        "book": home_side.get("book"),
                        "p_implied": p_imp_home_sp,
                        "edge": (p_hat - p_imp_home_sp) if p_imp_home_sp is not None else None,
                        "ev": _ev_decimal(p_hat, odds_home_sp),
                    }
                )

            if away_side and odds_away_sp:
                line_val = float(away_side.get("line", line))
                # AWAY cubre si line_val - exp_margin > 0
                p_hat = _norm_cdf((line_val - exp_margin) / MARGIN_SIGMA)
                candidates.append(
                    {
                        "market": "SPREAD",
                        "pick": "AWAY",
                        "line": line_val,
                        "p_hat": p_hat,
                        "odds": odds_away_sp,
                        "book": away_side.get("book"),
                        "p_implied": p_imp_away_sp,
                        "edge": (p_hat - p_imp_away_sp) if p_imp_away_sp is not None else None,
                        "ev": _ev_decimal(p_hat, odds_away_sp),
                    }
                )

        # ======================
        # Injuries gates + flags
        # ======================
        injuries_unknown = bool(context.get("injuries_unknown"))
        injuries_suspect = _injuries_suspect(context)

        home_flags = context.get("home_injury_flags") or {}
        away_flags = context.get("away_injury_flags") or {}
        has_out = bool(home_flags.get("has_out_or_doubtful") or away_flags.get("has_out_or_doubtful"))

        best_pick, decision = _pick_best(candidates)

        hh_games = home_strength.get("games")
        aa_games = away_strength.get("games")

        flags: List[str] = []
        if data_quality == "LOW":
            flags.append("DATA_LOW")
            if missing_stats:
                flags.append("MISSING_" + ",".join(missing_stats))

        if injuries_unknown:
            flags.append("INJ_UNKNOWN")
        elif injuries_suspect:
            flags.append("INJ_SUSPECT")

        if has_out:
            flags.append("HAS_OUT")

        # Mantén tu lógica principal:
        if injuries_unknown:
            flags.append("INJ_UNKNOWN")
            if decision == "BET":
                decision = "LEAN"
        elif has_out and decision == "BET":
            flags.append("INJ_OUT_OR_DOUBT")
            decision = "LEAN"

        # Guard rails:
        best_ev = best_pick.get("ev")
        if data_quality == "LOW":
            if isinstance(best_ev, (int, float)) and best_ev < 0:
                decision = "NO_PICK"
            elif decision == "BET":
                decision = "LEAN"

        if injuries_suspect and decision == "BET":
            decision = "LEAN"

        # Spreads grandes => alta varianza por backdoor/garbage time
        if best_pick.get("market") == "SPREAD":
            lv = best_pick.get("line")
            if isinstance(lv, (int, float)) and abs(lv) >= 12:
                flags.append("BIG_SPREAD")
                if decision == "BET":
                    decision = "LEAN"

        if not best_pick:
            best_pick = {
                "market": "NO_PICK",
                "pick": "NO_PICK",
                "line": None,
                "p_hat": None,
                "odds": None,
                "book": None,
                "p_implied": None,
                "edge": None,
                "ev": None,
            }

        # books_count ahora por pick (market+line)
        books_count = _books_count_for_pick(candidates, best_pick)

        match_label = f"{home} vs {away}"
        p_hat = best_pick.get("p_hat")
        odds_val = best_pick.get("odds")
        ev_val = best_pick.get("ev")
        p_implied = best_pick.get("p_implied")
        edge = best_pick.get("edge")

        stake_u = 0.0
        if decision in ("BET", "LEAN"):
            stake_u = _stake_units(p_hat)
            if decision == "LEAN":
                stake_u = min(stake_u, 0.10)

        # añade stake al pick final (útil para el JSON)
        if isinstance(best_pick, dict):
            best_pick["stake_u"] = stake_u

        tsv_lines.append(
            "\t".join(
                [
                    run_id,
                    created_at_utc,
                    kickoff,
                    home,
                    away,
                    match_label,
                    best_pick.get("market", ""),
                    str(best_pick.get("pick", "")),
                    "" if best_pick.get("line") is None else str(best_pick.get("line")),
                    "" if odds_val is None else f"{odds_val:.3f}",
                    "" if best_pick.get("book") is None else str(best_pick.get("book")),
                    str(books_count),
                    f"{exp_home:.4f}",
                    f"{exp_away:.4f}",
                    f"{exp_total:.4f}",
                    f"{exp_margin:.4f}",
                    f"{stake_u:.2f}",
                    f"{p_hat:.4f}" if isinstance(p_hat, (int, float)) else "",
                    f"{p_implied:.4f}" if isinstance(p_implied, (int, float)) else "",
                    f"{edge:.4f}" if isinstance(edge, (int, float)) else "",
                    "" if ev_val is None else f"{ev_val:.4f}",
                    "" if hh_games is None else str(hh_games),
                    "" if aa_games is None else str(aa_games),
                    decision,
                    ";".join(flags),
                    "",
                ]
            )
        )

        out.append(
            {
                "match": match,
                "model": {
                    "expected_home": exp_home,
                    "expected_away": exp_away,
                    "expected_total": exp_total,
                    "expected_margin": exp_margin,
                    "data_quality": data_quality,
                    "missing_stats": missing_stats,
                    "params": {
                        "margin_sigma": MARGIN_SIGMA,
                        "total_sigma": TOTAL_SIGMA,
                    },
                },
                "best_pick": {
                    "decision": decision,
                    "pick": best_pick,
                    "flags": flags,
                    "books_count_pick": books_count,
                },
                "candidates": candidates,
            }
        )

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_TSV).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PATH).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(OUT_TSV).write_text("\n".join(tsv_lines), encoding="utf-8")
    print(f"OK -> {OUT_PATH} (items={len(out)})")
    print(f"OK -> {OUT_TSV}")

    if os.getenv("DATABASE_URL") or os.getenv("SUPABASE_DB_URL"):
        tsv_text = Path(OUT_TSV).read_text(encoding="utf-8")
        _db_put_picks(LEAGUE, DAY, tsv_text)
        _db_put_picks_rows(LEAGUE, DAY, tsv_text)


if __name__ == "__main__":
    main()
