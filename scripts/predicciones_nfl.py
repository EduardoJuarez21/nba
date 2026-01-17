import json
import math
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional, Set

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from nfl_utils import versioned_path
from src.services import _db_put_picks, _db_put_picks_rows

LEAGUE = os.getenv("LEAGUE", "nfl")
DAY = os.getenv("DAY", "").strip()
if not DAY:
    raise SystemExit("Falta DAY en .env (YYYY-MM-DD)")

CONTEXT_PATH = os.getenv("OUT_PATH_FEATURES", versioned_path(LEAGUE, "features", "ready_context", DAY))
OUT_PATH = os.getenv("OUT_PATH_PRED", versioned_path(LEAGUE, "predictions", "predictions", DAY))
OUT_TSV = os.getenv("OUT_TSV", f"./out/{LEAGUE}/picks_{DAY}.tsv")

P_MIN = float(os.getenv("P_MIN", "0.00"))
ODDS_MIN = float(os.getenv("ODDS_MIN", "1.30"))
EV_MIN = float(os.getenv("EV_MIN", "0.00"))
MARGIN_SCALE = float(os.getenv("NFL_MARGIN_SCALE", "7.0"))
TOTAL_SCALE = float(os.getenv("NFL_TOTAL_SCALE", "10.0"))

# Si quieres volver a tu comportamiento viejo de QB_issues (muy estricto), pon QB_MODE=strict_counts
QB_MODE = os.getenv("QB_MODE", "strict_status").strip().lower()
# strict_status: degrada SOLO si hay QB OUT/DOUBTFUL (recomendado)
# loose_status: degrada si hay QB OUT/DOUBTFUL/IR/PUP
# strict_counts: usa home_injury_flags['QB'] (comportamiento viejo; suele degradar todo)


def _read_json(path: str) -> Any:
    if not Path(path).is_file():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _as_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def _logistic(x: float) -> float:
    # evita overflow
    if x >= 60:
        return 1.0
    if x <= -60:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _p_implied_decimal(odds: float) -> float:
    if not odds or odds <= 0:
        return 0.0
    return 1.0 / odds


def _ev_decimal(p_win: float, odds: float) -> float:
    p_win = max(0.0, min(1.0, p_win))
    p_lose = 1.0 - p_win
    return p_win * (odds - 1.0) - p_lose


def _expected_points(home: Dict[str, Any], away: Dict[str, Any]) -> Tuple[float, float, str]:
    """
    Modelo súper ligero:
      exp_home = avg(home PF, away PA)
      exp_away = avg(away PF, home PA)

    data_quality:
      OK  = PF/PA presentes (numéricos) en ambos
      LOW = faltó algo (se cae a default)
    """
    missing = False

    home_pf = _as_float(home.get("pf_pg"))
    home_pa = _as_float(home.get("pa_pg"))
    away_pf = _as_float(away.get("pf_pg"))
    away_pa = _as_float(away.get("pa_pg"))

    if home_pf is None:
        home_pf = 21.0
        missing = True
    if home_pa is None:
        home_pa = 21.0
        missing = True
    if away_pf is None:
        away_pf = 21.0
        missing = True
    if away_pa is None:
        away_pa = 21.0
        missing = True

    exp_home = (home_pf + away_pa) / 2.0
    exp_away = (away_pf + home_pa) / 2.0
    return exp_home, exp_away, ("LOW" if missing else "OK")


def _pick_best(candidates: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], str]:
    if not candidates:
        return {}, "NO_PICK"

    bettable = [
        c
        for c in candidates
        if c["odds"] is not None and c["odds"] >= ODDS_MIN and c["p_hat"] >= P_MIN and c["ev"] >= EV_MIN
    ]
    if bettable:
        # mantiene tu lógica (p̂), pero desempata por EV (no rompe nada)
        return max(bettable, key=lambda x: (x["p_hat"], x.get("ev", -9999.0))), "BET"
    return max(candidates, key=lambda x: (x["p_hat"], x.get("ev", -9999.0))), "NO_BET"


def _count_books(best: Dict[str, Any]) -> int:
    books: Set[str] = set()

    ml = (best.get("ml") or {})
    for side in ("HOME", "AWAY"):
        b = (ml.get(side) or {}).get("book")
        if b:
            books.add(str(b))

    totals = (best.get("totals_by_line") or {})
    for _, sides in totals.items():
        for side in ("over", "under"):
            b = (sides.get(side) or {}).get("book")
            if b:
                books.add(str(b))

    spreads = (best.get("spreads_by_line") or {})
    for _, sides in spreads.items():
        for side in ("home", "away"):
            b = (sides.get(side) or {}).get("book")
            if b:
                books.add(str(b))

    return len(books)


def _qb_risk_from_injuries(inj: Any, mode: str) -> int:
    """
    inj: lista dict con position/status
    mode:
      strict_status => OUT/DOUBTFUL
      loose_status  => OUT/DOUBTFUL/IR/PUP/NFI/SUSP
    """
    if not isinstance(inj, list):
        return 0
    if mode == "loose_status":
        bad = {"OUT", "DOUBTFUL", "IR", "PUP", "NFI", "SUSP"}
    else:
        bad = {"OUT", "DOUBTFUL"}

    c = 0
    for it in inj:
        if not isinstance(it, dict):
            continue
        if str(it.get("position", "")).upper() != "QB":
            continue
        st = str(it.get("status", "")).upper()
        if st in bad:
            c += 1
    return c


def main() -> None:
    ctx = _read_json(CONTEXT_PATH) or []
    if not ctx:
        Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
        Path(OUT_TSV).parent.mkdir(parents=True, exist_ok=True)
        Path(OUT_PATH).write_text(json.dumps([], ensure_ascii=False, indent=2), encoding="utf-8")
        Path(OUT_TSV).write_text(
            "run_id\tcreated_at_utc\tkickoff_utc\thome\taway\tmatch\tmatch_id\tpick_market\tpick\tline\todds\tbook\tbooks_count\tlambda_home\tlambda_away\tp_home\tp_draw\tp_away\texp_total\texp_margin\tp_hat\tp_implied\tedge\tev\thh_games\taa_games\tdecision\tflags\tresult\n",
            encoding="utf-8",
        )
        print(f"OK -> {OUT_PATH} (items=0)")
        print(f"OK -> {OUT_TSV}")
        return

    run_id = uuid.uuid4().hex
    created_at_utc = datetime.utcnow().isoformat() + "Z"

    out: List[Dict[str, Any]] = []
    tsv_lines = [
        "run_id\tcreated_at_utc\tkickoff_utc\thome\taway\tmatch\tmatch_id\tpick_market\tpick\tline\todds\tbook\tbooks_count\tlambda_home\tlambda_away\tp_home\tp_draw\tp_away\texp_total\texp_margin\tp_hat\tp_implied\tedge\tev\thh_games\taa_games\tdecision\tflags\tresult"
    ]

    for item in ctx:
        match = item.get("match") or {}
        odds = item.get("odds") or {}
        context = item.get("context") or {}

        home = match.get("home") or ""
        away = match.get("away") or ""
        kickoff = match.get("utc_kickoff") or ""
        match_id = match.get("match_id") or match.get("id") or ""

        home_strength = context.get("home_strength") or {}
        away_strength = context.get("away_strength") or {}

        exp_home, exp_away, data_quality = _expected_points(home_strength, away_strength)
        exp_total = exp_home + exp_away
        exp_margin = exp_home - exp_away
        p_home_base = _logistic(exp_margin / MARGIN_SCALE)
        p_away_base = 1.0 - p_home_base
        p_draw_base = 0.0

        best_odds = odds.get("best") or {}
        books_count = _count_books(best_odds)

        candidates: List[Dict[str, Any]] = []

        # --- ML ---
        ml = (best_odds.get("ml") or {})
        if ml.get("HOME"):
            odds_val = float(ml["HOME"]["odds"])
            p_hat = _logistic(exp_margin / MARGIN_SCALE)
            p_imp = _p_implied_decimal(odds_val)
            candidates.append(
                {
                    "market": "ML",
                    "pick": "HOME",
                    "line": None,
                    "p_hat": p_hat,
                    "p_implied": p_imp,
                    "edge": p_hat - p_imp,
                    "odds": odds_val,
                    "book": ml["HOME"].get("book"),
                    "ev": _ev_decimal(p_hat, odds_val),
                }
            )
        if ml.get("AWAY"):
            odds_val = float(ml["AWAY"]["odds"])
            p_hat = _logistic(-exp_margin / MARGIN_SCALE)
            p_imp = _p_implied_decimal(odds_val)
            candidates.append(
                {
                    "market": "ML",
                    "pick": "AWAY",
                    "line": None,
                    "p_hat": p_hat,
                    "p_implied": p_imp,
                    "edge": p_hat - p_imp,
                    "odds": odds_val,
                    "book": ml["AWAY"].get("book"),
                    "ev": _ev_decimal(p_hat, odds_val),
                }
            )

        # --- TOTALS ---
        totals = (best_odds.get("totals_by_line") or {})
        for line_str, sides in totals.items():
            try:
                line = float(line_str)
            except Exception:
                continue
            if sides.get("over"):
                odds_val = float(sides["over"]["odds"])
                p_hat = _logistic((exp_total - line) / TOTAL_SCALE)
                p_imp = _p_implied_decimal(odds_val)
                candidates.append(
                    {
                        "market": "TOTAL",
                        "pick": "OVER",
                        "line": line,
                        "p_hat": p_hat,
                        "p_implied": p_imp,
                        "edge": p_hat - p_imp,
                        "odds": odds_val,
                        "book": sides["over"].get("book"),
                        "ev": _ev_decimal(p_hat, odds_val),
                    }
                )
            if sides.get("under"):
                odds_val = float(sides["under"]["odds"])
                p_hat = _logistic((line - exp_total) / TOTAL_SCALE)
                p_imp = _p_implied_decimal(odds_val)
                candidates.append(
                    {
                        "market": "TOTAL",
                        "pick": "UNDER",
                        "line": line,
                        "p_hat": p_hat,
                        "p_implied": p_imp,
                        "edge": p_hat - p_imp,
                        "odds": odds_val,
                        "book": sides["under"].get("book"),
                        "ev": _ev_decimal(p_hat, odds_val),
                    }
                )

        # --- SPREADS ---
        spreads = (best_odds.get("spreads_by_line") or {})
        for line_str, sides in spreads.items():
            try:
                line = float(line_str)
            except Exception:
                continue
            home_side = sides.get("home")
            away_side = sides.get("away")

            if home_side:
                line_val = float(home_side.get("line", line))
                odds_val = float(home_side["odds"])

                # ✅ FIX: HOME spread con signo correcto
                # cubrir si exp_margin + line_val > 0
                p_hat = _logistic((exp_margin + line_val) / MARGIN_SCALE)

                p_imp = _p_implied_decimal(odds_val)
                candidates.append(
                    {
                        "market": "SPREAD",
                        "pick": "HOME",
                        "line": line_val,
                        "p_hat": p_hat,
                        "p_implied": p_imp,
                        "edge": p_hat - p_imp,
                        "odds": odds_val,
                        "book": home_side.get("book"),
                        "ev": _ev_decimal(p_hat, odds_val),
                    }
                )

            if away_side:
                line_val = float(away_side.get("line", -line))
                odds_val = float(away_side["odds"])
                # se mantiene: away cover usando su propia línea (normalmente negativa cuando es favorito)
                p_hat = _logistic((line_val - exp_margin) / MARGIN_SCALE)

                p_imp = _p_implied_decimal(odds_val)
                candidates.append(
                    {
                        "market": "SPREAD",
                        "pick": "AWAY",
                        "line": line_val,
                        "p_hat": p_hat,
                        "p_implied": p_imp,
                        "edge": p_hat - p_imp,
                        "odds": odds_val,
                        "book": away_side.get("book"),
                        "ev": _ev_decimal(p_hat, odds_val),
                    }
                )

        # --- Injuries logic ---
        injuries_unknown = bool(context.get("injuries_unknown"))
        home_injuries = context.get("home_injuries") or []
        away_injuries = context.get("away_injuries") or []
        home_flags = context.get("home_injury_flags") or {}
        away_flags = context.get("away_injury_flags") or {}

        if QB_MODE == "strict_counts":
            qb_issues = int((home_flags.get("QB") or 0) + (away_flags.get("QB") or 0))
        else:
            qb_issues = _qb_risk_from_injuries(home_injuries, QB_MODE) + _qb_risk_from_injuries(away_injuries, QB_MODE)

        base_flags: List[str] = []
        if data_quality == "LOW":
            base_flags.append("DATA_LOW")
        if books_count <= 1:
            base_flags.append("LOW_BOOKS")
        if qb_issues > 0:
            base_flags.append(f"QB_RISK:{qb_issues}")
        if injuries_unknown:
            base_flags.append("INJ_UNKNOWN")

        def _empty_pick(market: str) -> Dict[str, Any]:
            return {
                "market": market,
                "pick": "NO_PICK",
                "line": None,
                "p_hat": None,
                "odds": None,
                "book": None,
                "p_implied": None,
                "edge": None,
                "ev": None,
            }

        def _adjust_decision(decision: str) -> str:
            if injuries_unknown:
                return "NO_PICK"
            if qb_issues > 0 and decision == "BET":
                return "LEAN"
            return decision

        def _is_primary(pick: Dict[str, Any]) -> bool:
            try:
                return pick.get("odds") is not None and pick.get("p_hat") is not None and float(pick["odds"]) >= 1.6
            except Exception:
                return False

        rows: List[Tuple[Dict[str, Any], str, List[str]]] = []
        best_picks: Dict[str, Any] = {}
        for market in ("ML", "SPREAD", "TOTAL"):
            market_candidates = [c for c in candidates if c.get("market") == market]
            if market_candidates:
                pick, decision = _pick_best(market_candidates)
            else:
                pick, decision = {}, "NO_PICK"
            if not pick:
                pick = _empty_pick(market)
            decision = _adjust_decision(decision)
            row_flags = list(base_flags)
            if _is_primary(pick):
                row_flags.append("PRIMARY")
            rows.append((pick, decision, row_flags))
            best_picks[market] = {"decision": decision, "pick": pick, "flags": row_flags}

        overall_pick, overall_decision = _pick_best(candidates)
        if not overall_pick:
            overall_pick = _empty_pick("NO_PICK")
        overall_decision = _adjust_decision(overall_decision)
        overall_flags = list(base_flags)
        if _is_primary(overall_pick):
            overall_flags.append("PRIMARY")

        match_label = f"{home} vs {away}"
        for row_pick, decision, row_flags in rows:
            p_hat = row_pick.get("p_hat")
            p_imp = row_pick.get("p_implied")
            edge = row_pick.get("edge")
            ev = row_pick.get("ev")

            tsv_lines.append(
                "	".join(
                    [
                        run_id,
                        created_at_utc,
                        kickoff,
                        home,
                        away,
                        match_label,
                        str(match_id),
                        row_pick.get("market", ""),
                        str(row_pick.get("pick", "")),
                        "" if row_pick.get("line") is None else str(row_pick.get("line")),
                        "" if row_pick.get("odds") is None else f'{row_pick.get("odds"):.3f}',
                        "" if row_pick.get("book") is None else str(row_pick.get("book")),
                        str(books_count),
                        f"{exp_home:.4f}",
                        f"{exp_away:.4f}",
                        f"{p_home_base:.4f}",
                        f"{p_draw_base:.4f}",
                        f"{p_away_base:.4f}",
                        f"{exp_total:.4f}",
                        f"{exp_margin:.4f}",
                        f"{p_hat:.4f}" if isinstance(p_hat, (int, float)) else "",
                        f"{p_imp:.4f}" if isinstance(p_imp, (int, float)) else "",
                        f"{edge:.4f}" if isinstance(edge, (int, float)) else "",
                        "" if ev is None else f"{ev:.4f}",
                        "",
                        "",
                        decision,
                        ";".join(row_flags),
                        "",
                    ]
                )
            )

        out.append(
            {
                "source": item,
                "match": match,
                "model": {
                    "expected_home": exp_home,
                    "expected_away": exp_away,
                    "expected_total": exp_total,
                    "expected_margin": exp_margin,
                    "data_quality": data_quality,
                },
                "best_pick": {
                    "decision": overall_decision,
                    "pick": overall_pick,
                    "flags": overall_flags,
                },
                "best_picks": best_picks,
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
