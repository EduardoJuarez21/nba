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

P_MIN = float(os.getenv("P_MIN", "0.00"))
ODDS_MIN = float(os.getenv("ODDS_MIN", "1.30"))
EV_MIN = float(os.getenv("EV_MIN", "0.00"))
MARGIN_SCALE = float(os.getenv("NBA_MARGIN_SCALE", "13.0"))
TOTAL_SCALE = float(os.getenv("NBA_TOTAL_SCALE", "15.0"))


def _read_json(path: str) -> Any:
    if not Path(path).is_file():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _logistic(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _ev_decimal(p_win: float, odds: float) -> float:
    p_win = max(0.0, min(1.0, p_win))
    p_lose = 1.0 - p_win
    return p_win * (odds - 1.0) - p_lose


def _p_implied_decimal(odds: float) -> float:
    if not odds or odds <= 0:
        return 0.0
    return 1.0 / odds


def _as_float(x: Any) -> float | None:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def _expected_points(
    home: Dict[str, Any], away: Dict[str, Any]
) -> Tuple[float, float, str, List[str]]:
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
    Mantiene tu lógica:
    - BET: pasa thresholds (odds, p_hat, ev)
    - si no hay BET, NO_BET con el "mejor" candidato
    Mejora: desempate por EV (sin volverte EV-first).
    """
    if not candidates:
        return {}, "NO_PICK"

    bettable = [
        c
        for c in candidates
        if c["odds"] is not None
        and c["odds"] >= ODDS_MIN
        and c["p_hat"] >= P_MIN
        and c["ev"] >= EV_MIN
    ]
    if bettable:
        # p_hat desc, ev desc (desempate)
        return max(bettable, key=lambda x: (x["p_hat"], x.get("ev", -9999.0))), "BET"

    # NO_BET: igual, pero desempata por EV
    return max(candidates, key=lambda x: (x["p_hat"], x.get("ev", -9999.0))), "NO_BET"


def _injuries_suspect(context: Dict[str, Any]) -> bool:
    """
    Heurística segura:
    Si injuries_unknown=False pero:
      - home_injuries y away_injuries están vacíos
      - y counts (OUT/DOUBTFUL/QUESTIONABLE/PROBABLE/AVAILABLE) están en 0
    entonces probablemente NO se parseó nada (no “cero lesiones real”).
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
            return True  # si no hay counts, también es sospechoso
        return all((_as_float(v) or 0.0) == 0.0 for v in counts.values())

    hf = context.get("home_injury_flags") or {}
    af = context.get("away_injury_flags") or {}
    return _all_zero(hf) and _all_zero(af)


def main() -> None:
    ctx = _read_json(CONTEXT_PATH) or []
    if not ctx:
        Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
        Path(OUT_TSV).parent.mkdir(parents=True, exist_ok=True)
        Path(OUT_PATH).write_text(json.dumps([], ensure_ascii=False, indent=2), encoding="utf-8")
        Path(OUT_TSV).write_text(
            "run_id\tcreated_at_utc\tkickoff_utc\thome\taway\tmatch\tpick_market\tpick\tline\todds\tbook\tbooks_count\tlambda_home\tlambda_away\tp_home\tp_draw\tp_away\tp_hat\tp_implied\tedge\tev\thh_games\taa_games\tdecision\tflags\tresult\n",
            encoding="utf-8",
        )
        print(f"OK -> {OUT_PATH} (items=0)")
        print(f"OK -> {OUT_TSV}")
        return

    run_id = uuid.uuid4().hex
    created_at_utc = datetime.utcnow().isoformat() + "Z"

    out: List[Dict[str, Any]] = []
    tsv_lines = [
        "run_id\tcreated_at_utc\tkickoff_utc\thome\taway\tmatch\tpick_market\tpick\tline\todds\tbook\tbooks_count\tlambda_home\tlambda_away\tp_home\tp_draw\tp_away\tp_hat\tp_implied\tedge\tev\thh_games\taa_games\tdecision\tflags\tresult"
    ]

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

        ml = (odds.get("best") or {}).get("ml") or {}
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
                    "odds": odds_val,
                    "book": ml["HOME"].get("book"),
                    "p_implied": p_imp,
                    "edge": p_hat - p_imp,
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
                    "odds": odds_val,
                    "book": ml["AWAY"].get("book"),
                    "p_implied": p_imp,
                    "edge": p_hat - p_imp,
                    "ev": _ev_decimal(p_hat, odds_val),
                }
            )

        totals = (odds.get("best") or {}).get("totals_by_line") or {}
        for line_str, sides in totals.items():
            line = _as_float(line_str)
            if line is None:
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
                        "odds": odds_val,
                        "book": sides["over"].get("book"),
                        "p_implied": p_imp,
                        "edge": p_hat - p_imp,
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
                        "odds": odds_val,
                        "book": sides["under"].get("book"),
                        "p_implied": p_imp,
                        "edge": p_hat - p_imp,
                        "ev": _ev_decimal(p_hat, odds_val),
                    }
                )

        spreads = (odds.get("best") or {}).get("spreads_by_line") or {}
        for line_str, sides in spreads.items():
            line = _as_float(line_str)
            if line is None:
                continue

            home_side = sides.get("home")
            away_side = sides.get("away")

            if home_side:
                # line_val YA trae el signo (ej HOME -5.5)
                line_val = float(home_side.get("line", -line))
                odds_val = float(home_side["odds"])

                # ✅ FIX: HOME spread correcto con convención con signo
                # cubre si exp_margin + line_val > 0
                p_hat = _logistic((exp_margin + line_val) / MARGIN_SCALE)

                p_imp = _p_implied_decimal(odds_val)
                candidates.append(
                    {
                        "market": "SPREAD",
                        "pick": "HOME",
                        "line": line_val,
                        "p_hat": p_hat,
                        "odds": odds_val,
                        "book": home_side.get("book"),
                        "p_implied": p_imp,
                        "edge": p_hat - p_imp,
                        "ev": _ev_decimal(p_hat, odds_val),
                    }
                )

            if away_side:
                line_val = float(away_side.get("line", line))
                odds_val = float(away_side["odds"])

                # (se mantiene como estaba)
                p_hat = _logistic((line_val - exp_margin) / MARGIN_SCALE)

                p_imp = _p_implied_decimal(odds_val)
                candidates.append(
                    {
                        "market": "SPREAD",
                        "pick": "AWAY",
                        "line": line_val,
                        "p_hat": p_hat,
                        "odds": odds_val,
                        "book": away_side.get("book"),
                        "p_implied": p_imp,
                        "edge": p_hat - p_imp,
                        "ev": _ev_decimal(p_hat, odds_val),
                    }
                )

        # Injuries gates + flags
        injuries_unknown = bool(context.get("injuries_unknown"))
        injuries_suspect = _injuries_suspect(context)

        home_flags = context.get("home_injury_flags") or {}
        away_flags = context.get("away_injury_flags") or {}
        has_out = bool(home_flags.get("has_out_or_doubtful") or away_flags.get("has_out_or_doubtful"))

        best_pick, decision = _pick_best(candidates)

        # auditoría: cuántos books participaron en este juego (entre candidatos)
        books_count = len({c.get("book") for c in candidates if c.get("book")})
        hh_games = home_strength.get("games")
        aa_games = away_strength.get("games")

        flags: List[str] = []
        if data_quality == "LOW":
            flags.append("DATA_LOW")
            if missing_stats:
                # opcional: deja huella de qué faltó (corto)
                flags.append("MISSING_" + ",".join(missing_stats))

        if injuries_unknown:
            flags.append("INJ_UNKNOWN")
        elif injuries_suspect:
            flags.append("INJ_SUSPECT")

        if has_out:
            flags.append("HAS_OUT")

        # Mantén tu lógica principal:
        if injuries_unknown:
            decision = "NO_PICK"
        elif has_out and decision == "BET":
            decision = "LEAN"

        # Guard rails (sin romper flujo):
        # - Si data está LOW, no quiero BET "confiado" (degrada)
        # - Si data está LOW y EV<0, mejor NO_PICK
        best_ev = best_pick.get("ev")
        if data_quality == "LOW":
            if isinstance(best_ev, (int, float)) and best_ev < 0:
                decision = "NO_PICK"
            elif decision == "BET":
                decision = "LEAN"

        # Injuries sospechosas: degrada BET->LEAN (sin matarlo todo)
        if injuries_suspect and decision == "BET":
            decision = "LEAN"

        # Spreads grandes (alta varianza por garbage time/backdoor): degrada BET -> LEAN
        if best_pick.get("market") == "SPREAD":
            lv = best_pick.get("line")
            if isinstance(lv, (int, float)) and abs(lv) >= 12 and decision == "BET":
                decision = "LEAN"
                flags.append("BIG_SPREAD_DEGRADE")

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

        match_label = f"{home} vs {away}"
        p_hat = best_pick.get("p_hat")
        odds_val = best_pick.get("odds")
        ev_val = best_pick.get("ev")
        p_implied = best_pick.get("p_implied")
        edge = best_pick.get("edge")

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
                    "",
                    "",
                    "",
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
                },
                "best_pick": {
                    "decision": decision,
                    "pick": best_pick,
                    "flags": flags,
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
