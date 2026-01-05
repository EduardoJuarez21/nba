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
MARGIN_SCALE = float(os.getenv("NBA_MARGIN_SCALE", "10.0"))
TOTAL_SCALE = float(os.getenv("NBA_TOTAL_SCALE", "12.0"))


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


def _expected_points(home: Dict[str, Any], away: Dict[str, Any]) -> Tuple[float, float]:
    home_pf = home.get("pf_pg") or 110.0
    home_pa = home.get("pa_pg") or 110.0
    away_pf = away.get("pf_pg") or 110.0
    away_pa = away.get("pa_pg") or 110.0
    exp_home = (home_pf + away_pa) / 2.0
    exp_away = (away_pf + home_pa) / 2.0
    return exp_home, exp_away


def _pick_best(candidates: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], str]:
    if not candidates:
        return {}, "NO_PICK"

    bettable = [
        c
        for c in candidates
        if c["odds"] is not None and c["odds"] >= ODDS_MIN and c["p_hat"] >= P_MIN and c["ev"] >= EV_MIN
    ]
    if bettable:
        return max(bettable, key=lambda x: x["p_hat"]), "BET"
    return max(candidates, key=lambda x: x["p_hat"]), "NO_BET"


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

        exp_home, exp_away = _expected_points(home_strength, away_strength)
        exp_total = exp_home + exp_away
        exp_margin = exp_home - exp_away

        candidates: List[Dict[str, Any]] = []

        ml = (odds.get("best") or {}).get("ml") or {}
        if ml.get("HOME"):
            odds_val = float(ml["HOME"]["odds"])
            p_hat = _logistic(exp_margin / MARGIN_SCALE)
            candidates.append(
                {
                    "market": "ML",
                    "pick": "HOME",
                    "line": None,
                    "p_hat": p_hat,
                    "odds": odds_val,
                    "book": ml["HOME"].get("book"),
                    "ev": _ev_decimal(p_hat, odds_val),
                }
            )
        if ml.get("AWAY"):
            odds_val = float(ml["AWAY"]["odds"])
            p_hat = _logistic(-exp_margin / MARGIN_SCALE)
            candidates.append(
                {
                    "market": "ML",
                    "pick": "AWAY",
                    "line": None,
                    "p_hat": p_hat,
                    "odds": odds_val,
                    "book": ml["AWAY"].get("book"),
                    "ev": _ev_decimal(p_hat, odds_val),
                }
            )

        totals = (odds.get("best") or {}).get("totals_by_line") or {}
        for line_str, sides in totals.items():
            try:
                line = float(line_str)
            except Exception:
                continue
            if sides.get("over"):
                odds_val = float(sides["over"]["odds"])
                p_hat = _logistic((exp_total - line) / TOTAL_SCALE)
                candidates.append(
                    {
                        "market": "TOTAL",
                        "pick": "OVER",
                        "line": line,
                        "p_hat": p_hat,
                        "odds": odds_val,
                        "book": sides["over"].get("book"),
                        "ev": _ev_decimal(p_hat, odds_val),
                    }
                )
            if sides.get("under"):
                odds_val = float(sides["under"]["odds"])
                p_hat = _logistic((line - exp_total) / TOTAL_SCALE)
                candidates.append(
                    {
                        "market": "TOTAL",
                        "pick": "UNDER",
                        "line": line,
                        "p_hat": p_hat,
                        "odds": odds_val,
                        "book": sides["under"].get("book"),
                        "ev": _ev_decimal(p_hat, odds_val),
                    }
                )

        spreads = (odds.get("best") or {}).get("spreads_by_line") or {}
        for line_str, sides in spreads.items():
            try:
                line = float(line_str)
            except Exception:
                continue
            home_side = sides.get("home")
            away_side = sides.get("away")
            if home_side:
                line_val = float(home_side.get("line", -line))
                odds_val = float(home_side["odds"])
                p_hat = _logistic((exp_margin - line_val) / MARGIN_SCALE)
                candidates.append(
                    {
                        "market": "SPREAD",
                        "pick": "HOME",
                        "line": line_val,
                        "p_hat": p_hat,
                        "odds": odds_val,
                        "book": home_side.get("book"),
                        "ev": _ev_decimal(p_hat, odds_val),
                    }
                )
            if away_side:
                line_val = float(away_side.get("line", line))
                odds_val = float(away_side["odds"])
                p_hat = _logistic((line_val - exp_margin) / MARGIN_SCALE)
                candidates.append(
                    {
                        "market": "SPREAD",
                        "pick": "AWAY",
                        "line": line_val,
                        "p_hat": p_hat,
                        "odds": odds_val,
                        "book": away_side.get("book"),
                        "ev": _ev_decimal(p_hat, odds_val),
                    }
                )

        injuries_unknown = bool(context.get("injuries_unknown"))
        home_flags = context.get("home_injury_flags") or {}
        away_flags = context.get("away_injury_flags") or {}
        has_out = bool(home_flags.get("has_out_or_doubtful") or away_flags.get("has_out_or_doubtful"))

        best_pick, decision = _pick_best(candidates)
        if injuries_unknown:
            decision = "NO_PICK"
        elif has_out and decision == "BET":
            decision = "LEAN"

        if not best_pick:
            best_pick = {
                "market": "NO_PICK",
                "pick": "NO_PICK",
                "line": None,
                "p_hat": None,
                "odds": None,
                "book": None,
                "ev": None,
            }

        match_label = f"{home} vs {away}"
        p_hat = best_pick.get("p_hat")
        odds_val = best_pick.get("odds")
        ev_val = best_pick.get("ev")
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
                    "",
                    f"{exp_home:.4f}",
                    f"{exp_away:.4f}",
                    "",
                    "",
                    "",
                    f"{p_hat:.4f}" if isinstance(p_hat, (int, float)) else "",
                    "",
                    "",
                    "" if ev_val is None else f"{ev_val:.4f}",
                    "",
                    "",
                    decision,
                    "",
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
                },
                "best_pick": {
                    "decision": decision,
                    "pick": best_pick,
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
