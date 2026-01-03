import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from nba_utils import api_get, versioned_path

LEAGUE = os.getenv("LEAGUE", "nba")
DAY = os.getenv("DAY", "").strip()
if not DAY:
    raise SystemExit("Falta DAY en .env (YYYY-MM-DD)")

FIXTURES_PATH = os.getenv("FIXTURES_PATH", versioned_path(LEAGUE, "fixtures", "fixtures", DAY))
DEFAULT_PATH = versioned_path(LEAGUE, "odds", "odds", DAY)
OUT_PATH = os.getenv("OUT_PATH_ODDS", DEFAULT_PATH)

FORCE_REFRESH = os.getenv("FORCE_REFRESH", "false").lower() == "true"
TOTAL_MIN = float(os.getenv("NBA_TOTAL_MIN", "100"))
TOTAL_MAX = float(os.getenv("NBA_TOTAL_MAX", "300"))
SPREAD_MAX = float(os.getenv("NBA_SPREAD_MAX", "40"))


def _read_fixtures(path: str) -> List[Dict[str, Any]]:
    if not Path(path).is_file():
        return []
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _best_update(cur: Dict[str, Any] | None, odds: float, book: str, extra: Dict[str, Any] | None = None):
    if cur is None or odds > cur.get("odds", 0.0):
        out = {"odds": float(odds), "book": book}
        if extra:
            out.update(extra)
        return out
    return cur


def _is_secondary_market(name: str) -> bool:
    n = (name or "").lower()
    if "quarter" in n or "half" in n or "period" in n:
        return True
    if "1st" in n or "2nd" in n or "3rd" in n or "4th" in n:
        return True
    if "q1" in n or "q2" in n or "q3" in n or "q4" in n:
        return True
    return False


def _parse_moneyline(bets: List[Dict[str, Any]], book: str) -> Dict[str, Any]:
    best = {"HOME": None, "AWAY": None}
    for bet in bets:
        name = (bet.get("name") or "").lower()
        if "money" not in name or _is_secondary_market(name):
            continue
        for v in bet.get("values") or []:
            side = (v.get("value") or "").lower()
            odd = v.get("odd")
            if odd is None:
                continue
            if side == "home":
                best["HOME"] = _best_update(best["HOME"], float(odd), book)
            elif side == "away":
                best["AWAY"] = _best_update(best["AWAY"], float(odd), book)
    return best


def _parse_totals(bets: List[Dict[str, Any]], book: str) -> Dict[str, Any]:
    totals: Dict[str, Dict[str, Any]] = {}
    for bet in bets:
        name = (bet.get("name") or "").lower()
        if "total" not in name or _is_secondary_market(name):
            continue
        for v in bet.get("values") or []:
            val = (v.get("value") or "")
            odd = v.get("odd")
            if odd is None:
                continue
            m = re.match(r"^(over|under)\s+([\d\.]+)$", val.strip(), re.IGNORECASE)
            if not m:
                continue
            side = m.group(1).lower()
            line = m.group(2)
            try:
                line_val = float(line)
            except Exception:
                continue
            if line_val < TOTAL_MIN or line_val > TOTAL_MAX:
                continue
            totals.setdefault(line, {"over": None, "under": None})
            totals[line][side] = _best_update(totals[line][side], float(odd), book)
    return totals


def _parse_spreads(bets: List[Dict[str, Any]], book: str) -> Dict[str, Any]:
    spreads: Dict[str, Dict[str, Any]] = {}
    for bet in bets:
        name = (bet.get("name") or "").lower()
        if ("spread" not in name and "handicap" not in name) or _is_secondary_market(name):
            continue
        for v in bet.get("values") or []:
            val = (v.get("value") or "")
            odd = v.get("odd")
            if odd is None:
                continue
            m = re.match(r"^(home|away)\s+([+-]?\d+(\.\d+)?)$", val.strip(), re.IGNORECASE)
            if not m:
                continue
            side = m.group(1).lower()
            line = float(m.group(2))
            if abs(line) > SPREAD_MAX:
                continue
            key = str(abs(line))
            spreads.setdefault(key, {"home": None, "away": None})
            spreads[key][side] = _best_update(
                spreads[key][side],
                float(odd),
                book,
                {"line": line},
            )
    return spreads


def _merge_lines(dst: Dict[str, Dict[str, Any]], src: Dict[str, Dict[str, Any]]) -> None:
    for line, sides in src.items():
        if line not in dst:
            dst[line] = {"home": None, "away": None, "over": None, "under": None}
        for k, v in (sides or {}).items():
            if v is None:
                continue
            dst[line][k] = v if dst[line].get(k) is None or v["odds"] > dst[line][k]["odds"] else dst[line][k]


def _merge_totals(dst: Dict[str, Dict[str, Any]], src: Dict[str, Dict[str, Any]]) -> None:
    for line, sides in src.items():
        if line not in dst:
            dst[line] = {"over": None, "under": None}
        for k in ("over", "under"):
            v = (sides or {}).get(k)
            if v is None:
                continue
            cur = dst[line].get(k)
            dst[line][k] = v if cur is None or v["odds"] > cur["odds"] else cur


def _merge_ml(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
    for k in ("HOME", "AWAY"):
        v = src.get(k)
        if v is None:
            continue
        cur = dst.get(k)
        dst[k] = v if cur is None or v["odds"] > cur["odds"] else cur


def _fetch_game_odds(game_id: int) -> Dict[str, Any] | None:
    payload, _ = api_get("odds", {"game": game_id}, cache_ttl=12 * 3600)
    items = (payload or {}).get("response") or []
    results = (payload or {}).get("results")
    if results is not None:
        print(f"[nba] odds game={game_id} results={results}")
        if results == 0:
            errors = (payload or {}).get("errors")
            params = (payload or {}).get("parameters")
            if errors or params:
                print(f"[nba] odds game={game_id} errors={errors} params={params}")
    return items[0] if items else None


def main() -> None:
    fixtures = _read_fixtures(FIXTURES_PATH)
    if not fixtures:
        Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
        Path(OUT_PATH).write_text(json.dumps([], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"OK -> {OUT_PATH} (items=0)")
        return

    out: List[Dict[str, Any]] = []
    for fx in fixtures:
        game_id = fx.get("game_id")
        if not game_id:
            continue

        data = _fetch_game_odds(int(game_id))
        if not data:
            print(f"[nba] odds game={game_id} empty_response")
            continue

        best_ml = {"HOME": None, "AWAY": None}
        best_totals: Dict[str, Dict[str, Any]] = {}
        best_spreads: Dict[str, Dict[str, Any]] = {}

        for book in data.get("bookmakers") or []:
            bname = book.get("name") or str(book.get("id") or "book")
            bets = book.get("bets") or []

            _merge_ml(best_ml, _parse_moneyline(bets, bname))
            _merge_totals(best_totals, _parse_totals(bets, bname))
            _merge_lines(best_spreads, _parse_spreads(bets, bname))

        if not any(best_ml.values()) and not best_totals and not best_spreads:
            print(f"[nba] odds game={game_id} no_markets")

        out.append(
            {
                "game_id": game_id,
                "kickoff_utc": fx.get("utc_kickoff"),
                "home": fx.get("home"),
                "away": fx.get("away"),
                "home_team_id": fx.get("home_team_id"),
                "away_team_id": fx.get("away_team_id"),
                "best": {
                    "ml": best_ml,
                    "totals_by_line": best_totals,
                    "spreads_by_line": best_spreads,
                },
            }
        )

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_PATH).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK -> {OUT_PATH} (items={len(out)})")


if __name__ == "__main__":
    main()
