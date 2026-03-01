# -*- coding: utf-8 -*-
"""
futbol_monthly_report.py

Reporte mensual de picks por liga y mercado, consultando la base de datos.

Uso:
    python scripts/futbol_monthly_report.py --month 2026-03
    python scripts/futbol_monthly_report.py --month 2026-03 --league laliga
    python scripts/futbol_monthly_report.py --month 2026-03 --min-bets 5
"""

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

try:
    import psycopg2
    import psycopg2.extras
except ImportError:
    print("ERROR: psycopg2 no instalado. Ejecuta: pip install psycopg2-binary")
    sys.exit(1)


def get_conn():
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        print("ERROR: DATABASE_URL no definido en .env")
        sys.exit(1)
    return psycopg2.connect(db_url)


def load_picks(month: str, league_filter: str | None = None) -> list[dict]:
    """Carga picks de la BD para el mes dado (YYYY-MM), solo con resultado."""
    conn = get_conn()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            query = """
                SELECT
                    league, day, kickoff_utc, home, away,
                    pick_market, pick, line,
                    p_hat, p_implied, edge, ev, odds,
                    decision, flags, result, bet
                FROM picks_rows
                WHERE day LIKE %s
                  AND result IN ('G', 'P', 'N')
            """
            params = [f"{month}-%"]
            if league_filter:
                query += " AND league = %s"
                params.append(league_filter)
            query += " ORDER BY league, day, kickoff_utc"
            cur.execute(query, params)
            return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def calc_stats(bets: list[dict]) -> dict:
    g = sum(1 for b in bets if b.get("result") == "G")
    p = sum(1 for b in bets if b.get("result") == "P")
    n = sum(1 for b in bets if b.get("result") == "N")
    total = len(bets)

    decididos = g + p
    wr = (g / decididos * 100) if decididos > 0 else None

    p_hats = [float(b["p_hat"]) for b in bets if b.get("p_hat") is not None]
    ewr = (sum(p_hats) / len(p_hats) * 100) if p_hats else None

    roi_units = 0.0
    for b in bets:
        result = b.get("result")
        try:
            odds = float(b.get("odds") or 0)
        except (ValueError, TypeError):
            odds = 0.0
        if result == "G" and odds > 0:
            roi_units += (odds - 1.0)
        elif result == "P":
            roi_units -= 1.0

    roi_pct = (roi_units / total * 100) if total > 0 else None

    evs = []
    for b in bets:
        try:
            v = b.get("ev")
            if v is not None and str(v).strip() != "":
                evs.append(float(v))
        except (ValueError, TypeError):
            pass
    avg_ev = (sum(evs) / len(evs) * 100) if evs else None

    odds_list = []
    for b in bets:
        try:
            v = b.get("odds")
            if v is not None and str(v).strip() != "":
                odds_list.append(float(v))
        except (ValueError, TypeError):
            pass
    avg_odds = (sum(odds_list) / len(odds_list)) if odds_list else None

    calib_gap = abs(wr - ewr) if (wr is not None and ewr is not None) else None

    return {
        "total": total, "G": g, "P": p, "N": n,
        "wr": wr, "ewr": ewr, "roi": roi_pct,
        "avg_ev": avg_ev, "avg_odds": avg_odds,
        "calib_gap": calib_gap,
    }


def calib_flag(s: dict, min_decididos: int = 10) -> str:
    if s["calib_gap"] is None:
        return ""
    if (s["G"] + s["P"]) < min_decididos:
        return " (n insuf.)"
    if s["calib_gap"] > 15:
        return " ⚠⚠ DESCALIBRADO"
    if s["calib_gap"] > 8:
        return " ⚠ revisar"
    return ""


def print_report(month: str, all_bets: list[dict], min_bets: int) -> None:
    W = 82

    print(f"\n{'='*W}")
    print(f"  REPORTE MENSUAL — {month}    ({len(all_bets)} bets con resultado)")
    print(f"{'='*W}\n")

    if not all_bets:
        print("  Sin bets con resultado para este mes.\n")
        return

    # ── Por liga + mercado ──────────────────────────────────────────────────
    grouped: dict[tuple, list] = defaultdict(list)
    for b in all_bets:
        mkt = b.get("pick_market") or b.get("market") or "?"
        grouped[(b["league"], mkt)].append(b)

    hdr = (f"  {'Liga':<16} {'Mkt':<6} {'N':>4}  "
           f"{'G':>3} {'P':>3} {'N':>3}  "
           f"{'WR%':>6} {'EWR%':>6}  {'ROI%':>7}  {'avgEV%':>7}  {'avgOdds':>8}")
    print(hdr)
    print("  " + "-" * (W - 2))

    league_groups: dict[str, list] = defaultdict(list)

    for (league, mkt), group in sorted(grouped.items()):
        if len(group) < min_bets:
            continue
        s = calc_stats(group)
        wr_s   = f"{s['wr']:.1f}%"   if s["wr"]   is not None else "  n/a"
        ewr_s  = f"{s['ewr']:.1f}%"  if s["ewr"]  is not None else "  n/a"
        roi_s  = f"{s['roi']:+.1f}%" if s["roi"]  is not None else "   n/a"
        ev_s   = f"{s['avg_ev']:+.1f}%" if s["avg_ev"] is not None else "   n/a"
        odds_s = f"{s['avg_odds']:.2f}" if s["avg_odds"] is not None else "   n/a"
        warn   = calib_flag(s)
        print(f"  {league:<16} {mkt:<6} {s['total']:>4}  "
              f"{s['G']:>3} {s['P']:>3} {s['N']:>3}  "
              f"{wr_s:>6} {ewr_s:>6}  {roi_s:>7}  {ev_s:>7}  {odds_s:>8}{warn}")
        league_groups[league].extend(group)

    # ── Subtotal por liga ───────────────────────────────────────────────────
    print("  " + "-" * (W - 2))
    for league, group in sorted(league_groups.items()):
        s = calc_stats(group)
        wr_s  = f"{s['wr']:.1f}%"   if s["wr"]  is not None else "n/a"
        roi_s = f"{s['roi']:+.1f}%" if s["roi"] is not None else "n/a"
        print(f"  {league:<16} {'SUB':6} {s['total']:>4}  "
              f"{s['G']:>3} {s['P']:>3} {s['N']:>3}  "
              f"{wr_s:>6}          {roi_s:>7}")

    # ── Total global ────────────────────────────────────────────────────────
    s_all = calc_stats(all_bets)
    wr_s  = f"{s_all['wr']:.1f}%"   if s_all["wr"]  is not None else "n/a"
    ewr_s = f"{s_all['ewr']:.1f}%"  if s_all["ewr"] is not None else "n/a"
    roi_s = f"{s_all['roi']:+.1f}%" if s_all["roi"] is not None else "n/a"
    print("  " + "=" * (W - 2))
    print(f"  {'GLOBAL':<16} {'TOT':6} {s_all['total']:>4}  "
          f"{s_all['G']:>3} {s_all['P']:>3} {s_all['N']:>3}  "
          f"{wr_s:>6} {ewr_s:>6}  {roi_s:>7}")
    print()

    # ── Leyenda ─────────────────────────────────────────────────────────────
    print("  WR%=win rate real (sin push)  EWR%=win rate esperado (avg p_hat)")
    print("  ROI%=por unidad  ⚠=WR vs EWR >8pp  ⚠⚠=>15pp (descalibración)")
    print()

    # ── Detalle por pick ────────────────────────────────────────────────────
    print(f"  {'='*W}")
    print("  DETALLE POR PICK (HOME/DRAW/AWAY/OVER/UNDER/YES/NO)")
    print(f"  {'='*W}")

    grouped_pick: dict[tuple, list] = defaultdict(list)
    for b in all_bets:
        mkt = b.get("pick_market") or b.get("market") or "?"
        grouped_pick[(b["league"], mkt, b.get("pick") or "?")].append(b)

    hdr2 = (f"  {'Liga':<16} {'Mkt':<6} {'Pick':<8} {'N':>4}  "
            f"{'G':>3} {'P':>3} {'N':>3}  {'WR%':>6} {'ROI%':>7}")
    print(hdr2)
    print("  " + "-" * 62)

    for (league, mkt, pick), group in sorted(grouped_pick.items()):
        if len(group) < 3:
            continue
        s = calc_stats(group)
        wr_s  = f"{s['wr']:.1f}%"   if s["wr"]  is not None else "n/a"
        roi_s = f"{s['roi']:+.1f}%" if s["roi"] is not None else "n/a"
        warn  = calib_flag(s, min_decididos=8)
        print(f"  {league:<16} {mkt:<6} {pick:<8} {s['total']:>4}  "
              f"{s['G']:>3} {s['P']:>3} {s['N']:>3}  "
              f"{wr_s:>6} {roi_s:>7}{warn}")

    print()

    # ── Alerta de calibración ───────────────────────────────────────────────
    alertas = []
    for (league, mkt), group in grouped.items():
        s = calc_stats(group)
        if s["calib_gap"] is not None and s["calib_gap"] > 8 and (s["G"] + s["P"]) >= 10:
            alertas.append((league, mkt, s))

    if alertas:
        print(f"  {'='*W}")
        print("  ⚠  MERCADOS CON POSIBLE DESCALIBRACIÓN (revisar umbrales al cierre de mes)")
        print(f"  {'='*W}")
        for league, mkt, s in sorted(alertas, key=lambda x: -x[2]["calib_gap"]):
            print(f"    {league} / {mkt}: "
                  f"WR={s['wr']:.1f}% vs EWR={s['ewr']:.1f}% "
                  f"(gap={s['calib_gap']:.1f}pp, N={s['total']}, ROI={s['roi']:+.1f}%)")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Reporte mensual de picks de fútbol")
    parser.add_argument("--month",    required=True,      help="Mes (YYYY-MM)")
    parser.add_argument("--league",   default=None,        help="Filtrar por liga")
    parser.add_argument("--min-bets", type=int, default=3, help="Mínimo bets por fila (default: 3)")
    args = parser.parse_args()

    print(f"  Consultando BD para {args.month}" +
          (f" / {args.league}" if args.league else "") + "...")
    bets = load_picks(args.month, args.league)
    print_report(args.month, bets, args.min_bets)


if __name__ == "__main__":
    main()
