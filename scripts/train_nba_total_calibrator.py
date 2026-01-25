import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

# Requiere psycopg2 o psycopg (elige el que tengas)
# pip install psycopg2-binary
import psycopg2


# =========================
# Utils: inv_norm_cdf (Acklam approx)
# =========================
def _inv_norm_cdf(p: float) -> float:
    """
    Approx inverse CDF for standard normal using Peter John Acklam's approximation.
    Good enough for calibration use.
    """
    # clamp to avoid inf
    p = min(1.0 - 1e-12, max(1e-12, float(p)))

    # Coeffs
    a = [
        -3.969683028665376e01,
        2.209460984245205e01,
        -2.759285104469687e01,
        1.383577518672690e01,
        -3.066479806614716e00,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e01,
        -1.556989798598866e01,
        6.680131188771972e00,
        -1.328068155288572e00,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ]

    plow = 0.02425
    phigh = 1 - plow

    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        return num / den

    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        num = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        return num / den

    q = p - 0.5
    r = q * q
    num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
    den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    return num / den


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        return z / (1.0 + z)


@dataclass
class TrainRow:
    pick: str
    line: float
    odds: float
    p_hat: float
    y: int  # 1=win, 0=loss


def _fetch_rows(conn, day_from: Optional[str] = None) -> List[TrainRow]:
    where = [
        "league = 'nba'",
        "market = 'TOTAL'",
        "result in ('G','P')",
        "p_hat is not null",
        "odds is not null",
        "line is not null",
        "pick in ('OVER','UNDER')",
    ]
    params: List[Any] = []
    if day_from:
        where.append("day >= %s")
        params.append(day_from)

    sql = f"""
    select pick, line::numeric, odds::numeric, p_hat::numeric, result
    from picks_rows
    where {" and ".join(where)}
    """
    out: List[TrainRow] = []
    with conn.cursor() as cur:
        cur.execute(sql, params)
        for pick, line, odds, p_hat, result in cur.fetchall():
            y = 1 if result == "G" else 0
            out.append(TrainRow(str(pick), float(line), float(odds), float(p_hat), y))
    return out


def _make_features(rows: List[TrainRow]) -> Tuple[List[List[float]], List[int]]:
    """
    Features:
      x0 = 1 (bias)
      x1 = z = inv_norm_cdf(p_hat)  (proxy de tu señal histórica)
      x2 = log_odds
      x3 = (line - 225)/10
      x4 = pick_is_over (1/0)

    Target y: win (1/0)
    """
    X: List[List[float]] = []
    y: List[int] = []
    for r in rows:
        # p_hat histórico puede venir "inflado"; igual sirve para aprender el mapeo
        z = _inv_norm_cdf(min(0.999999, max(0.000001, r.p_hat)))
        log_odds = math.log(max(1.01, r.odds))
        line_norm = (r.line - 225.0) / 10.0
        is_over = 1.0 if r.pick == "OVER" else 0.0
        X.append([1.0, z, log_odds, line_norm, is_over])
        y.append(r.y)
    return X, y


def _train_logreg(
    X: List[List[float]],
    y: List[int],
    lr: float = 0.05,
    steps: int = 6000,
    l2: float = 0.5,
) -> List[float]:
    """
    Logistic regression by batch gradient descent with L2 regularization (except bias).
    """
    n = len(X)
    d = len(X[0])
    w = [0.0] * d

    for _ in range(steps):
        grad = [0.0] * d
        for xi, yi in zip(X, y):
            z = sum(wj * xj for wj, xj in zip(w, xi))
            p = _sigmoid(z)
            err = (p - yi)
            for j in range(d):
                grad[j] += err * xi[j]

        # L2 (no bias)
        for j in range(1, d):
            grad[j] += l2 * w[j]

        # update
        for j in range(d):
            w[j] -= lr * grad[j] / n

    return w


def _eval_brier(X: List[List[float]], y: List[int], w: List[float]) -> float:
    n = len(X)
    s = 0.0
    for xi, yi in zip(X, y):
        p = _sigmoid(sum(wj * xj for wj, xj in zip(w, xi)))
        s += (p - yi) ** 2
    return s / max(1, n)


def main() -> None:
    db_url = os.getenv("DATABASE_URL") or os.getenv("SUPABASE_DB_URL")
    if not db_url:
        raise SystemExit("Falta DATABASE_URL o SUPABASE_DB_URL en env")

    # Opcional: entrenar desde una fecha (para evitar data vieja)
    day_from = os.getenv("DAY_FROM", "").strip() or None

    conn = psycopg2.connect(db_url)
    try:
        rows = _fetch_rows(conn, day_from=day_from)
    finally:
        conn.close()

    if len(rows) < 50:
        raise SystemExit(f"Muestra insuficiente para calibrar TOTAL (n={len(rows)}). Sube el rango de fechas.")

    X, y = _make_features(rows)
    w = _train_logreg(X, y, lr=float(os.getenv("LR", "0.05")), steps=int(os.getenv("STEPS", "6000")), l2=float(os.getenv("L2", "0.5")))

    brier = _eval_brier(X, y, w)

    out = {
        "name": "nba_total_cal_v1",
        "trained_at_utc": __import__("datetime").datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        "n": len(rows),
        "features": ["bias", "z_from_p_hat", "log_odds", "line_norm", "pick_is_over"],
        "weights": {
            "bias": w[0],
            "z": w[1],
            "log_odds": w[2],
            "line_norm": w[3],
            "pick_is_over": w[4],
        },
        "train_metrics": {
            "brier": brier,
        },
        "notes": "z_from_p_hat usa inv_norm(p_hat) como proxy histórico; en runtime usa z real (exp_total-line)/sigma_used.",
    }

    out_path = Path(os.getenv("OUT_CAL", "./calib/nba_total_cal_v1.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"OK -> {out_path} (n={len(rows)}, brier={brier:.6f})")
    print("weights:", out["weights"])


if __name__ == "__main__":
    main()
