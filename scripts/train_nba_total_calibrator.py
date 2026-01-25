import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

# Requiere psycopg2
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
    p = min(1.0 - 1e-12, max(1e-12, float(p)))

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
    z = math.exp(x)
    return z / (1.0 + z)


# =========================
# Data model
# =========================
@dataclass
class TrainRow:
    day: str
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
        "day is not null",
    ]
    params: List[Any] = []
    if day_from:
        where.append("day >= %s")
        params.append(day_from)

    # Importante: order by day para split temporal
    sql = f"""
    select day, pick, line::numeric, odds::numeric, p_hat::numeric, result
    from picks_rows
    where {" and ".join(where)}
    order by day asc
    """

    out: List[TrainRow] = []
    with conn.cursor() as cur:
        cur.execute(sql, params)
        for day, pick, line, odds, p_hat, result in cur.fetchall():
            y = 1 if str(result) == "G" else 0
            out.append(
                TrainRow(
                    day=str(day),
                    pick=str(pick),
                    line=float(line),
                    odds=float(odds),
                    p_hat=float(p_hat),
                    y=y,
                )
            )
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
        p = min(0.999999, max(0.000001, r.p_hat))
        z = _inv_norm_cdf(p)
        log_odds = math.log(max(1.01, float(r.odds)))
        line_norm = (float(r.line) - 225.0) / 10.0
        is_over = 1.0 if r.pick == "OVER" else 0.0
        X.append([1.0, z, log_odds, line_norm, is_over])
        y.append(int(r.y))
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
            s = sum(wj * xj for wj, xj in zip(w, xi))
            p = _sigmoid(s)
            err = (p - yi)
            for j in range(d):
                grad[j] += err * xi[j]

        # L2 (no bias)
        for j in range(1, d):
            grad[j] += l2 * w[j]

        # update
        inv_n = 1.0 / max(1, n)
        for j in range(d):
            w[j] -= lr * grad[j] * inv_n

    return w


def _eval_brier(X: List[List[float]], y: List[int], w: List[float]) -> float:
    n = len(X)
    s = 0.0
    for xi, yi in zip(X, y):
        p = _sigmoid(sum(wj * xj for wj, xj in zip(w, xi)))
        s += (p - yi) ** 2
    return s / max(1, n)


def _eval_logloss(X: List[List[float]], y: List[int], w: List[float]) -> float:
    eps = 1e-12
    n = len(X)
    s = 0.0
    for xi, yi in zip(X, y):
        p = _sigmoid(sum(wj * xj for wj, xj in zip(w, xi)))
        p = min(1.0 - eps, max(eps, p))
        s += -(yi * math.log(p) + (1 - yi) * math.log(1 - p))
    return s / max(1, n)


def main() -> None:
    db_url = os.getenv("DATABASE_URL") or os.getenv("SUPABASE_DB_URL")
    if not db_url:
        raise SystemExit("Falta DATABASE_URL o SUPABASE_DB_URL en env")

    # Opcional: entrenar desde una fecha (para evitar data vieja)
    day_from = os.getenv("DAY_FROM", "").strip() or None

    # Hiperparámetros
    lr = float(os.getenv("LR", "0.05"))
    steps = int(os.getenv("STEPS", "6000"))
    l2 = float(os.getenv("L2", "0.5"))

    # Split
    split = float(os.getenv("SPLIT", "0.80"))  # 80/20 por defecto

    conn = psycopg2.connect(db_url)
    try:
        rows = _fetch_rows(conn, day_from=day_from)
    finally:
        conn.close()

    if len(rows) < 80:
        raise SystemExit(f"Muestra insuficiente para calibrar TOTAL (n={len(rows)}). Sube el rango de fechas.")

    cut = int(split * len(rows))
    cut = max(50, min(cut, len(rows) - 20))  # guard rails

    train_rows = rows[:cut]
    valid_rows = rows[cut:]

    Xtr, ytr = _make_features(train_rows)
    Xva, yva = _make_features(valid_rows)

    w = _train_logreg(Xtr, ytr, lr=lr, steps=steps, l2=l2)

    brier_train = _eval_brier(Xtr, ytr, w)
    brier_valid = _eval_brier(Xva, yva, w)

    logloss_train = _eval_logloss(Xtr, ytr, w)
    logloss_valid = _eval_logloss(Xva, yva, w)

    out = {
        "name": "nba_total_cal_v1",
        "trained_at_utc": __import__("datetime").datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        "day_from": day_from,
        "split": split,
        "n_train": len(train_rows),
        "n_valid": len(valid_rows),
        "features": ["bias", "z_from_p_hat", "log_odds", "line_norm", "pick_is_over"],
        "weights": {
            "bias": w[0],
            "z": w[1],
            "log_odds": w[2],
            "line_norm": w[3],
            "pick_is_over": w[4],
        },
        "metrics": {
            "brier_train": brier_train,
            "brier_valid": brier_valid,
            "logloss_train": logloss_train,
            "logloss_valid": logloss_valid,
        },
        "train_params": {"lr": lr, "steps": steps, "l2": l2},
        "notes": (
            "z_from_p_hat usa inv_norm(p_hat) como proxy histórico. "
            "En runtime usa z real = (exp_total-line)/sigma_used."
        ),
    }

    out_path = Path(os.getenv("OUT_CAL", "./calib/nba_total_cal_v1.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"OK -> {out_path}")
    print(f"n_train={len(train_rows)} n_valid={len(valid_rows)} split={split}")
    print(f"brier_train={brier_train:.6f} brier_valid={brier_valid:.6f}")
    print(f"logloss_train={logloss_train:.6f} logloss_valid={logloss_valid:.6f}")
    print("weights:", out["weights"])


if __name__ == "__main__":
    main()
