import json
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

import psycopg2

CALIBRATE_ENABLE = os.getenv("CALIBRATE_ENABLE", "false").lower() == "true"
CALIBRATE_FORCE = os.getenv("CALIBRATE_FORCE", "false").lower() == "true"
CALIBRATE_MIN_ROWS = int(os.getenv("CALIBRATE_MIN_ROWS", "150"))
CALIBRATE_SPLITS = int(os.getenv("CALIBRATE_SPLITS", "4"))
CALIBRATE_LOG = os.getenv("CALIBRATE_LOG", "false").lower() == "true"
CALIBRATE_DB_TIMEOUT = float(os.getenv("CALIBRATE_DB_TIMEOUT", "5"))
CALIBRATE_STORE_DB = os.getenv("CALIBRATE_STORE_DB", "true").lower() == "true"


def _db_url() -> Optional[str]:
    return os.getenv("DATABASE_URL") or os.getenv("SUPABASE_DB_URL")


def _serialize_ts(value: Any) -> str:
    if value is None:
        return ""
    if hasattr(value, "astimezone"):
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return str(value)


def _load_calibration_blob(path: str) -> Optional[Dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return pickle.loads(p.read_bytes())
    except Exception:
        return None


def _save_calibration_blob(path: str, blob: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pickle.dumps(blob))


def _ensure_calibration_table(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            create table if not exists calibration_models (
                id serial primary key,
                league text not null unique,
                signature jsonb not null,
                trained_at_utc text not null,
                model_blob bytea not null,
                metrics jsonb,
                created_at timestamptz default now(),
                updated_at timestamptz default now()
            )
            """
        )
        conn.commit()


def _fetch_calibration_signature(conn, league: str) -> Dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute(
            """
            select count(*), max(kickoff_utc)
            from picks_rows
            where league = %s
              and result in ('G', 'P')
              and p_hat is not null
            """,
            (league,),
        )
        row = cur.fetchone()
    count = int(row[0] or 0) if row else 0
    max_kickoff = _serialize_ts(row[1]) if row else ""
    return {"count": count, "max_kickoff_utc": max_kickoff}


def _fetch_calibration_rows(conn, league: str) -> List[Dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            select kickoff_utc, created_at_utc, market, p_hat, result
            from picks_rows
            where league = %s
              and result in ('G', 'P')
              and p_hat is not null
            order by kickoff_utc asc, created_at_utc asc
            """,
            (league,),
        )
        rows = cur.fetchall()
    items: List[Dict[str, Any]] = []
    for kickoff_utc, created_at_utc, market, p_hat, result in rows:
        items.append(
            {
                "kickoff_utc": _serialize_ts(kickoff_utc),
                "created_at_utc": _serialize_ts(created_at_utc),
                "market": (market or "").upper(),
                "p_hat": p_hat,
                "result": result or "",
            }
        )
    return items


def _db_get_calibration(conn, league: str) -> Optional[Dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            select signature, trained_at_utc, model_blob, metrics
            from calibration_models
            where league = %s
            """,
            (league,),
        )
        row = cur.fetchone()
    if not row:
        return None
    signature, trained_at_utc, model_blob, metrics = row
    if isinstance(signature, str):
        try:
            signature = json.loads(signature)
        except Exception:
            signature = {}
    if isinstance(metrics, str):
        try:
            metrics = json.loads(metrics)
        except Exception:
            metrics = {}
    try:
        models = pickle.loads(model_blob)
    except Exception:
        return None
    return {
        "signature": signature,
        "trained_at_utc": trained_at_utc,
        "models": models,
        "metrics": metrics,
    }


def _db_put_calibration(conn, league: str, signature: Dict[str, Any], models: Dict[str, Any], metrics: Dict[str, Any]) -> None:
    blob = psycopg2.Binary(pickle.dumps(models))
    trained_at_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    with conn.cursor() as cur:
        cur.execute(
            """
            insert into calibration_models (league, signature, trained_at_utc, model_blob, metrics)
            values (%s, %s, %s, %s, %s)
            on conflict (league)
            do update set
              signature = excluded.signature,
              trained_at_utc = excluded.trained_at_utc,
              model_blob = excluded.model_blob,
              metrics = excluded.metrics,
              updated_at = now()
            """,
            (league, json.dumps(signature), trained_at_utc, blob, json.dumps(metrics)),
        )
        conn.commit()


def _train_calibrators(conn, league: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    import pandas as pd
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss, brier_score_loss

    rows = _fetch_calibration_rows(conn, league)
    if not rows:
        return {}, {}

    df = pd.DataFrame(rows)
    df = df[df["result"].isin(["G", "P"]) & df["p_hat"].notna()].copy()
    if df.empty:
        return {}, {}

    df["order_ts"] = df["kickoff_utc"].where(df["kickoff_utc"] != "", df["created_at_utc"])
    df = df.sort_values("order_ts")
    df["y"] = (df["result"] == "G").astype(int)

    models: Dict[str, Any] = {}
    metrics: Dict[str, Any] = {}

    for market in ("ML", "OU", "BTTS"):
        df_m = df[df["market"] == market]
        if len(df_m) < CALIBRATE_MIN_ROWS:
            continue
        X = df_m[["p_hat"]].astype(float).values
        y = df_m["y"].values

        model = LogisticRegression(solver="lbfgs")

        n_splits = min(CALIBRATE_SPLITS, max(2, min(len(df_m) - 1, len(df_m) // 10)))
        split_scores = []
        if n_splits >= 2:
            tscv = TimeSeriesSplit(n_splits=n_splits)
            for train_idx, test_idx in tscv.split(X):
                model.fit(X[train_idx], y[train_idx])
                probs = model.predict_proba(X[test_idx])[:, 1]
                split_scores.append(
                    {
                        "log_loss": float(log_loss(y[test_idx], probs, labels=[0, 1])),
                        "brier": float(brier_score_loss(y[test_idx], probs)),
                    }
                )

        model.fit(X, y)
        models[market] = model

        if split_scores:
            avg_log_loss = sum(s["log_loss"] for s in split_scores) / len(split_scores)
            avg_brier = sum(s["brier"] for s in split_scores) / len(split_scores)
            metrics[market] = {
                "n_samples": int(len(df_m)),
                "n_splits": int(n_splits),
                "log_loss": avg_log_loss,
                "brier": avg_brier,
            }

    return models, metrics


def load_or_train_calibrators(league: str, model_path: Optional[str] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not CALIBRATE_ENABLE:
        return {}, {}

    model_path = model_path or f"./out/{league}/calibration_model.pkl"
    db_url = _db_url()
    if not db_url and not model_path:
        return {}, {}

    blob = _load_calibration_blob(model_path)
    db_blob: Optional[Dict[str, Any]] = None
    conn = None

    if db_url:
        try:
            conn = psycopg2.connect(db_url, connect_timeout=CALIBRATE_DB_TIMEOUT)
        except Exception:
            conn = None

    try:
        signature = None
        if conn:
            _ensure_calibration_table(conn)
            signature = _fetch_calibration_signature(conn, league)
            if CALIBRATE_STORE_DB:
                db_blob = _db_get_calibration(conn, league)
                if db_blob and not CALIBRATE_FORCE and db_blob.get("signature") == signature:
                    if CALIBRATE_LOG and db_blob.get("metrics"):
                        print(f"[calibration] metrics={db_blob.get('metrics')}")
                    return db_blob.get("models") or {}, db_blob.get("metrics") or {}

        if blob and not CALIBRATE_FORCE and signature and blob.get("signature") == signature:
            if CALIBRATE_LOG and blob.get("metrics"):
                print(f"[calibration] metrics={blob.get('metrics')}")
            return blob.get("models") or {}, blob.get("metrics") or {}

        if not conn:
            return (blob or {}).get("models") or {}, (blob or {}).get("metrics") or {}

        models, metrics = _train_calibrators(conn, league)
        if models:
            blob_out = {
                "signature": signature,
                "trained_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "models": models,
                "metrics": metrics,
            }
            _save_calibration_blob(model_path, blob_out)
            if CALIBRATE_STORE_DB:
                _db_put_calibration(conn, league, signature, models, metrics)
            if CALIBRATE_LOG and metrics:
                print(f"[calibration] metrics={metrics}")
            return models, metrics
    except Exception:
        if db_blob:
            return db_blob.get("models") or {}, db_blob.get("metrics") or {}
        if blob:
            return blob.get("models") or {}, blob.get("metrics") or {}
    finally:
        if conn:
            conn.close()

    return {}, {}


def maybe_calibrate_prob(
    market: str,
    p_hat: float,
    models: Dict[str, Any],
) -> Tuple[float, bool]:
    model = models.get(market)
    if model is None:
        return p_hat, False
    try:
        p = float(model.predict_proba([[float(p_hat)]])[0][1])
    except Exception:
        return p_hat, False
    return max(0.0, min(1.0, p)), True
