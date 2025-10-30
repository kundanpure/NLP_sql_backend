import os, io, json, time, argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from sqlalchemy import create_engine, text

# ---------- CONFIG FROM ENV ----------
BACKEND_URL    = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
DATABASE_URL   = os.getenv("DATABASE_URL")  # postgresql+psycopg://user:pass@host:5432/db
CONCURRENCY    = int(os.getenv("EVAL_CONCURRENCY", "8"))
REQ_TIMEOUT_S  = int(os.getenv("EVAL_REQ_TIMEOUT", "180"))
EVAL_TOP_K     = os.getenv("EVAL_TOP_K")  # optional per-request top_k override

# ---------- HTTP SESSION (keep-alive + retry) ----------
def make_session():
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=0.3, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry, pool_connections=CONCURRENCY, pool_maxsize=CONCURRENCY)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    return s

# ---------- NORMALIZATION HELPERS ----------
def csv_to_df(csv_text: str) -> pd.DataFrame:
    if not csv_text or not csv_text.strip():
        return pd.DataFrame()
    # engine='python' is more forgiving for odd CSVs
    return pd.read_csv(io.StringIO(csv_text), engine="python")

def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Try to coerce obvious numerics and datetimes before normalization."""
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        # Try numeric
        try:
            out[col] = pd.to_numeric(out[col])
            continue
        except Exception:
            pass
        # Try datetime
        try:
            out[col] = pd.to_datetime(out[col], errors="raise", utc=False, infer_datetime_format=True)
            continue
        except Exception:
            pass
        # leave as-is (string/object)
    return out

def _round_numeric(df: pd.DataFrame, decimals: int = 6) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in out.select_dtypes(include=[np.number]).columns:
        out[col] = out[col].round(decimals)
    return out

def _format_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        if np.issubdtype(out[col].dtype, np.datetime64):
            # format to second precision for stable comparison
            out[col] = out[col].dt.floor("s").astype(str)
    return out

def norm_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Stable normalization:
    - Coerce numeric & datetime where possible
    - Round numerics (6dp)
    - Format datetimes to ISO seconds
    - Replace NaN with a sentinel
    - Lowercase column names, sort columns lexicographically
    - Sort rows by all columns (string-safe)
    """
    if df is None or df.empty:
        return pd.DataFrame()

    df = _coerce_types(df)
    df = _round_numeric(df, decimals=6)
    df = _format_datetimes(df)

    df = df.fillna("∅")
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.reindex(sorted(df.columns), axis=1)

    # cast all to string for stable row sorting (after numeric rounding)
    df = df.astype(str)
    df = df.sort_values(by=list(df.columns)).reset_index(drop=True)
    return df

def align_columns(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Align columns by name (case-insensitive) and return (a2, b2, same_schema)."""
    a_cols = [c.strip().lower() for c in a.columns]
    b_cols = [c.strip().lower() for c in b.columns]
    same_schema = (sorted(a_cols) == sorted(b_cols))
    common = sorted(set(a_cols).intersection(b_cols))
    return a.reindex(columns=common), b.reindex(columns=common), same_schema

# ---------- ONE EXAMPLE EVALUATION ----------
def eval_one_example(session, engine, ex, include_payload=False):
    """
    ex: {"id": "...", "nlq": "...", "gold_sql": "..."}
    returns dict with fields:
      status: ok | mismatch | backend_error | gold_sql_failed | parse_error
      ex_correct: 1/0
      latency_s: float
    """
    gid = ex.get("id")
    nlq = ex["nlq"].strip()
    gold_sql = ex["gold_sql"].strip()
    if not gold_sql.endswith(";"):
        gold_sql += ";"

    body = {"query": nlq, "customer_id": ""}
    if EVAL_TOP_K:
        try:
            body["top_k"] = int(EVAL_TOP_K)
        except Exception:
            pass

    t0 = time.time()
    try:
        r = session.post(f"{BACKEND_URL}/process-query", json=body, timeout=REQ_TIMEOUT_S)
    except Exception as e:
        return {"id": gid, "status": "backend_error", "error": str(e)[:300], "ex_correct": 0, "latency_s": time.time() - t0}

    latency = time.time() - t0

    if r.status_code != 200:
        return {"id": gid, "status": "backend_error", "error": r.text[:500], "ex_correct": 0, "latency_s": latency}

    data = r.json()
    try:
        csv_text = data.get("csv") or data.get("csv_result") or ""
        gen_df_raw = csv_to_df(csv_text)
        gen_df = norm_df(gen_df_raw)
    except Exception as e:
        return {"id": gid, "status": "parse_error", "error": f"csv parse: {str(e)[:200]}", "ex_correct": 0, "latency_s": latency}

    # Execute gold SQL directly on DB
    try:
        with engine.connect() as conn:
            gold_df_raw = pd.read_sql_query(text(gold_sql), conn)
        gold_df = norm_df(gold_df_raw)
    except Exception as e:
        return {"id": gid, "status": "gold_sql_failed", "error": str(e)[:300], "ex_correct": 0, "latency_s": latency}

    # Align and compare (order- & type-insensitive). Require same schema to count as OK.
    gen_df_al, gold_df_al, same_schema = align_columns(gen_df, gold_df)
    same_rows = gold_df_al.equals(gen_df_al)
    same = same_schema and same_rows

    out = {
        "id": gid,
        "status": "ok" if same else "mismatch",
        "ex_correct": 1 if same else 0,
        "latency_s": latency,
        "nlq": nlq if include_payload else None,
        "gold_preview": gold_df.head(3).to_dict(orient="records"),
        "gen_preview": gen_df.head(3).to_dict(orient="records"),
        "sql_query": data.get("sql_query"),
        "tables": data.get("tables"),
        "reasoning": data.get("reasoning"),
        "schema_match": same_schema,
    }
    return out

# ---------- MAIN ----------
def main(args):
    assert DATABASE_URL, "Set DATABASE_URL env var (postgresql+psycopg://user:pass@host:5432/dbname)."

    # Optional warmup to build embeddings/index so first requests are not slow
    if args.warmup:
        try:
            requests.post(f"{BACKEND_URL}/warmup", timeout=60)
        except Exception:
            pass

    # Load dataset
    items = []
    with open(args.data, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    n = len(items)
    if n == 0:
        print("No items to evaluate.")
        return

    engine = create_engine(DATABASE_URL, pool_size=CONCURRENCY, max_overflow=CONCURRENCY)
    session = make_session()

    results = []
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = [ex.submit(eval_one_example, session, engine, row, args.keep_text) for row in items]
        for fut in as_completed(futures):
            results.append(fut.result())

    t_total = time.time() - t_start

    # Aggregate metrics
    ok = sum(r.get("ex_correct", 0) for r in results if isinstance(r, dict))
    ex_acc = ok / n
    latencies = [r["latency_s"] for r in results if isinstance(r, dict) and "latency_s" in r]
    lat_avg = sum(latencies)/len(latencies) if latencies else 0.0
    lat_p95 = sorted(latencies)[max(0, int(0.95*len(latencies))-1)] if latencies else 0.0
    lat_p99 = sorted(latencies)[max(0, int(0.99*len(latencies))-1)] if latencies else 0.0

    report = {
        "n": n,
        "exec_accuracy": round(ex_acc, 4),
        "latency_avg_sec": round(lat_avg, 3),
        "latency_p95_sec": round(lat_p95, 3),
        "latency_p99_sec": round(lat_p99, 3),
        "wall_clock_sec": round(t_total, 2),
        "concurrency": args.concurrency,
        "top_k_override": (int(EVAL_TOP_K) if EVAL_TOP_K else None),
    }

    out_payload = {
        "report": report,
        "details": results if args.keep_details else None
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    import argparse, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to eval_data.jsonl")
    ap.add_argument("--out", default="eval_results.json", help="Where to store results JSON")
    ap.add_argument("--concurrency", type=int, default=int(os.getenv("EVAL_CONCURRENCY", "8")), help="Number of parallel requests")
    ap.add_argument("--keep-details", action="store_true", help="Include per-example details in output file")
    ap.add_argument("--keep-text", action="store_true", help="Include NLQ text in per-example details")
    ap.add_argument("--warmup", action="store_true", help="Call /warmup before evaluating")
    args = ap.parse_args()
    main(args)
