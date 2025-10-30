# eval_text2sql.py
import os, io, json, time, argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple, Optional, Iterable

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from sqlalchemy import create_engine, text

# -------- OPTIONAL: sqlglot for component-level metrics (safe fallback) --------
try:
    import sqlglot
    from sqlglot.expressions import Expression
    SQLGLOT_AVAILABLE = True
except Exception:
    SQLGLOT_AVAILABLE = False

# -------- ENV CONFIG (kept same keys as your previous script) --------
BACKEND_URL    = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
DATABASE_URL   = os.getenv("DATABASE_URL")  # postgresql+psycopg://user:pass@host:5432/db
CONCURRENCY    = int(os.getenv("EVAL_CONCURRENCY", "8"))
REQ_TIMEOUT_S  = int(os.getenv("EVAL_REQ_TIMEOUT", "180"))

# -------- HTTP session (keep-alive + retries) --------
def make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=0.4, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry, pool_connections=CONCURRENCY, pool_maxsize=CONCURRENCY)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    return s

# -------- Helpers: CSV → DataFrame and normalization --------
def csv_to_df(csv_text: str) -> pd.DataFrame:
    if not csv_text or not csv_text.strip():
        return pd.DataFrame()
    return pd.read_csv(io.StringIO(csv_text), engine="python")

def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        try:
            out[col] = pd.to_numeric(out[col])
            continue
        except Exception:
            pass
        try:
            out[col] = pd.to_datetime(out[col], errors="raise", utc=False, infer_datetime_format=True)
            continue
        except Exception:
            pass
    return out

def _round_numeric(df: pd.DataFrame, decimals: int = 6) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()
    num_cols = out.select_dtypes(include=[np.number]).columns
    if len(num_cols):
        out[num_cols] = out[num_cols].round(decimals)
    return out

def _format_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        if np.issubdtype(out[col].dtype, np.datetime64):
            out[col] = out[col].dt.floor("s").astype(str)
    return out

def norm_df(df: pd.DataFrame, decimals: int = 6) -> pd.DataFrame:
    """
    - Coerce numeric/datetime
    - Round numerics (6dp)
    - Floor datetimes to seconds
    - Fill NaN with sentinel
    - Lowercase & sort columns
    - Cast to string & sort rows
    """
    if df is None or df.empty:
        return pd.DataFrame()
    df = _coerce_types(df)
    df = _round_numeric(df, decimals=decimals)
    df = _format_datetimes(df)
    df = df.fillna("∅")
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.reindex(sorted(df.columns), axis=1)
    df = df.astype(str)
    if len(df.columns):
        df = df.sort_values(by=list(df.columns)).reset_index(drop=True)
    return df

def align_columns(a: pd.DataFrame, b: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, bool]:
    """
    Align by column names (lowercased). If no overlap, allow single-column positional align.
    Returns (aligned_a, aligned_b, same_schema_flag).
    """
    if a is None: a = pd.DataFrame()
    if b is None: b = pd.DataFrame()
    a_cols = [c.strip().lower() for c in a.columns]
    b_cols = [c.strip().lower() for c in b.columns]
    same_schema = (sorted(a_cols) == sorted(b_cols))
    common = sorted(set(a_cols).intersection(b_cols))
    if common:
        return a.reindex(columns=common), b.reindex(columns=common), same_schema
    if a.shape[1] == 1 and b.shape[1] == 1:
        return a, b, True
    return a.iloc[:, 0:0], b.iloc[:, 0:0], False

# -------- Metrics --------
def df_set_of_rows(df: pd.DataFrame) -> set:
    if df is None or df.empty:
        return set()
    return set(tuple(row) for row in df.to_numpy())

def table_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return a.equals(b)

def row_f1(a: pd.DataFrame, b: pd.DataFrame) -> Tuple[float, float, float]:
    A, B = df_set_of_rows(a), df_set_of_rows(b)
    if not A and not B:
        return 1.0, 1.0, 1.0
    if not A:
        return 0.0, 1.0 if not B else 0.0, 0.0
    if not B:
        return 1.0 if not A else 0.0, 0.0, 0.0
    inter = len(A & B)
    p = inter / (len(B) or 1)
    r = inter / (len(A) or 1)
    f1 = (2*p*r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1

def cell_accuracy(a: pd.DataFrame, b: pd.DataFrame) -> float:
    if a.empty and b.empty:
        return 1.0
    if a.shape != b.shape or a.shape[1] == 0:
        return 0.0
    total = a.shape[0] * a.shape[1]
    correct = (a.values == b.values).sum()
    return correct / total if total else 0.0

# -------- Optional SQL component metrics via sqlglot --------
def _expr_or_none(sql: str) -> Optional["Expression"]:
    if not SQLGLOT_AVAILABLE:
        return None
    try:
        return sqlglot.parse_one(sql, read="postgres")
    except Exception:
        return None

def _norm_sqlfrag(obj: Any) -> str:
    try:
        s = sqlglot.transpile(str(obj), write="postgres", read="postgres")[0]
        return s.strip().lower()
    except Exception:
        return str(obj).strip().lower()

def _collect(expr: "Expression", part: str) -> Iterable[str]:
    if expr is None:
        return []
    if part == "select":
        return [_norm_sqlfrag(e.this if hasattr(e, "this") else e) for e in (expr.selects or [])]
    if part == "group":
        g = expr.args.get("group")
        return [] if not g else [_norm_sqlfrag(e) for e in g.expressions]
    if part == "order":
        o = expr.args.get("order")
        return [] if not o else [_norm_sqlfrag(e.this) for e in o.expressions]
    if part == "where":
        w = expr.args.get("where")
        if not w:
            return []
        parts = [w.this] if not hasattr(w.this, "flatten") else list(w.this.flatten())
        return [_norm_sqlfrag(p) for p in parts]
    return []

def component_scores(gold_sql: str, pred_sql: str) -> Dict[str, float]:
    g = _expr_or_none(gold_sql)
    p = _expr_or_none(pred_sql)
    if g is None or p is None:
        return {}
    out = {}
    for comp in ["select", "where", "group", "order"]:
        gset, pset = set(_collect(g, comp)), set(_collect(p, comp))
        if not gset and not pset:
            prec, rec, f1 = 1.0, 1.0, 1.0
        else:
            inter = len(gset & pset)
            prec = inter / (len(pset) or 1)
            rec  = inter / (len(gset) or 1)
            f1   = (2*prec*rec/(prec+rec)) if (prec+rec) > 0 else 0.0
        out[f"{comp}_p"] = round(prec, 4)
        out[f"{comp}_r"] = round(rec, 4)
        out[f"{comp}_f1"] = round(f1, 4)
    return out

# -------- DB exec --------
def exec_sql(engine, sql: str) -> Tuple[pd.DataFrame, Optional[str]]:
    try:
        with engine.connect() as conn:
            df = pd.read_sql_query(text(sql), conn)
        return df, None
    except Exception as e:
        return pd.DataFrame(), str(e)[:400]

# -------- Compare one prediction to one gold --------
def eval_against_one_gold(gen_df_norm: pd.DataFrame,
                          gold_df_norm: pd.DataFrame,
                          gen_sql: Optional[str],
                          gold_sql: Optional[str]) -> Dict[str, Any]:
    a, b, same_schema = align_columns(gold_df_norm, gen_df_norm)
    exact = table_equal(a, b)
    p, r, f1 = row_f1(a, b)
    cell_acc = cell_accuracy(a, b)
    out = {
        "schema_match": bool(same_schema),
        "exec_match": bool(exact),
        "row_precision": round(p, 4),
        "row_recall": round(r, 4),
        "row_f1": round(f1, 4),
        "cell_accuracy": round(cell_acc, 4),
    }
    if gen_sql and gold_sql and SQLGLOT_AVAILABLE:
        out.update(component_scores(gold_sql, gen_sql))
    return out

def choose_best_gold(gen_df_norm: pd.DataFrame,
                     gold_dfs_norm: List[pd.DataFrame],
                     gen_sql: Optional[str],
                     gold_sqls: List[str]) -> Tuple[Dict[str, Any], int]:
    best = None
    best_idx = -1
    for i, gnorm in enumerate(gold_dfs_norm):
        metrics = eval_against_one_gold(gen_df_norm, gnorm, gen_sql, gold_sqls[i] if i < len(gold_sqls) else None)
        score = (
            (1.0 if metrics["exec_match"] else 0.0) * 1000
            + metrics["row_f1"] * 100
            + metrics["cell_accuracy"]
        )
        if best is None or score > best[0]:
            best = (score, metrics, i)
    return best[1], best[2]

# -------- QPS pacing to avoid hammering your backend/Gemini --------
def pace_generator(items, qps: float):
    if not qps or qps <= 0:
        for it in items:
            yield it
        return
    interval = 1.0 / qps
    next_t = time.monotonic()
    for it in items:
        now = time.monotonic()
        if now < next_t:
            time.sleep(next_t - now)
        yield it
        next_t = max(next_t + interval, time.monotonic())

# -------- One example end-to-end --------
def eval_one_example(session: requests.Session,
                     engine,
                     ex: Dict[str, Any],
                     reexec_sql: bool,
                     include_payload: bool) -> Dict[str, Any]:
    gid = ex.get("id")
    nlq = (ex.get("nlq") or "").strip()
    gold_sql_raw = ex.get("gold_sql")
    if gold_sql_raw is None:
        return {"id": gid, "status": "missing_gold", "ex_correct": 0, "latency_s": 0.0}

    gold_sqls = gold_sql_raw if isinstance(gold_sql_raw, list) else [gold_sql_raw]
    gold_sqls = [s.strip() + (";" if not s.strip().endswith(";") else "") for s in gold_sqls]

    body = {"query": nlq, "customer_id": ""}

    t0 = time.time()
    try:
        r = session.post(f"{BACKEND_URL}/process-query", json=body, timeout=REQ_TIMEOUT_S)
    except Exception as e:
        return {"id": gid, "status": "backend_error", "error": str(e)[:300], "ex_correct": 0, "latency_s": time.time() - t0}

    latency = time.time() - t0
    if r.status_code != 200:
        return {"id": gid, "status": "backend_error", "error": r.text[:500], "ex_correct": 0, "latency_s": latency}

    data = r.json()
    gen_sql_from_backend = (data.get("sql_query") or "").strip()
    csv_text = data.get("csv") or data.get("csv_result") or ""

    try:
        gen_df_raw = csv_to_df(csv_text)
    except Exception as e:
        return {"id": gid, "status": "csv_parse_error", "error": str(e)[:200], "ex_correct": 0, "latency_s": latency}

    # Optional: re-exec generated SQL on DB for clean normalization
    if reexec_sql and gen_sql_from_backend.lower().startswith("select"):
        re_df, re_err = exec_sql(engine, gen_sql_from_backend)
        if re_err is None:
            gen_df_raw = re_df

    gen_df_norm = norm_df(gen_df_raw)

    # Execute all gold SQLs
    gold_dfs_norm, gold_errors = [], []
    for gsql in gold_sqls:
        gdf, gerr = exec_sql(engine, gsql)
        if gerr:
            gold_errors.append(gerr)
            gold_dfs_norm.append(pd.DataFrame())
        else:
            gold_errors.append(None)
            gold_dfs_norm.append(norm_df(gdf))

    if all(e is not None for e in gold_errors):
        return {"id": gid, "status": "gold_sql_failed", "error": gold_errors[0], "ex_correct": 0, "latency_s": latency}

    best_metrics, best_idx = choose_best_gold(gen_df_norm, gold_dfs_norm, gen_sql_from_backend, gold_sqls)
    ex_correct = 1 if best_metrics["exec_match"] else 0
    status = "ok" if ex_correct else "mismatch"

    out = {
        "id": gid,
        "status": status,
        "ex_correct": ex_correct,
        "latency_s": round(latency, 4),
        "nlq": nlq if include_payload else None,
        "sql_query_generated": gen_sql_from_backend,
        "gold_sql_used": gold_sqls[best_idx] if best_idx >= 0 else None,
        "metrics": best_metrics,
        "tables": data.get("tables"),
        "reasoning": data.get("reasoning"),
        "gold_error_any": any(e is not None for e in gold_errors),
        "previews": {
            "gen_head": gen_df_norm.head(3).to_dict(orient="records"),
            "gold_head": gold_dfs_norm[best_idx].head(3).to_dict(orient="records") if best_idx >= 0 else [],
        } if include_payload else None
    }
    return out

# -------- Main --------
def main(args):
    assert DATABASE_URL, "Set DATABASE_URL env var (postgresql+psycopg://user:pass@host:5432/dbname)."

    if args.warmup:
        try:
            requests.post(f"{BACKEND_URL}/warmup", timeout=60)
        except Exception:
            pass

    # Load dataset (JSONL)
    items: List[Dict[str, Any]] = []
    with open(args.data, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    n = len(items)
    if n == 0:
        print("No items to evaluate.")
        return

    engine = create_engine(DATABASE_URL, pool_size=args.concurrency, max_overflow=args.concurrency)
    session = make_session()

    results: List[Dict[str, Any]] = []
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = []
        for row in pace_generator(items, args.qps):
            futures.append(pool.submit(eval_one_example, session, engine, row, args.reexec_sql, args.keep_text))
        for fut in as_completed(futures):
            results.append(fut.result())

    t_total = time.time() - t_start

    # Aggregate
    valid = [r for r in results if isinstance(r, dict) and r.get("status") not in {"missing_gold"}]
    m = len(valid) if valid else 1

    exec_acc = sum(r.get("ex_correct", 0) for r in valid) / m

    row_f1s = [r["metrics"]["row_f1"] for r in valid if "metrics" in r and "row_f1" in r["metrics"]]
    cell_accs = [r["metrics"]["cell_accuracy"] for r in valid if "metrics" in r and "cell_accuracy" in r["metrics"]]
    schema_matches = [1 if (r.get("metrics", {}).get("schema_match")) else 0 for r in valid]

    avg_row_f1 = round(sum(row_f1s)/len(row_f1s), 4) if row_f1s else 0.0
    avg_cell_acc = round(sum(cell_accs)/len(cell_accs), 4) if cell_accs else 0.0
    schema_match_rate = round(sum(schema_matches)/len(schema_matches), 4) if schema_matches else 0.0

    latencies = [r["latency_s"] for r in valid if "latency_s" in r]
    lat_avg = sum(latencies)/len(latencies) if latencies else 0.0
    lat_p95 = sorted(latencies)[max(0, int(0.95*len(latencies))-1)] if latencies else 0.0
    lat_p99 = sorted(latencies)[max(0, int(0.99*len(latencies))-1)] if latencies else 0.0

    by_status = {}
    for r in results:
        st = r.get("status", "unknown")
        by_status[st] = by_status.get(st, 0) + 1

    report = {
        "n_total": len(results),
        "n_valid": m,
        "execution_accuracy": round(exec_acc, 4),
        "avg_row_f1": avg_row_f1,
        "avg_cell_accuracy": avg_cell_acc,
        "schema_match_rate": schema_match_rate,
        "latency_avg_sec": round(lat_avg, 3),
        "latency_p95_sec": round(lat_p95, 3),
        "latency_p99_sec": round(lat_p99, 3),
        "wall_clock_sec": round(t_total, 2),
        "concurrency": args.concurrency,
        "qps": args.qps,
        "statuses": by_status,
        "uses_sqlglot": SQLGLOT_AVAILABLE,
    }

    out_payload = {
        "report": report,
        "details": results if args.keep_details else None
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to eval_data.jsonl")
    ap.add_argument("--out", default="eval_results.json", help="Where to store results JSON")
    ap.add_argument("--concurrency", type=int, default=int(os.getenv("EVAL_CONCURRENCY", "8")), help="Parallel requests")
    ap.add_argument("--qps", type=float, default=float(os.getenv("EVAL_QPS", "1.0")), help="Max requests per second produced by evaluator")
    ap.add_argument("--keep-details", action="store_true", help="Include per-example details in output file")
    ap.add_argument("--keep-text", action="store_true", help="Include NLQ text and previews in details")
    ap.add_argument("--warmup", action="store_true", help="Call /warmup before evaluating")
    ap.add_argument("--reexec-sql", action="store_true", help="Re-execute the model SQL on DB instead of trusting CSV")
    args = ap.parse_args()
    main(args)
