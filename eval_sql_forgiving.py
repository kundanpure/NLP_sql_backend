import os, re, json, time, argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Iterable, Optional, Tuple

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import sqlglot
from sqlglot import expressions as exp

BACKEND_URL   = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
REQ_TIMEOUT_S = int(os.getenv("EVAL_REQ_TIMEOUT", "180"))

# ---------------- HTTP session with retry ----------------
def make_session():
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=0.4, status_forcelist=[429,500,502,503,504])
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    s.mount("http://", adapter); s.mount("https://", adapter)
    return s

def pace(items, qps: float):
    if not qps or qps <= 0:
        for it in items: yield it
        return
    interval = 1.0 / qps
    next_t = time.monotonic()
    for it in items:
        now = time.monotonic()
        if now < next_t:
            time.sleep(next_t - now)
        yield it
        next_t = max(next_t + interval, time.monotonic())

# ---------------- NLQ intent helpers ----------------
_TOP_RE = re.compile(r"\b(top|first|highest|lowest)\b|\b(top\s*\d+|first\s*\d+)\b", re.I)
_SORT_RE = re.compile(r"\b(order|sort|alphabetical|ascending|descending|asc|desc)\b", re.I)
_LIMIT_NUM_RE = re.compile(r"\b(?:top|first)\s*(\d+)", re.I)

def nlq_requires_order(nlq: str) -> bool:
    return bool(_SORT_RE.search(nlq))

def nlq_requires_limit(nlq: str) -> Tuple[bool, Optional[int]]:
    m = _LIMIT_NUM_RE.search(nlq or "")
    if m:
        try:
            return True, int(m.group(1))
        except Exception:
            return True, None
    return bool(_TOP_RE.search(nlq)), None

# ---------------- SQL parsing / normalization ----------------
def parse_sql(sql: str) -> Optional[exp.Expression]:
    try:
        return sqlglot.parse_one(sql, read="postgres")
    except Exception:
        return None

def _strip_schema(ident: str) -> str:
    # remove schema prefix e.g., public.department -> department
    return ident.split(".")[-1]

def _id_str(e: exp.Expression) -> str:
    s = sqlglot.transpile(str(e), write="postgres", read="postgres")[0]
    s = s.strip().lower()
    # drop quotes & schema prefixes for comparisons
    s = s.replace('"', '')
    s = ".".join(_strip_schema(p) for p in s.split("."))
    return s

def _is_count_any(e: exp.Expression) -> bool:
    # COUNT(*), COUNT(1), COUNT(any_col) treated the same (unless DISTINCT)
    if isinstance(e, exp.Anonymous) and _id_str(e.name) == "count":
        args = e.expressions or []
        if e.args.get("distinct"):
            return False
        if not args:
            return True
        inner = _id_str(args[0])
        return inner in ("*", "1") or True  # treat any non-distinct arg as same
    return False

def _proj_key(e: exp.Expression) -> str:
    # Normalize projections: drop aliases, treat COUNT(*) == COUNT(col)
    if isinstance(e, exp.Alias):
        e = e.this
    if isinstance(e, exp.Anonymous) and _id_str(e.name) == "count":
        if e.args.get("distinct"):
            return f"count(distinct {_id_str(e.expressions[0])})"
        return "count(__any__)"
    return _id_str(e)

def _order_key(e: exp.Expression) -> Tuple[str, str]:
    # (expr, direction)
    if isinstance(e, exp.Ordered):
        dirn = "desc" if e.args.get("desc") else "asc"
        return (_id_str(e.this), dirn)
    return (_id_str(e), "asc")

def _pred_flatten(where_expr: Optional[exp.Expression]) -> List[str]:
    # Flatten AND trees; canonicalize commutative comparisons (a=b same as b=a)
    if not where_expr:
        return []
    def collect(expr):
        if isinstance(expr, exp.And):
            return collect(expr.left) + collect(expr.right)
        # normalize comparisons: order operands lexicographically
        if isinstance(expr, (exp.EQ, exp.GTE, exp.LTE, exp.GT, exp.LT, exp.NEQ)):
            left = _id_str(expr.left)
            right = _id_str(expr.right)
            op = expr.key
            if left > right:
                left, right = right, left
            return [f"{left} {op} {right}"]
        return [_id_str(expr)]
    # where_expr is exp.Where; the real predicate is .this
    root = where_expr.this if isinstance(where_expr, exp.Where) else where_expr
    out = collect(root)
    return sorted(set(out))

def _join_edges(expr: exp.Expression) -> List[str]:
    # Represent joins as undirected edges {table_a--table_b} (order-insensitive)
    edges = []
    frm = expr.args.get("from")
    if frm:
        # collect all referenced tables
        tables = [t for t in frm.find_all(exp.Table)]
        names = [_id_str(t) for t in tables]
        # collect join ON expressions for better matching when present
    joins = expr.args.get("joins") or []
    for j in joins:
        # left table is implicit from current from/joins chain; we only need table names as set
        t = j.this
        if isinstance(t, exp.Table):
            a = "__prev__"  # we don't know which previous table; use undirected bucket
            b = _id_str(t)
            edge = "--".join(sorted([a, b]))
            edges.append(edge)
        else:
            edges.append(_id_str(t))
    # Fallback: just use sorted unique table names (covers join order swaps)
    if not edges and frm:
        names = sorted({ _id_str(t) for t in frm.find_all(exp.Table) })
        if len(names) >= 2:
            edges = ["--".join(sorted(pair)) for i, a in enumerate(names) for b in names[i+1:]]
    return sorted(set(edges))

def extract_parts(expr: exp.Expression) -> Dict[str, Any]:
    if expr is None:
        return {}
    out: Dict[str, Any] = {}
    # SELECT (as set)
    sel = expr.selects or []
    out["select"] = sorted(set(_proj_key(s.this if hasattr(s, "this") else s) for s in sel))

    # FROM tables (as set)
    frm = expr.args.get("from")
    from_tables = []
    if frm:
        from_tables = sorted(set(_id_str(t) for t in frm.find_all(exp.Table)))
    out["from"] = from_tables

    # JOINS (edges or table names as fallback)
    out["joins"] = _join_edges(expr)

    # WHERE (flattened)
    out["where"] = _pred_flatten(expr.args.get("where"))

    # GROUP BY (as set)
    grp = expr.args.get("group")
    out["group"] = sorted(set(_id_str(g) for g in (grp.expressions if grp else [])))

    # ORDER/LIMIT (kept; may later be ignored based on NLQ)
    ords = expr.args.get("order")
    out["order"] = sorted(set(_order_key(o) for o in (ords.expressions if ords else [])))
    lim = expr.args.get("limit")
    out["limit"] = int(lim.expression.this) if (lim and isinstance(lim.expression, exp.Literal) and lim.expression.is_int) else None

    return out

# ---------------- Forgiving comparison ----------------
def f1_sets(g: Iterable, p: Iterable) -> Tuple[float, float, float]:
    gs, ps = set(g), set(p)
    if not gs and not ps:
        return 1.0, 1.0, 1.0
    inter = len(gs & ps)
    prec = inter / (len(ps) or 1)
    rec  = inter / (len(gs) or 1)
    f1   = (2*prec*rec/(prec+rec)) if (prec+rec) > 0 else 0.0
    return prec, rec, f1

def forgiving_compare(nlq: str, gold_sql: str, pred_sql: str) -> Dict[str, Any]:
    ge, pe = parse_sql(gold_sql), parse_sql(pred_sql)
    if ge is None or pe is None:
        return {"parse_ok": 0.0, "forgiving_exact": 0.0, "reason": "parse_error"}

    g = extract_parts(ge)
    p = extract_parts(pe)

    # Intent-aware relaxation: ignore ORDER/LIMIT unless asked
    consider_order = nlq_requires_order(nlq)
    consider_limit, required_n = nlq_requires_limit(nlq)

    # Clause F1s after normalization
    _, _, select_f1 = f1_sets(g["select"], p["select"])
    _, _, from_f1   = f1_sets(g["from"],   p["from"])
    _, _, joins_f1  = f1_sets(g["joins"],  p["joins"])
    _, _, where_f1  = f1_sets(g["where"],  p["where"])
    _, _, group_f1  = f1_sets(g["group"],  p["group"])

    # ORDER/LIMIT checks (optional)
    order_ok = True
    limit_ok = True
    if consider_order:
        order_ok = set(g["order"]) == set(p["order"])
    if consider_limit:
        if required_n is not None and p["limit"] is not None:
            limit_ok = (p["limit"] == required_n)
        else:
            limit_ok = (g["limit"] == p["limit"])  # fallback exact

    # Decide forgiving exact:
    # Must match core clauses; ORDER/LIMIT only if asked by NLQ.
    core_ok = (select_f1 == 1.0 and from_f1 == 1.0 and joins_f1 == 1.0 and where_f1 == 1.0 and group_f1 == 1.0)
    forgiving_exact = 1.0 if (core_ok and order_ok and limit_ok) else 0.0

    reason = None
    if forgiving_exact == 0.0:
        msgs = []
        if select_f1 < 1.0: msgs.append("SELECT mismatch")
        if from_f1   < 1.0: msgs.append("FROM mismatch")
        if joins_f1  < 1.0: msgs.append("JOIN mismatch")
        if where_f1  < 1.0: msgs.append("WHERE mismatch")
        if group_f1  < 1.0: msgs.append("GROUP BY mismatch")
        if consider_order and not order_ok: msgs.append("ORDER required but differs")
        if consider_limit and not limit_ok: msgs.append("LIMIT required but differs")
        reason = ", ".join(msgs) or "unknown"

    return {
        "parse_ok": 1.0,
        "forgiving_exact": forgiving_exact,
        "select_f1": round(select_f1,4),
        "from_f1":   round(from_f1,4),
        "joins_f1":  round(joins_f1,4),
        "where_f1":  round(where_f1,4),
        "group_f1":  round(group_f1,4),
        "order_considered": bool(consider_order),
        "limit_considered": bool(consider_limit),
        "order_match": bool(order_ok),
        "limit_match": bool(limit_ok),
        "reason": reason,
    }

# ---------------- Backend call ----------------
def ask_backend(nlq: str) -> Dict[str,Any]:
    r = requests.post(
        f"{BACKEND_URL}/process-query",
        json={"query": nlq, "customer_id": ""},
        timeout=REQ_TIMEOUT_S,
    )
    if r.status_code != 200:
        return {"status": "backend_error", "error": r.text[:400]}
    data = r.json()
    return {"status":"ok", "sql": (data.get("sql_query") or "").strip()}

def worker(ex):
    nlq, gold = ex["nlq"], ex["gold_sql"]
    t0 = time.time()
    try:
        resp = ask_backend(nlq)
    except Exception as e:
        return {"id": ex["id"], "status":"backend_error","error":str(e)[:300]}
    lat = time.time() - t0
    if resp["status"] != "ok":
        return {"id": ex["id"], "status":"backend_error","error":resp.get("error"), "latency_s":lat}
    pred = resp.get("sql","")
    metrics = forgiving_compare(nlq, gold, pred)
    status = "ok" if metrics.get("parse_ok",0.0) == 1.0 else "parse_error"
    return {"id": ex["id"], "status": status, "latency_s": lat, "metrics": metrics, "pred_sql": pred}

# ---------------- Main ----------------
def main(args):
    items = [json.loads(x) for x in open(args.data, "r", encoding="utf-8").read().splitlines() if x.strip()]
    results=[]
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [pool.submit(worker, ex) for ex in pace(items, args.qps)]
        for f in as_completed(futs):
            results.append(f.result())

    oks = [r for r in results if r.get("status")=="ok" and "metrics" in r]
    m = len(oks)
    keys = ["forgiving_exact","select_f1","from_f1","joins_f1","where_f1","group_f1"]
    avg = {}
    for k in keys:
        vals = [r["metrics"].get(k,0.0) for r in oks]
        avg[k] = round(sum(vals)/len(vals), 4) if vals else 0.0

    lat = [r["latency_s"] for r in oks]
    report = {
        "n_total": len(results),
        "n_ok": m,
        "n_backend_error": sum(1 for r in results if r.get("status")=="backend_error"),
        "avg_metrics": avg,
        "macro_sql_f1": round(sum(avg[k] for k in ["select_f1","from_f1","joins_f1","where_f1","group_f1"])/5, 4) if m else 0.0,
        "forgiving_exact_rate": avg["forgiving_exact"],
        "latency_avg_sec": round(sum(lat)/len(lat),3) if lat else 0.0,
    }

    out = {
        "report": report,
        "details": oks if args.keep_details else None
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="eval_results_forgiving.json")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--qps", type=float, default=0.8)
    ap.add_argument("--keep-details", action="store_true")
    args = ap.parse_args()
    main(args)
