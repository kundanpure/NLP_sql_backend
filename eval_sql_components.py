import os, json, time, argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Iterable, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import sqlglot
from sqlglot.expressions import Expression

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
REQ_TIMEOUT_S = int(os.getenv("EVAL_REQ_TIMEOUT", "180"))

def make_session():
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=0.4, status_forcelist=[429,500,502,503,504])
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    s.mount("http://", adapter); s.mount("https://", adapter)
    return s

def pace(items, qps: float):
    if not qps or qps<=0:
        for it in items: yield it; return
    interval = 1.0/qps; nt = time.monotonic()
    for it in items:
        now = time.monotonic()
        if now < nt: time.sleep(nt-now)
        yield it
        nt = max(nt+interval, time.monotonic())

def parse_sql(sql: str) -> Optional[Expression]:
    try:
        return sqlglot.parse_one(sql, read="postgres")
    except Exception:
        return None

def canon(sql: str) -> Optional[str]:
    try:
        return sqlglot.transpile(sql, read="postgres", write="postgres")[0].strip().lower()
    except Exception:
        return None

def collect(expr: Expression, part: str) -> Iterable[str]:
    if expr is None: return []
    def norm(e): 
        try:
            return sqlglot.transpile(str(e), write="postgres", read="postgres")[0].strip().lower()
        except Exception:
            return str(e).strip().lower()
    if part=="select":
        return [norm(e.this if hasattr(e,"this") else e) for e in (expr.selects or [])]
    if part=="from":
        fr = expr.args.get("from"); 
        if not fr: return []
        return [norm(s.this) for s in fr.find_all(sqlglot.exp.Table)]
    if part=="joins":
        return [norm(j.this) for j in expr.args.get("joins") or [] if hasattr(j,"this")]
    if part=="where":
        w = expr.args.get("where")
        if not w: return []
        nodes = [w.this] if not hasattr(w.this,"flatten") else list(w.this.flatten())
        return [norm(n) for n in nodes]
    if part=="group":
        g = expr.args.get("group"); 
        return [] if not g else [norm(e) for e in g.expressions]
    if part=="order":
        o = expr.args.get("order"); 
        return [] if not o else [norm(e.this) for e in o.expressions]
    return []

def prf(gset, pset):
    g, p = set(gset), set(pset)
    if not g and not p: return 1.0,1.0,1.0
    inter = len(g & p); prec = inter/(len(p) or 1); rec = inter/(len(g) or 1)
    f1 = (2*prec*rec/(prec+rec)) if (prec+rec)>0 else 0.0
    return prec, rec, f1

def eval_struct(gold_sql: str, pred_sql: str) -> Dict[str, float]:
    ge, pe = parse_sql(gold_sql), parse_sql(pred_sql)
    if ge is None or pe is None:
        return {"parse_ok": 0.0}
    out = {"parse_ok": 1.0}
    for part in ["from","joins","select","where","group","order"]:
        gp = collect(ge, part); pp = collect(pe, part)
        pr, rc, f1 = prf(gp, pp)
        out[f"{part}_p"] = round(pr,4); out[f"{part}_r"] = round(rc,4); out[f"{part}_f1"] = round(f1,4)
    # exact canonical match
    gc, pc = canon(gold_sql), canon(pred_sql)
    out["canonical_exact"] = 1.0 if (gc and pc and gc==pc) else 0.0
    return out

def ask_backend(nlq: str) -> Dict[str,Any]:
    r = requests.post(f"{BACKEND_URL}/process-query",
                      json={"query": nlq, "customer_id": ""},
                      timeout=REQ_TIMEOUT_S)
    if r.status_code!=200: 
        return {"status":"backend_error","error":r.text[:400]}
    data = r.json()
    return {"status":"ok","sql": (data.get("sql_query") or "").strip()}

def worker(ex):
    nlq = ex["nlq"]; gold = ex["gold_sql"]
    t0=time.time()
    try:
        resp = ask_backend(nlq)
    except Exception as e:
        return {"id": ex["id"], "status":"backend_error","error":str(e)[:300]}
    lat=time.time()-t0
    if resp["status"]!="ok":
        return {"id": ex["id"], "status":"backend_error","error":resp.get("error"), "latency_s":lat}
    pred_sql = resp.get("sql","")
    metrics = eval_struct(gold, pred_sql)
    status = "ok" if metrics.get("parse_ok",0.0)==1.0 else "parse_error"
    return {"id": ex["id"], "status":status, "latency_s":lat, "metrics":metrics, "pred_sql":pred_sql, "gold_sql":gold}

def load_jsonl(filepath: str) -> List[Dict]:
    """Load JSONL with error handling"""
    items = []
    errors = []
    
    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                # Validate required fields
                if "nlq" not in item or "gold_sql" not in item:
                    errors.append(f"Line {line_num}: Missing 'nlq' or 'gold_sql' field")
                    continue
                # Add ID if missing
                if "id" not in item:
                    item["id"] = f"q{line_num:04d}"
                items.append(item)
            except json.JSONDecodeError as e:
                errors.append(f"Line {line_num}: JSON parse error - {e}")
                print(f"⚠️  Skipping line {line_num}: {line[:100]}...")
    
    if errors:
        print(f"\n⚠️  Found {len(errors)} errors while loading data:")
        for err in errors[:5]:  # Show first 5 errors
            print(f"   {err}")
        if len(errors) > 5:
            print(f"   ... and {len(errors)-5} more")
    
    print(f"✓ Loaded {len(items)} valid test cases from {filepath}\n")
    return items

def main(args):
    # Load data with error handling
    items = load_jsonl(args.data)
    
    if not items:
        print("❌ No valid test cases found. Check your JSONL file format.")
        return
    
    print(f"🚀 Starting evaluation with {args.concurrency} workers at {args.qps} QPS\n")
    
    res=[]
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs=[pool.submit(worker, ex) for ex in pace(items, args.qps)]
        
        # Progress tracking
        completed = 0
        for f in as_completed(futs):
            result = f.result()
            res.append(result)
            completed += 1
            
            # Show progress every 10 queries
            if completed % 10 == 0 or completed == len(items):
                print(f"Progress: {completed}/{len(items)} queries completed", end="\r")
    
    print(f"\n\n{'='*60}")
    print("EVALUATION RESULTS")
    print('='*60)
    
    ok=[r for r in res if r.get("status")=="ok"]
    errors=[r for r in res if r.get("status")!="ok"]
    
    # Aggregate metrics
    agg={}
    keys=["from_f1","joins_f1","select_f1","where_f1","group_f1","order_f1","canonical_exact","parse_ok"]
    for k in keys:
        vals=[r["metrics"].get(k,0.0) for r in ok if "metrics" in r]
        agg[k]= round(sum(vals)/len(vals),4) if vals else 0.0
    
    lat=[r["latency_s"] for r in ok]
    
    report={
        "n_total": len(res),
        "n_struct_ok": len(ok),
        "n_backend_error": sum(1 for r in res if r.get("status")=="backend_error"),
        "success_rate": round(len(ok)/len(res)*100, 2) if res else 0.0,
        "avg_metrics": agg,
        "latency_avg_sec": round(sum(lat)/len(lat),3) if lat else 0.0,
        "latency_p50_sec": round(sorted(lat)[len(lat)//2],3) if lat else 0.0,
        "latency_p95_sec": round(sorted(lat)[int(len(lat)*0.95)],3) if lat else 0.0,
    }
    
    # Print summary
    print(f"\n📊 Summary:")
    print(f"   Total queries: {report['n_total']}")
    print(f"   Successful: {report['n_struct_ok']} ({report['success_rate']}%)")
    print(f"   Backend errors: {report['n_backend_error']}")
    
    print(f"\n📈 Component F1 Scores:")
    print(f"   FROM:      {agg.get('from_f1', 0):.4f}")
    print(f"   JOINs:     {agg.get('joins_f1', 0):.4f}")
    print(f"   SELECT:    {agg.get('select_f1', 0):.4f}")
    print(f"   WHERE:     {agg.get('where_f1', 0):.4f}")
    print(f"   GROUP BY:  {agg.get('group_f1', 0):.4f}")
    print(f"   ORDER BY:  {agg.get('order_f1', 0):.4f}")
    print(f"   Canonical: {agg.get('canonical_exact', 0):.4f}")
    
    print(f"\n⏱️  Latency:")
    print(f"   Average: {report['latency_avg_sec']}s")
    print(f"   P50:     {report['latency_p50_sec']}s")
    print(f"   P95:     {report['latency_p95_sec']}s")
    
    # Show sample errors
    if errors:
        print(f"\n❌ Sample Errors (first 3):")
        for err in errors[:3]:
            print(f"   {err['id']}: {err.get('error', 'Unknown error')[:100]}")
    
    # Save results
    out={
        "report": report, 
        "details": ok if args.keep_details else None,
        "errors": errors if args.keep_details else [{"id": e["id"], "error": e.get("error", "")[:200]} for e in errors[:10]]
    }
    
    with open(args.out,"w",encoding="utf-8") as f: 
        json.dump(out, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Results saved to: {args.out}")
    print('='*60 + "\n")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description="Evaluate NLP-to-SQL system with structural metrics")
    ap.add_argument("--data", required=True, help="Path to JSONL file with test cases")
    ap.add_argument("--out", default="eval_results_sqlstruct.json", help="Output JSON file")
    ap.add_argument("--concurrency", type=int, default=4, help="Number of parallel workers")
    ap.add_argument("--qps", type=float, default=0.8, help="Queries per second rate limit")
    ap.add_argument("--keep-details", action="store_true", help="Keep detailed results for all queries")
    args=ap.parse_args()
    main(args)