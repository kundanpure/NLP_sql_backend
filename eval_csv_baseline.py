import os, io, json, time, argparse, glob
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
REQ_TIMEOUT_S = int(os.getenv("EVAL_REQ_TIMEOUT", "180"))

def make_session():
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=0.4, status_forcelist=[429,500,502,503,504])
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    s.mount("http://", adapter); s.mount("https://", adapter)
    return s

def csv_to_df(csv_text: str) -> pd.DataFrame:
    if not csv_text or not csv_text.strip():
        return pd.DataFrame()
    return pd.read_csv(io.StringIO(csv_text), engine="python")

def load_gold_csv(gold_dir: str, qid: str) -> pd.DataFrame:
    path = os.path.join(gold_dir, f"{qid}.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path, engine="python")

def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        try:
            out[col] = pd.to_numeric(out[col]); continue
        except Exception: pass
        try:
            out[col] = pd.to_datetime(out[col], errors="coerce", utc=False, infer_datetime_format=True); continue
        except Exception: pass
    return out

def norm_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    df = _coerce_types(df)
    num = df.select_dtypes(include=[np.number]).columns
    if len(num): df[num] = df[num].round(6)
    for c in df.columns:
        if np.issubdtype(df[c].dtype, np.datetime64):
            df[c] = df[c].dt.floor("s").astype(str)
    df = df.fillna("∅")
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.reindex(sorted(df.columns), axis=1).astype(str)
    if len(df.columns):
        df = df.sort_values(by=list(df.columns)).reset_index(drop=True)
    return df

def row_f1(a: pd.DataFrame, b: pd.DataFrame) -> Tuple[float,float,float]:
    A = set(map(tuple, a.to_numpy())) if not a.empty else set()
    B = set(map(tuple, b.to_numpy())) if not b.empty else set()
    if not A and not B: return 1.0,1.0,1.0
    inter = len(A & B)
    p = inter / (len(B) or 1)
    r = inter / (len(A) or 1)
    f1 = (2*p*r/(p+r)) if (p+r)>0 else 0.0
    return p,r,f1

def cell_acc(a: pd.DataFrame, b: pd.DataFrame) -> float:
    if a.shape != b.shape or a.shape[1]==0: return 0.0 if not(a.empty and b.empty) else 1.0
    total = a.shape[0]*a.shape[1] or 1
    return float((a.values==b.values).sum())/total

def pace(items, qps: float):
    if not qps or qps <= 0:
        for it in items: yield it; return
    interval = 1.0/qps; next_t = time.monotonic()
    for it in items:
        now = time.monotonic()
        if now < next_t: time.sleep(next_t-now)
        yield it
        next_t = max(next_t+interval, time.monotonic())

def eval_one(session, ex: Dict[str,Any]) -> Dict[str,Any]:
    qid = ex["id"]; nlq = ex["nlq"]
    t0 = time.time()
    try:
        r = session.post(f"{BACKEND_URL}/process-query",
                         json={"query": nlq, "customer_id": ""},
                         timeout=REQ_TIMEOUT_S)
    except Exception as e:
        return {"id": qid, "status": "backend_error", "error": str(e)[:300], "latency_s": time.time()-t0}

    latency = time.time()-t0
    if r.status_code != 200:
        return {"id": qid, "status": "backend_error", "error": r.text[:400], "latency_s": latency}

    data = r.json()
    gen_csv = data.get("csv") or data.get("csv_result") or ""
    return {"id": qid, "status": "ok", "latency_s": latency, "gen_csv": gen_csv}

def main(args):
    # load items
    items = [json.loads(x) for x in open(args.data,"r",encoding="utf-8").read().splitlines() if x.strip()]
    session = make_session()

    results=[]
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [pool.submit(eval_one, session, ex) for ex in pace(items, args.qps)]
        for f in as_completed(futs):
            results.append(f.result())

    comparable = [r for r in results if r.get("status")=="ok"]
    m = len(comparable)
    # compute metrics vs gold CSVs
    ex_acc = 0; f1s=[]; cells=[]
    details=[]
    for r in comparable:
        qid = r["id"]
        gen_df = norm_df(csv_to_df(r.get("gen_csv","")))
        gold_df = norm_df(load_gold_csv(args.gold_dir, qid))
        exact = gen_df.equals(gold_df)
        if exact: ex_acc += 1
        p,re,f1 = row_f1(gold_df, gen_df)
        ca = cell_acc(gold_df, gen_df)
        f1s.append(f1); cells.append(ca)
        if args.keep_details:
            details.append({
                "id": qid, "exact": bool(exact), "row_f1": round(f1,4), "cell_acc": round(ca,4),
                "gen_head": gen_df.head(3).to_dict("records"),
                "gold_head": gold_df.head(3).to_dict("records"),
            })

    lat = [r["latency_s"] for r in comparable]
    report = {
        "n_total": len(results),
        "n_comparable": m,
        "n_backend_error": sum(1 for r in results if r.get("status")=="backend_error"),
        "execution_accuracy": round((ex_acc/m) if m else 0.0, 4),
        "avg_row_f1": round(sum(f1s)/len(f1s),4) if f1s else 0.0,
        "avg_cell_accuracy": round(sum(cells)/len(cells),4) if cells else 0.0,
        "latency_avg_sec": round(sum(lat)/len(lat),3) if lat else 0.0,
    }
    out = {"report": report, "details": details if args.keep_details else None}
    with open(args.out,"w",encoding="utf-8") as f: json.dump(out,f,indent=2,ensure_ascii=False)
    print(json.dumps(report, indent=2))

if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--gold-dir", required=True, help="Folder containing {id}.csv baselines")
    ap.add_argument("--out", default="eval_results_csv.json")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--qps", type=float, default=0.8)
    ap.add_argument("--keep-details", action="store_true")
    args = ap.parse_args()
    main(args)
