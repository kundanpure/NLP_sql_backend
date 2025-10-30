import os, json, time, argparse, hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import sqlglot
from sqlglot.expressions import Expression
import matplotlib.pyplot as plt
import seaborn as sns
from sqlalchemy import create_engine, text

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
REQ_TIMEOUT_S = int(os.getenv("EVAL_REQ_TIMEOUT", "180"))
DATABASE_URL = os.getenv("DATABASE_URL", "")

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

# ==================== STRUCTURAL EVALUATION ====================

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

def collect(expr: Expression, part: str):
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
        joins_list = expr.args.get("joins") or []
        join_tables = []
        for j in joins_list:
            if hasattr(j, "this"):
                table_expr = j.this
                if hasattr(table_expr, 'find_all'):
                    tables = list(table_expr.find_all(sqlglot.exp.Table))
                    for t in tables:
                        table_name = str(t.this).strip().lower()
                        if '.' not in table_name:
                            table_name = f"public.{table_name}"
                        join_tables.append(table_name)
                else:
                    table_name = str(table_expr).strip().lower()
                    if '.' not in table_name:
                        table_name = f"public.{table_name}"
                    join_tables.append(table_name)
        return sorted(set(join_tables))
    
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
        out[f"{part}_p"] = round(pr,4)
        out[f"{part}_r"] = round(rc,4)
        out[f"{part}_f1"] = round(f1,4)
    
    gc, pc = canon(gold_sql), canon(pred_sql)
    out["canonical_exact"] = 1.0 if (gc and pc and gc==pc) else 0.0
    
    gold_tables = set(collect(ge, "from"))
    pred_tables = set(collect(pe, "from"))
    out["table_match"] = 1.0 if gold_tables == pred_tables else 0.0
    
    gold_join_count = len(collect(ge, "joins"))
    pred_join_count = len(collect(pe, "joins"))
    out["join_count_match"] = 1.0 if gold_join_count == pred_join_count else 0.0
    
    logical_score = (
        out["from_f1"] * 0.25 +
        out["join_count_match"] * 0.20 +
        out["select_f1"] * 0.20 +
        out["where_f1"] * 0.15 +
        out["group_f1"] * 0.10 +
        out["order_f1"] * 0.10
    )
    out["logical_similarity"] = round(logical_score, 4)
    
    return out

# ==================== EXECUTION EVALUATION ====================

def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.reindex(sorted(df.columns), axis=1)
    df = df.astype(str).apply(lambda x: x.str.strip())
    df = df.sort_values(by=list(df.columns)).reset_index(drop=True)
    return df

def compare_results(gold_df: pd.DataFrame, pred_df: pd.DataFrame) -> Dict[str, Any]:
    same_shape = gold_df.shape == pred_df.shape
    
    if gold_df.empty and pred_df.empty:
        return {
            "execution_match": 1.0,
            "row_match": 1.0,
            "col_match": 1.0,
            "value_match": 1.0,
            "exact_match": 1.0,
            "error": None
        }
    
    if not same_shape:
        return {
            "execution_match": 0.0,
            "row_match": 0.0 if gold_df.shape[0] != pred_df.shape[0] else 1.0,
            "col_match": 0.0 if gold_df.shape[1] != pred_df.shape[1] else 1.0,
            "value_match": 0.0,
            "exact_match": 0.0,
            "error": f"Shape mismatch: gold {gold_df.shape} vs pred {pred_df.shape}"
        }
    
    try:
        gold_norm = normalize_dataframe(gold_df.copy())
        pred_norm = normalize_dataframe(pred_df.copy())
        exact = gold_norm.equals(pred_norm)
        
        if gold_norm.shape[0] > 0 and gold_norm.shape[1] > 0:
            matches = (gold_norm == pred_norm).values.flatten()
            value_match = matches.sum() / len(matches)
        else:
            value_match = 1.0
        
        return {
            "execution_match": 1.0 if exact else 0.5,
            "row_match": 1.0,
            "col_match": 1.0,
            "value_match": float(value_match),
            "exact_match": 1.0 if exact else 0.0,
            "error": None if exact else "Value mismatch"
        }
    except Exception as e:
        return {
            "execution_match": 0.0,
            "row_match": 0.0,
            "col_match": 0.0,
            "value_match": 0.0,
            "exact_match": 0.0,
            "error": f"Comparison error: {str(e)}"
        }

def execute_sql(sql: str, db_url: str) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    try:
        if db_url.startswith("postgresql://"):
            db_url = db_url.replace("postgresql://", "postgresql+psycopg://", 1)
        engine = create_engine(db_url, pool_pre_ping=True)
        with engine.connect() as conn:
            df = pd.read_sql_query(sql=text(sql), con=conn)
        return df, None
    except Exception as e:
        return None, str(e)

# ==================== EFFICIENCY METRICS ====================

def count_joins(sql: str) -> int:
    expr = parse_sql(sql)
    if not expr:
        return 0
    joins = expr.args.get("joins") or []
    return len(joins)

def count_tables(sql: str) -> int:
    expr = parse_sql(sql)
    if not expr:
        return 0
    fr = expr.args.get("from")
    if not fr:
        return 0
    tables = list(fr.find_all(sqlglot.exp.Table))
    joins = expr.args.get("joins") or []
    for j in joins:
        if hasattr(j, "this"):
            tables.append(j.this)
    return len(set(str(t) for t in tables))

def eval_efficiency(gold_sql: str, pred_sql: str) -> Dict[str, Any]:
    gold_joins = count_joins(gold_sql)
    pred_joins = count_joins(pred_sql)
    gold_tables = count_tables(gold_sql)
    pred_tables = count_tables(pred_sql)
    
    return {
        "gold_joins": gold_joins,
        "pred_joins": pred_joins,
        "gold_tables": gold_tables,
        "pred_tables": pred_tables,
        "join_overhead": pred_joins - gold_joins,
        "table_overhead": pred_tables - gold_tables,
        "efficiency_score": 1.0 - min(1.0, abs(pred_joins - gold_joins) / max(1, gold_joins + 1))
    }

# ==================== MAIN WORKER ====================

def ask_backend(nlq: str) -> Dict[str,Any]:
    r = requests.post(f"{BACKEND_URL}/process-query",
                      json={"query": nlq, "customer_id": ""},
                      timeout=REQ_TIMEOUT_S)
    if r.status_code!=200: 
        return {"status":"backend_error","error":r.text[:400]}
    data = r.json()
    return {"status":"ok","sql": (data.get("sql_query") or "").strip()}

def worker(ex, db_url):
    nlq = ex["nlq"]
    gold_sql = ex["gold_sql"]
    
    t0 = time.time()
    
    try:
        resp = ask_backend(nlq)
    except Exception as e:
        return {
            "id": ex["id"],
            "status": "backend_error",
            "error": str(e)[:300],
            "latency_s": time.time() - t0
        }
    
    latency = time.time() - t0
    
    if resp["status"] != "ok":
        return {
            "id": ex["id"],
            "status": "backend_error",
            "error": resp.get("error"),
            "latency_s": latency
        }
    
    pred_sql = resp.get("sql", "")
    
    struct_metrics = eval_struct(gold_sql, pred_sql)
    
    exec_metrics = {}
    if db_url:
        gold_df, gold_err = execute_sql(gold_sql, db_url)
        pred_df, pred_err = execute_sql(pred_sql, db_url)
        
        if gold_err:
            exec_metrics = {"execution_match": 0.0, "error": f"Gold SQL error: {gold_err}"}
        elif pred_err:
            exec_metrics = {"execution_match": 0.0, "error": f"Pred SQL error: {pred_err}"}
        else:
            exec_metrics = compare_results(gold_df, pred_df)
    
    efficiency_metrics = eval_efficiency(gold_sql, pred_sql)
    
    return {
        "id": ex["id"],
        "status": "ok",
        "latency_s": latency,
        "nlq": nlq,
        "gold_sql": gold_sql,
        "pred_sql": pred_sql,
        "structural": struct_metrics,
        "execution": exec_metrics,
        "efficiency": efficiency_metrics
    }

# ==================== VISUALIZATION ====================

def create_visualizations(results: List[Dict], output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    
    ok_results = [r for r in results if r.get("status") == "ok"]
    
    if not ok_results:
        print("No successful results to visualize")
        return
    
    data = []
    for r in ok_results:
        struct = r.get("structural", {})
        exec_m = r.get("execution", {})
        eff = r.get("efficiency", {})
        
        data.append({
            "id": r["id"],
            "from_f1": struct.get("from_f1", 0),
            "joins_f1": struct.get("joins_f1", 0),
            "select_f1": struct.get("select_f1", 0),
            "where_f1": struct.get("where_f1", 0),
            "group_f1": struct.get("group_f1", 0),
            "order_f1": struct.get("order_f1", 0),
            "exec_match": exec_m.get("execution_match", 0),
            "exact_match": exec_m.get("exact_match", 0),
            "gold_joins": eff.get("gold_joins", 0),
            "pred_joins": eff.get("pred_joins", 0),
            "gold_tables": eff.get("gold_tables", 0),
            "pred_tables": eff.get("pred_tables", 0),
            "join_overhead": eff.get("join_overhead", 0),
            "latency": r.get("latency_s", 0)
        })
    
    df = pd.DataFrame(data)
    
    sns.set_style("whitegrid")
    plt.rcParams['figure.facecolor'] = 'white'
    
    # 1. Component F1 Comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    components = ["from_f1", "joins_f1", "select_f1", "where_f1", "group_f1", "order_f1"]
    means = [df[c].mean() for c in components]
    labels = ["FROM", "JOINs", "SELECT", "WHERE", "GROUP BY", "ORDER BY"]
    
    bars = ax.bar(labels, means, color=['#2ecc71', '#e74c3c', '#3498db', '#f39c12', '#9b59b6', '#1abc9c'])
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title("Structural F1 Scores by Component", fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.axhline(y=0.8, color='red', linestyle='--', alpha=0.5, label='Target (0.8)')
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom', fontsize=10)
    
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/component_f1_scores.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Execution vs Structural Accuracy
    fig, ax = plt.subplots(figsize=(10, 6))
    
    exec_acc = df["exec_match"].mean()
    struct_avg = df[["from_f1", "joins_f1", "select_f1", "where_f1", "group_f1", "order_f1"]].mean().mean()
    exact_match = df["exact_match"].mean()
    
    metrics = ["Execution\nMatch", "Structural\nF1 (avg)", "Exact\nMatch"]
    values = [exec_acc, struct_avg, exact_match]
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    
    bars = ax.bar(metrics, values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Execution Accuracy vs Structural Similarity", fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.0)
    
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1%}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/execution_vs_structural.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Query Efficiency: Tables Used
    fig, ax = plt.subplots(figsize=(10, 6))
    
    scatter = ax.scatter(df["gold_tables"], df["pred_tables"], 
                        c=df["exec_match"], cmap='RdYlGn', 
                        s=100, alpha=0.6, edgecolors='black', linewidth=0.5)
    
    max_val = max(df["gold_tables"].max(), df["pred_tables"].max())
    ax.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, label='Perfect Match')
    
    ax.set_xlabel("Gold SQL - Number of Tables", fontsize=12)
    ax.set_ylabel("Predicted SQL - Number of Tables", fontsize=12)
    ax.set_title("Table Usage: Gold vs Predicted", fontsize=14, fontweight='bold')
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Execution Match', fontsize=10)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/table_usage_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. JOIN Overhead Analysis
    fig, ax = plt.subplots(figsize=(10, 6))
    
    scatter = ax.scatter(df["gold_joins"], df["pred_joins"],
                        c=df["join_overhead"], cmap='RdYlGn_r',
                        s=100, alpha=0.6, edgecolors='black', linewidth=0.5)
    
    max_val = max(df["gold_joins"].max(), df["pred_joins"].max())
    ax.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, label='Perfect Match')
    
    ax.set_xlabel("Gold SQL - Number of JOINs", fontsize=12)
    ax.set_ylabel("Predicted SQL - Number of JOINs", fontsize=12)
    ax.set_title("JOIN Operations: Gold vs Predicted", fontsize=14, fontweight='bold')
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('JOIN Overhead', fontsize=10)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/join_overhead_analysis.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Latency Distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.hist(df["latency"], bins=20, color='#3498db', alpha=0.7, edgecolor='black')
    ax.axvline(df["latency"].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["latency"].mean():.2f}s')
    ax.axvline(df["latency"].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {df["latency"].median():.2f}s')
    
    ax.set_xlabel("Latency (seconds)", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title("Query Latency Distribution", fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/latency_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 6. Heatmap: Correlation Matrix
    fig, ax = plt.subplots(figsize=(12, 10))
    
    corr_cols = ["from_f1", "joins_f1", "select_f1", "where_f1", "group_f1", "order_f1", 
                 "exec_match", "join_overhead", "latency"]
    corr_matrix = df[corr_cols].corr()
    
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8})
    
    ax.set_title("Metric Correlation Matrix", fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/correlation_heatmap.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nVisualizations saved to {output_dir}/")

# ==================== MAIN ====================

def load_jsonl(filepath: str) -> List[Dict]:
    items = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                if "nlq" not in item or "gold_sql" not in item:
                    continue
                if "id" not in item:
                    item["id"] = f"q{line_num:04d}"
                items.append(item)
            except json.JSONDecodeError:
                continue
    return items

def main(args):
    items = load_jsonl(args.data)
    
    if not items:
        print("ERROR: No valid test cases found")
        return
    
    print("=" * 80)
    print("NLP-TO-SQL COMPREHENSIVE EVALUATION")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  Dataset: {args.data}")
    print(f"  Test Cases: {len(items)}")
    print(f"  Concurrency: {args.concurrency} workers")
    print(f"  Rate Limit: {args.qps} queries/second")
    print(f"\nEvaluation Dimensions:")
    print(f"  [1] Structural Similarity (F1 scores per SQL component)")
    print(f"  [2] Logical Equivalence (table/join matching)")
    print(f"  [3] Execution Accuracy (result comparison)")
    print(f"  [4] Query Efficiency (JOIN/table overhead)")
    print(f"  [5] Performance (latency metrics)")
    print("\n" + "-" * 80)
    print("Processing queries...")
    print("-" * 80 + "\n")
    
    results = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [pool.submit(worker, ex, DATABASE_URL) for ex in pace(items, args.qps)]
        
        completed = 0
        for f in as_completed(futs):
            result = f.result()
            results.append(result)
            completed += 1
            
            if completed % 10 == 0 or completed == len(items):
                print(f"Progress: {completed}/{len(items)} queries completed", end="\r")
    
    print("\n\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    
    ok_results = [r for r in results if r.get("status") == "ok"]
    errors = [r for r in results if r.get("status") != "ok"]
    
    # Aggregate metrics
    struct_agg = {}
    keys = ["from_f1", "joins_f1", "select_f1", "where_f1", "group_f1", "order_f1", 
            "logical_similarity", "table_match", "join_count_match"]
    for k in keys:
        vals = [r["structural"].get(k, 0.0) for r in ok_results if "structural" in r]
        struct_agg[k] = round(sum(vals)/len(vals), 4) if vals else 0.0
    
    exec_agg = {}
    if DATABASE_URL:
        exec_keys = ["execution_match", "exact_match", "value_match"]
        for k in exec_keys:
            vals = [r["execution"].get(k, 0.0) for r in ok_results if "execution" in r]
            exec_agg[k] = round(sum(vals)/len(vals), 4) if vals else 0.0
    
    eff_agg = {}
    eff_keys = ["gold_joins", "pred_joins", "gold_tables", "pred_tables", "join_overhead", "efficiency_score"]
    for k in eff_keys:
        vals = [r["efficiency"].get(k, 0.0) for r in ok_results if "efficiency" in r]
        eff_agg[k] = round(sum(vals)/len(vals), 2) if vals else 0.0
    
    lat = [r["latency_s"] for r in ok_results]
    
    # Print results
    print(f"\n1. DATASET STATISTICS")
    print("-" * 80)
    print(f"  Total Queries:          {len(results)}")
    print(f"  Successful Evaluations: {len(ok_results)} ({len(ok_results)/len(results)*100:.1f}%)")
    print(f"  Failed Evaluations:     {len(errors)}")
    
    print(f"\n2. STRUCTURAL SIMILARITY (Component-wise F1 Scores)")
    print("-" * 80)
    print(f"  FROM Clause:            {struct_agg.get('from_f1', 0):.4f}")
    print(f"  JOIN Clause:            {struct_agg.get('joins_f1', 0):.4f}")
    print(f"  SELECT Clause:          {struct_agg.get('select_f1', 0):.4f}")
    print(f"  WHERE Clause:           {struct_agg.get('where_f1', 0):.4f}")
    print(f"  GROUP BY Clause:        {struct_agg.get('group_f1', 0):.4f}")
    print(f"  ORDER BY Clause:        {struct_agg.get('order_f1', 0):.4f}")
    
    print(f"\n3. LOGICAL EQUIVALENCE")
    print("-" * 80)
    print(f"  Table Match:            {struct_agg.get('table_match', 0):.4f} ({struct_agg.get('table_match', 0)*100:.1f}%)")
    print(f"  JOIN Count Match:       {struct_agg.get('join_count_match', 0):.4f} ({struct_agg.get('join_count_match', 0)*100:.1f}%)")
    print(f"  Logical Similarity:     {struct_agg.get('logical_similarity', 0):.4f}")
    print(f"\n  Note: JOIN Count Match measures semantic correctness, not syntax matching.")
    print(f"        High JOIN Count Match with lower JOIN F1 indicates correct logic")
    print(f"        but different syntax (e.g., INNER JOIN vs JOIN).")
    
    if DATABASE_URL and exec_agg:
        print(f"\n4. EXECUTION ACCURACY")
        print("-" * 80)
        print(f"  Result Match:           {exec_agg.get('execution_match', 0):.4f} ({exec_agg.get('execution_match', 0)*100:.1f}%)")
        print(f"  Exact Match:            {exec_agg.get('exact_match', 0):.4f} ({exec_agg.get('exact_match', 0)*100:.1f}%)")
        print(f"  Value Match:            {exec_agg.get('value_match', 0):.4f} ({exec_agg.get('value_match', 0)*100:.1f}%)")
    
    print(f"\n5. QUERY EFFICIENCY")
    print("-" * 80)
    print(f"  Average Tables (Gold):      {eff_agg.get('gold_tables', 0):.2f}")
    print(f"  Average Tables (Predicted): {eff_agg.get('pred_tables', 0):.2f}")
    print(f"  Average JOINs (Gold):       {eff_agg.get('gold_joins', 0):.2f}")
    print(f"  Average JOINs (Predicted):  {eff_agg.get('pred_joins', 0):.2f}")
    print(f"  JOIN Overhead:              {eff_agg.get('join_overhead', 0):+.2f}")
    print(f"  Table Overhead:             {eff_agg.get('table_overhead', 0):+.2f}")
    print(f"  Efficiency Score:           {eff_agg.get('efficiency_score', 0):.4f}")
    
    print(f"\n6. PERFORMANCE METRICS")
    print("-" * 80)
    if lat:
        print(f"  Average Latency:        {sum(lat)/len(lat):.3f}s")
        print(f"  Median Latency:         {sorted(lat)[len(lat)//2]:.3f}s")
        print(f"  95th Percentile (P95):  {sorted(lat)[int(len(lat)*0.95)]:.3f}s")
        print(f"  Min Latency:            {min(lat):.3f}s")
        print(f"  Max Latency:            {max(lat):.3f}s")
    
    # Overall Summary Score
    print(f"\n7. OVERALL PERFORMANCE SUMMARY")
    print("-" * 80)
    
    # Calculate weighted overall score
    structural_avg = sum([
        struct_agg.get('from_f1', 0),
        struct_agg.get('joins_f1', 0),
        struct_agg.get('select_f1', 0),
        struct_agg.get('where_f1', 0),
        struct_agg.get('group_f1', 0),
        struct_agg.get('order_f1', 0)
    ]) / 6
    
    logical_score = struct_agg.get('logical_similarity', 0)
    efficiency = eff_agg.get('efficiency_score', 0)
    
    print(f"  Structural Accuracy (Avg F1):    {structural_avg:.4f} ({structural_avg*100:.1f}%)")
    print(f"  Logical Equivalence:             {logical_score:.4f} ({logical_score*100:.1f}%)")
    print(f"  Query Efficiency:                {efficiency:.4f} ({efficiency*100:.1f}%)")
    
    if DATABASE_URL and exec_agg:
        exec_score = exec_agg.get('execution_match', 0)
        print(f"  Execution Correctness:           {exec_score:.4f} ({exec_score*100:.1f}%)")
        
        # Overall weighted score (if execution available)
        overall_score = (
            structural_avg * 0.25 +
            logical_score * 0.25 +
            exec_score * 0.35 +
            efficiency * 0.15
        )
        print(f"\n  OVERALL SYSTEM SCORE:            {overall_score:.4f} ({overall_score*100:.1f}%)")
    else:
        # Overall weighted score (without execution)
        overall_score = (
            structural_avg * 0.35 +
            logical_score * 0.40 +
            efficiency * 0.25
        )
        print(f"\n  OVERALL SYSTEM SCORE:            {overall_score:.4f} ({overall_score*100:.1f}%)")
    
    print("\n" + "=" * 80)
    
    # Save detailed results
    output = {
        "summary": {
            "total": len(results),
            "successful": len(ok_results),
            "errors": len(errors),
            "success_rate": len(ok_results)/len(results) if results else 0
        },
        "structural": struct_agg,
        "execution": exec_agg if DATABASE_URL else {},
        "efficiency": eff_agg,
        "latency": {
            "avg": round(sum(lat)/len(lat), 3) if lat else 0,
            "median": round(sorted(lat)[len(lat)//2], 3) if lat else 0,
            "p95": round(sorted(lat)[int(len(lat)*0.95)], 3) if lat else 0,
            "min": round(min(lat), 3) if lat else 0,
            "max": round(max(lat), 3) if lat else 0
        },
        "overall_score": round(overall_score, 4),
        "details": ok_results if args.keep_details else None,
        "errors": errors[:10]
    }
    
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"\nDetailed results saved to: {args.out}")
    
    # Generate visualizations
    if args.visualize:
        print(f"\nGenerating visualizations...")
        create_visualizations(ok_results, args.viz_dir)
    
    print("\nEvaluation completed successfully.")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Comprehensive NLP-to-SQL Evaluation")
    ap.add_argument("--data", required=True, help="Path to JSONL test file")
    ap.add_argument("--out", default="eval_comprehensive.json", help="Output JSON file")
    ap.add_argument("--viz-dir", default="visualizations", help="Directory for visualizations")
    ap.add_argument("--concurrency", type=int, default=4, help="Parallel workers")
    ap.add_argument("--qps", type=float, default=0.8, help="Queries per second")
    ap.add_argument("--keep-details", action="store_true", help="Keep all query details")
    ap.add_argument("--visualize", action="store_true", help="Generate visualization plots")
    args = ap.parse_args()
    main(args)