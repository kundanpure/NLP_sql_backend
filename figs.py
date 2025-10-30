import json, re, os
import numpy as np
import matplotlib.pyplot as plt

DATA = os.getenv("EVAL_RESULTS", "eval_results.json")  # from eval_ex.py

with open(DATA, "r", encoding="utf-8") as f:
    payload = json.load(f)

res = payload.get("details", []) or []

def has(pattern, s):
    return re.search(pattern, s or "", re.I) is not None

def bucket(ex):
    sql = ex.get("sql_query","") or ""
    b = []
    if has(r"\bjoin\b", sql): b.append("join")
    if has(r"\bgroup by\b", sql) or has(r"\b(count|avg|sum|min|max)\s*\(", sql): b.append("aggregation")
    if has(r"\border by\b", sql) and has(r"\blimit\b", sql): b.append("top-k")
    if has(r"\bdate|time|interval\b", sql): b.append("time")
    if not b: b.append("single-table")
    return b

# --- 1) EX by bucket (grouped bar) ---
buckets = ["single-table","join","aggregation","top-k","time"]
ok = {b:0 for b in buckets}
tot = {b:0 for b in buckets}
for r in res:
    if not isinstance(r, dict): continue
    for b in bucket(r):
        tot[b]+=1
        ok[b]+= (1 if r.get("status")=="ok" else 0)

ex_vals = [ (ok[b]/tot[b] if tot[b] else 0.0) for b in buckets ]

plt.figure()
plt.bar(buckets, ex_vals)
plt.ylim(0,1)
plt.ylabel("Execution Accuracy")
plt.title("EX by Query Bucket")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("ex_by_bucket.png", dpi=200)

# --- 2) Latency CDF (end-to-end) ---
lat = sorted([r.get("latency_s",0.0) for r in res if isinstance(r,dict) and "latency_s" in r])
y = np.linspace(0,1,len(lat),endpoint=True) if lat else np.array([])
plt.figure()
if len(lat):
    plt.plot(lat, y)
plt.xlabel("End-to-end latency (sec)")
plt.ylabel("Cumulative fraction")
plt.title("Latency CDF")
plt.tight_layout()
plt.savefig("latency_cdf.png", dpi=200)

# --- 3) Valid / Wrong / Invalid stacked bar ---
valid = sum(1 for r in res if r.get("status") in ("ok","mismatch"))
correct = sum(1 for r in res if r.get("status")=="ok")
wrong = sum(1 for r in res if r.get("status")=="mismatch")
invalid = len(res) - valid

plt.figure()
plt.bar(["All"], [correct], label="Correct (EX)")
plt.bar(["All"], [wrong], bottom=[correct], label="Valid but wrong")
plt.bar(["All"], [invalid], bottom=[correct+wrong], label="Invalid")
plt.ylabel("# Examples")
plt.title("Outcome Breakdown")
plt.legend()
plt.tight_layout()
plt.savefig("outcome_breakdown.png", dpi=200)
print("Saved: ex_by_bucket.png, latency_cdf.png, outcome_breakdown.png")
