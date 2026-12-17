from pathlib import Path
import hashlib
import warnings
import numpy as np
import pandas as pd
from config import DATA_DIR, RESULTS_DIR, CHUNK_SIZE, CORRELATION_THRESHOLD

warnings.filterwarnings("ignore")
SUPPORTED = {".csv", ".txt", ".parquet", ".xlsx", ".xls"}

def human_size(n):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024 or unit == "TB":
            return f"{n:.2f} {unit}"
        n /= 1024

def label_candidates(cols):
    keys = {"label","class","target","attack","category","type","y"}
    out = []
    for c in cols:
        n = str(c).strip().lower().replace(" ","_").replace("-","_")
        if n in keys or any(n.startswith(k+"_") or n.endswith("_"+k) for k in keys):
            out.append(c)
    return list(dict.fromkeys(out))

def file_hash(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def inspect_csv(p):
    header = pd.read_csv(p, nrows=0)
    cols = list(header.columns)
    labels = label_candidates(cols)
    total = 0
    missing = pd.Series(0, index=cols, dtype="int64")
    label_counts = {c:{} for c in labels}
    duplicate_hashes = set()
    duplicates = 0
    numeric_sum, numeric_count, numeric_min, numeric_max = {}, {}, {}, {}
    constant_sets = {c:set() for c in cols}

    for chunk in pd.read_csv(p, chunksize=CHUNK_SIZE, low_memory=False):
        total += len(chunk)
        missing += chunk.isna().sum()
        for c in chunk.select_dtypes(include=[np.number]).columns:
            s = pd.to_numeric(chunk[c], errors="coerce").replace([np.inf,-np.inf], np.nan).dropna()
            if len(s):
                numeric_sum[c] = numeric_sum.get(c,0)+s.sum()
                numeric_count[c] = numeric_count.get(c,0)+s.count()
                numeric_min[c] = min(numeric_min.get(c, s.min()), s.min())
                numeric_max[c] = max(numeric_max.get(c, s.max()), s.max())
        for c in labels:
            for k,v in chunk[c].astype(str).value_counts(dropna=False).items():
                label_counts[c][k] = label_counts[c].get(k,0)+int(v)
        rh = pd.util.hash_pandas_object(chunk, index=False)
        for x in rh:
            x = int(x)
            if x in duplicate_hashes: duplicates += 1
            else: duplicate_hashes.add(x)
        for c in cols:
            vals = chunk[c].dropna().unique()
            if len(vals) <= 10:
                constant_sets[c].update(map(str, vals))

    summary = {
        "file": str(p.relative_to(DATA_DIR)), "rows": total, "columns": len(cols),
        "numeric_columns": len(numeric_sum), "label_columns": ", ".join(map(str, labels)),
        "duplicate_rows": duplicates,
        "duplicate_percentage": 100*duplicates/max(total,1)
    }
    col_info = []
    for c in cols:
        col_info.append({
            "file": summary["file"], "column": c,
            "dtype": str(header[c].dtype), "is_numeric": c in numeric_sum,
            "is_label_candidate": c in labels,
            "missing_count": int(missing.get(c,0)),
            "missing_percentage": 100*missing.get(c,0)/max(total,1),
            "constant_candidate": len(constant_sets[c]) <= 1
        })
    num_info = []
    for c in numeric_sum:
        n = numeric_count[c]
        num_info.append({"file":summary["file"],"feature":c,"count":n,
                         "mean":numeric_sum[c]/n,"min":numeric_min[c],"max":numeric_max[c]})
    lab_info = []
    for c,d in label_counts.items():
        for k,v in d.items():
            lab_info.append({"file":summary["file"],"label_column":c,"class":k,
                             "count":v,"percentage":100*v/max(total,1)})
    return summary, pd.DataFrame(col_info), pd.DataFrame(num_info), pd.DataFrame(lab_info)

def run_exploration():
    print("="*80)
    print("IoMT-SHIELD - STEP 01: DEEP DATA EXPLORATION")
    print("="*80)
    DATA_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR/"step01_data_exploration"
    out.mkdir(parents=True, exist_ok=True)
    files = [p for p in DATA_DIR.rglob("*") if p.is_file()]
    inv = []
    for p in files:
        inv.append({"relative_path":str(p.relative_to(DATA_DIR)),
                    "file_name":p.name,"extension":p.suffix.lower(),
                    "size_bytes":p.stat().st_size,"size_readable":human_size(p.stat().st_size)})
    pd.DataFrame(inv).sort_values("size_bytes", ascending=False).to_csv(out/"01_file_inventory.csv",index=False)
    data_files = [p for p in files if p.suffix.lower() in SUPPORTED]
    summaries=[]; cols=[]; nums=[]; labs=[]
    for p in data_files:
        print("Inspecting:", p.relative_to(DATA_DIR))
        if p.suffix.lower()==".csv":
            try:
                s,c,n,l=inspect_csv(p)
                summaries.append(s); cols.append(c); nums.append(n); labs.append(l)
            except Exception as e:
                print("  FAILED:", e)
    if summaries:
        pd.DataFrame(summaries).to_csv(out/"03_dataset_summary.csv",index=False)
    if cols:
        ci=pd.concat(cols,ignore_index=True); ci.to_csv(out/"04_column_information.csv",index=False)
        ci[ci.missing_count>0].to_csv(out/"05_missing_value_analysis.csv",index=False)
        ci[ci.constant_candidate].to_csv(out/"10_constant_features.csv",index=False)
    if nums: pd.concat(nums,ignore_index=True).to_csv(out/"06_numeric_statistics.csv",index=False)
    if labs:
        li=pd.concat(labs,ignore_index=True); li.to_csv(out/"07_class_distribution.csv",index=False)
        for c in li.label_column.unique():
            g=li[li.label_column==c].groupby("class",as_index=False)["count"].sum()
            g["percentage"]=100*g["count"]/g["count"].sum()
            g.to_csv(out/f"label_distribution_{str(c).lower().replace(' ','_')}.csv",index=False)
    # Correlation on a bounded sample for practicality
    for p in data_files:
        if p.suffix.lower()!=".csv": continue
        try:
            df=pd.read_csv(p,nrows=100000,low_memory=False).select_dtypes(include=[np.number])
            if df.shape[1]>=2:
                corr=df.corr()
                corr.to_csv(out/f"correlation_{p.stem}.csv")
                pairs=[]
                for i,a in enumerate(corr.columns):
                    for b in corr.columns[i+1:]:
                        v=corr.loc[a,b]
                        if pd.notna(v) and abs(v)>=CORRELATION_THRESHOLD:
                            pairs.append({"file":p.name,"feature_1":a,"feature_2":b,"correlation":v})
                pd.DataFrame(pairs).to_csv(out/f"high_correlation_{p.stem}.csv",index=False)
        except Exception as e: print("Correlation failed:",e)
    pd.DataFrame([{"file":str(p.relative_to(DATA_DIR)),"sha256":file_hash(p)}
                  for p in data_files]).to_csv(out/"13_file_hashes.csv",index=False)
    with open(out/"14_data_exploration_report.txt","w",encoding="utf-8") as f:
        f.write("IoMT-SHIELD DATA EXPLORATION REPORT\n")
        f.write(f"Files discovered: {len(files)}\nSupported data files: {len(data_files)}\n")
        if summaries:
            for s in summaries:
                f.write("\n"+str(s)+"\n")
    print("Step 01 completed. Original data was not modified.")
