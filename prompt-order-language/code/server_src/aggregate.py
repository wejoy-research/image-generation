import json, glob, numpy as np, re, collections
R="$ROOT/"; rows=collections.defaultdict(list)
for f in sorted(glob.glob(R+"logs/eval_*.json")):
    d=json.load(open(f)); n=d["name"]; key=re.sub(r"_s\d+$","",n); rows[key].append(d)
def ms(v): return f"{np.mean(v):.3f} ± {np.std(v):.3f}" if len(v)>1 else f"{v[0]:.3f}"
out=["| order | seeds | test NLL | test acc | FID | CLIP score | attr acc (all) | attr recall (mentioned) |","|---|---|---|---|---|---|---|---|"]
for k,v in rows.items():
    out.append(f"| {k} | {len(v)} | "+" | ".join(ms([x[m] for x in v]) for m in ["test_nll","test_acc","fid","clip_score","attr_acc_all","attr_recall_mentioned"])+" |")
open(R+"results_summary.md","w").write("\n".join(out)); print("\n".join(out))
