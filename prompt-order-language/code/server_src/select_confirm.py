"""Choose the best fixed-temperature and best entropy-adaptive configuration from the seed-42 sweep (criterion fixed in advance: lowest FID averaged over the three prompt
languages) and queue three-seed confirmation runs with 5 samples per prompt (comparable to the main tables)."""
import json, glob, os
R = "$ROOT/"; os.chdir(R)
res = {}
for f in glob.glob("logs/mleval_ml_en_s42_*.json"):
    tag = f.split("s42_")[1][:-5]
    if tag in ("t1", "m3", "shuf", "null", "cfix", "cada"): continue
    r = json.load(open(f)); res[tag] = sum(r[L]["fid"] for L in ("en", "hi", "bn")) / 3
fixed = {t: v for t, v in res.items() if t.startswith("f")}; ada = {t: v for t, v in res.items() if t.startswith("a")}
bf = min(fixed, key=fixed.get); ba = min(ada, key=ada.get)
def args(tag):
    if tag.startswith("f"): return f"--temp {int(tag[1:]) / 10}"
    if tag in ("aA", "aB", "aC"): T0, al, th = {"aA": (2.5, 3, 0.6), "aB": (2.5, 3, 0.4), "aC": (4, 3, 0.4)}[tag]
    else: p = tag[1:].split("_"); T0 = float(p[0]); th = float(p[1]); al = float(p[2]) if len(p) > 2 else 3.0
    return f"--adapt {T0},{al},{th}"
n = 300
for name, tag in (("cfix", bf), ("cada", ba)):
    for s in (42, 43, 44):
        n += 1; open(f"jobs/{n}_confirm_{name}_{s}.sh", "w").write("#EVAL\n" + f"python src/ml_eval.py --name ml_en_s{s} --reps 5 {args(tag)} --tag {name} >> logs/mlconfirm.log 2>&1\n")
json.dump({"best_fixed": bf, "best_adaptive": ba, "mean_fid": res, "criterion": "mean FID over en/hi/bn, seed 42, 3000 samples"}, open("logs/confirm_selection.json", "w"), indent=1)
print("selected", bf, ba)
