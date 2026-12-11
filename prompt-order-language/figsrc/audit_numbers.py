"""Independent re-computation (different code path: raw glob over result files) of the key numbers quoted in the paper, compared with tables/numbers.tex."""
import glob, json, re, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); L = f"{ROOT}/results/logs"
M = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", open(f"{ROOT}/tables/numbers.tex").read()))
def mac(k): return float(M[k].replace("$-$", "-").replace("+", "")) if k in M else None
def mean_of(pattern, key, lang=None):
    vals = []
    for f in sorted(glob.glob(f"{L}/{pattern}")):
        d = json.load(open(f)); d = d[lang] if lang else d; vals.append(d[key])
    return float(np.mean(vals)), len(vals)
checks = []
for o, mn in [("raster", "Raster"), ("pfirst", "Pfirst"), ("plast", "Plast"), ("pshuf", "Pshuf"), ("random", "Random"), ("centre", "Centre")]:
    for key, mk, dg in [("test_nll", "NLL", 3), ("fid", "FID", 1), ("clip_score", "CLIP", 2), ("attr_recall_mentioned", "Rec", 3)]:
        v, n = mean_of(f"eval_{o}_s4[234].json", key); checks.append((f"ord{mn}{mk}", round(v, dg), n))
for tag, mn in [("t1", "Mone"), ("m3", "Mthree")]:
    for lang, ln in [("en", "En"), ("hi", "Hi"), ("bn", "Bn")]:
        for key, mk, dg in [("test_nll", "NLL", 3), ("fid", "FID", 1), ("attr_recall", "Rec", 3), ("entropy", "Ent", 3)]:
            try: v, n = mean_of(f"mleval_ml_en_s4[234]_{tag}.json", key, lang)
            except KeyError: continue
            checks.append((f"lang{mn}{ln}{mk}", round(v, dg), n))
for lang, ln in [("en", "En"), ("hi", "Hi"), ("bn", "Bn")]:
    for key, mk, dg in [("test_nll", "NLL", 3), ("fid", "FID", 1), ("attr_recall", "Rec", 3)]:
        v, n = mean_of("mleval_ml_mixed_s4[234]_t1.json", key, lang); checks.append((f"langMtwo{ln}{mk}", round(v, dg), n))
# robustness runs added after the independent review (skipped automatically while their result files are missing)
KN = {2: "Two", 4: "Four", 16: "Sixteen", 256: "TwoFiftySix"}
def add(prefix, pattern):
    if not glob.glob(f"{L}/{pattern}"): return
    for key, mk, dg in [("test_nll", "NLL", 3), ("fid", "FID", 1), ("clip_score", "CLIP", 2), ("attr_recall_mentioned", "Rec", 3)]:
        v, n = mean_of(pattern, key); checks.append((f"{prefix}{mk}", round(v, dg), n))
for o, mn in [("pshuf2", "Pshufb"), ("prand", "Prand"), ("prand_dyn", "Pranddyn")]: add(f"ord{mn}", f"eval_{o}_s4[234].json")
for k, kn in KN.items(): add(f"kord{kn}", f"eval_kord{k}_s4[234].json")
for o, mn in [("mfirst", "Mfirst"), ("pshufl", "Pshufl")]: add(f"ctrl{mn}", f"eval_{o}_s4[234].json")
for o, mn in [("raster", "Raster"), ("pfirst", "Pfirst"), ("pshuf", "Pshuf"), ("prand", "Prand"), ("prand_dyn", "Pranddyn")]: add(f"dbl{mn}", f"eval_{o}_dbl_s4[234].json")
for o, mn in [("raster", "Raster"), ("pfirst", "Pfirst"), ("pshuf", "Pshuf")]: add(f"es{mn}", f"eval_{o}_big20_s4[234].json")
for o, mn in [("raster", "Raster"), ("pfirst", "Pfirst"), ("plast", "Plast"), ("pshuf", "Pshuf")]:
    if len(glob.glob(f"{L}/eval_{o}_s4[234]_T07.json")) == 3: add(f"ordT{mn}", f"eval_{o}_s4[234]_T07.json")
# paired recall differences between a matched order and its shuffled control (points) and the cost of prompt-first against raster in training / validation NLL (nats)
DIG = {}
dd = []
for a_, b_ in (("pfirst", "pshuf"), ("plast", "pshufl"), ("pfirst", "pshuf2")):
    for s_ in (42, 43, 44):
        fa, fb = f"{L}/eval_{a_}_s{s_}.json", f"{L}/eval_{b_}_s{s_}.json"
        if os.path.exists(fa) and os.path.exists(fb): dd.append(100 * (json.load(open(fa))["attr_recall_mentioned"] - json.load(open(fb))["attr_recall_mentioned"]))
if dd:
    for nm_, v_, dg_ in (("relRecN", len(dd), 0), ("relRecPos", sum(1 for d_ in dd if d_ > 0), 0), ("relRecMinPts", min(dd), 1), ("relRecMaxPts", max(dd), 1)): checks.append((nm_, round(v_, dg_), len(dd))); DIG[nm_] = dg_
import csv
tr, va = [], []
for s_ in (42, 43, 44):
    rows = {}
    for o_ in ("pfirst", "raster"):
        p_ = f"{L}/ar_{o_}_s{s_}.csv"
        if os.path.exists(p_): r_ = list(csv.DictReader(open(p_))); rows[o_] = (float(r_[-1]["train_nll"]), float(r_[-1]["val_nll"]))
    if len(rows) == 2: tr.append(rows["pfirst"][0] - rows["raster"][0]); va.append(rows["pfirst"][1] - rows["raster"][1])
if tr: checks += [("fitCostTrain", round(float(np.mean(tr)), 3), len(tr)), ("fitCostVal", round(float(np.mean(va)), 3), len(va))]; DIG["fitCostTrain"] = DIG["fitCostVal"] = 3
bad = 0
for name, v, n in checks:
    m = mac(name)
    if m is None: print(f"  {name}: macro missing (independent value {v}, n={n})"); continue
    ok = abs(m - v) < 10 ** -(DIG[name] if name in DIG else (2 if name.endswith("CLIP") else (1 if name.endswith("FID") else 3))) * 0.51 + 1e-9
    if not ok: bad += 1; print(f"  MISMATCH {name}: macro {m} vs independent {v} (n={n})")
print(f"{len(checks)} numbers re-computed independently; {bad} mismatches; seeds per number: {sorted(set(n for _, _, n in checks))}")
raise SystemExit(1 if bad else 0)      # a mismatch must stop reproduce.sh
