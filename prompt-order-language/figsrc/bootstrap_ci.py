"""Prompt-sampling uncertainty (complements the seed std): paired bootstrap over the 1000 test prompts of the attribute-recall differences between conditions,
using the coupled-noise samples (seed-42 models, one sample per prompt, T=1). 10,000 resamples; 95% percentile intervals."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
sm = np.load(f"{RES}/logs/ml_samples_T1.0.npz"); conds = list(sm["conds"]); names = list(sm["attr_names"]); caps = jload(f"{RES}/data/captions.json"); te = jload(f"{RES}/data/split.json")["test"]
fl = attr_flags(caps); Y = np.stack([fl[a][te] for a in RELI], 1).astype(float)            # [1000, 7] labels from English captions
P = {c: sm["pred"][i][:, [names.index(a) for a in RELI]].astype(float) for i, c in enumerate(conds)}   # probe predictions per condition
def hits(c): return (P[c] * Y).sum(1)                                                       # per-prompt true positives
den = Y.sum(1)
rng = np.random.default_rng(0); B = 10000; n = len(te); idx = rng.integers(0, n, (B, n))
def rec(c, ix): return hits(c)[ix].sum(1) / den[ix].sum(1)
out = {}
def diff(a, b):
    d = rec(a, idx) - rec(b, idx); pt = hits(a).sum() / den.sum() - hits(b).sum() / den.sum(); return {"point": float(pt), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}
for name, (a, b) in {"M1 en - hi": ("M1-en", "M1-hi"), "M1 en - bn": ("M1-en", "M1-bn"), "M2 hi - M1 hi": ("M2-hi", "M1-hi"), "M2 bn - M1 bn": ("M2-bn", "M1-bn"), "M2 en - M1 en": ("M2-en", "M1-en"), "M2 en - M2 bn": ("M2-en", "M2-bn")}.items():
    out[name] = diff(a, b)
json.dump(out, open(f"{RES}/bootstrap.json", "w"), indent=1)
rows = [f"{k} & {sg(v['point'], 3)} & [{sg(v['lo'], 3)}, {sg(v['hi'], 3)}] \\\\" for k, v in out.items()]
open(f"{TAB}/tab_bootstrap.tex", "w").write("\\begin{tabular}{@{}lrr@{}}\n\\toprule\nDifference in attribute recall & point & 95\\% CI \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
for k, v in out.items(): print(k, {a: round(b, 3) for a, b in v.items()})
