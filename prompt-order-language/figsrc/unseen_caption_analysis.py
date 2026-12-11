"""Do the language results hold for test prompts whose English caption never occurs in the training split? (the captions are short and repetitive: most test captions are seen verbatim).
Uses the coupled-noise samples of the seed-42 models (one sample per test prompt, T=1) and the attribute probe predictions stored with them. Bootstrap over prompts (10,000 resamples)."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
sm = np.load(f"{RES}/logs/ml_samples_T1.0.npz"); conds = list(sm["conds"]); names = list(sm["attr_names"]); caps = jload(f"{RES}/data/captions.json"); sp = jload(f"{RES}/data/split.json"); te = sp["test"]
train_caps = set(caps[i] for i in sp["train"]); unseen = np.array([caps[i] not in train_caps for i in te]); fl = attr_flags(caps)
Y = np.stack([fl[a][te] for a in RELI], 1).astype(float); P = {c: sm["pred"][i][:, [names.index(a) for a in RELI]].astype(float) for i, c in enumerate(conds)}
rng = np.random.default_rng(0)
def rec(c, mask):
    h = (P[c] * Y).sum(1)[mask]; d = Y.sum(1)[mask]; pt = h.sum() / d.sum(); idx = rng.integers(0, len(h), (10000, len(h))); bs = h[idx].sum(1) / d[idx].sum(1)
    return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
out = {"n_test": len(te), "n_unseen": int(unseen.sum()), "share_seen": float(1 - unseen.mean()), "n_distinct_test_captions": len(set(caps[i] for i in te))}; rows = []
for c in conds:
    s_, u_ = rec(c, ~unseen), rec(c, unseen); out[c] = {"seen": s_, "unseen": u_}
    rows.append(f"{c.replace('-', ' ')} & {s_[0]:.3f} [{s_[1]:.3f}, {s_[2]:.3f}] & {u_[0]:.3f} [{u_[1]:.3f}, {u_[2]:.3f}] \\\\")
json.dump(out, open(f"{RES}/unseen_captions.json", "w"), indent=1)
open(f"{TAB}/tab_unseen.tex", "w").write("\\begin{tabular}{@{}lcc@{}}\n\\toprule\nCondition & recall, seen captions & recall, unseen captions \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print(out["n_unseen"], "unseen of", out["n_test"], "| distinct test captions", out["n_distinct_test_captions"], "| seen share", round(out["share_seen"], 3))
for c in conds: print(c, [round(x, 3) for x in out[c]["seen"]], [round(x, 3) for x in out[c]["unseen"]])
