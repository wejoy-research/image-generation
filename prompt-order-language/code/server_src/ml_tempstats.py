"""Effective temperature realised by each entropy-adaptive schedule: T(eps)=T0*exp(-eps/alpha)+theta evaluated at the teacher-forced next-token entropies of M1 (seed 42)."""
import json, sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "$ROOT/src"); R = "$ROOT/"
from ar import AR, K, N
tk = torch.from_numpy(np.load(R + "data/tokens.npy").astype(np.int64)); sp = json.load(open(R + "data/split.json")); idx = torch.tensor(sp["val"] + sp["test"])
E = torch.from_numpy(np.load(R + "data/ml_text_emb.npy")).float(); m = AR(); m.load_state_dict(torch.load(R + "ckpt/ar_ml_en_s42.pt", map_location="cpu")); m.eval()
perm = torch.arange(N).repeat(len(idx), 1); out = {"entropy_quantiles": {}, "configs": {}}
ent = {}
with torch.no_grad():
    for li, L in enumerate(["en", "hi", "bn"]):
        lp = F.log_softmax(m(tk[idx], perm, E[li][idx]), -1); ent[L] = (-(lp.exp() * lp).sum(-1)).numpy()
        out["entropy_quantiles"][L] = {q: float(np.quantile(ent[L], q)) for q in (0.01, 0.1, 0.5, 0.9, 0.99)}; out["entropy_quantiles"][L]["mean"] = float(ent[L].mean())
cfgs = {"aA": (2.5, 3, 0.6), "aB": (2.5, 3, 0.4), "aC": (4, 3, 0.4), "a1.0_0.1": (1, 3, .1), "a2.5_0.1": (2.5, 3, .1), "a1.0_0.2": (1, 3, .2), "a2.5_0.2": (2.5, 3, .2), "a1.0_0.3": (1, 3, .3), "a2.5_0.3": (2.5, 3, .3), "a1.0_0.4": (1, 3, .4),
        "a2.5_0.2_1.5": (2.5, 1.5, .2), "a2.5_0.2_6": (2.5, 6, .2), "a1.0_0.2_1.5": (1, 1.5, .2), "a1.0_0.2_6": (1, 6, .2), "llamagen_default": (2.5, 3, 0.6)}
for k, (T0, al, th) in cfgs.items():
    out["configs"][k] = {L: {"mean_T": float((T0 * np.exp(-ent[L] / al) + th).mean()), "min_T": float((T0 * np.exp(-ent[L] / al) + th).min()), "max_T": float((T0 * np.exp(-ent[L] / al) + th).max())} for L in ent}
json.dump(out, open(R + "logs/ml_tempstats.json", "w"), indent=1); print(json.dumps(out["entropy_quantiles"])); print({k: round(v["en"]["mean_T"], 2) for k, v in out["configs"].items()})
