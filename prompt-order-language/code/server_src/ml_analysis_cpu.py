"""Teacher-forced analysis on held-out val+test (2000 images): per-example / per-position NLL and predictive entropy of each model under different
text conditions (en, hi, bn, back-translated hi2en/bn2en, a shuffled English prompt, null prompt), plus cross-lingual embedding cosines."""
import json, sys, os, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "$ROOT/src"); R = "$ROOT/"; dev = "cpu"
from ar import AR, K, N
tk = torch.from_numpy(np.load(R + "data/tokens.npy").astype(np.int64)); sp = json.load(open(R + "data/split.json"))
idx = torch.tensor(sp["val"] + sp["test"]); n = len(idx)
E = torch.from_numpy(np.load(R + "data/ml_text_emb.npy")).float()
E3 = torch.from_numpy(np.load(R + "data/ml_text_emb_m3.npy")).float() if os.path.exists(R + "data/ml_text_emb_m3.npy") else None
ps = torch.randperm(len(tk), generator=torch.Generator().manual_seed(7))
conds = {"en": E[0], "hi": E[1], "bn": E[2], "shuf_en": E[0][ps], "null": torch.zeros_like(E[0])}
if E3 is not None: conds["hi2en"] = E3[1]; conds["bn2en"] = E3[2]
res = {"idx": idx.numpy(), "split_is_test": np.array([False] * len(sp["val"]) + [True] * len(sp["test"]))}
res["cos_en_hi"] = (E[0][idx] * E[1][idx]).sum(-1).numpy(); res["cos_en_bn"] = (E[0][idx] * E[2][idx]).sum(-1).numpy()
if E3 is not None: res["cos_en_hi2en"] = (E[0][idx] * E3[1][idx]).sum(-1).numpy(); res["cos_en_bn2en"] = (E3[0][idx] * E3[2][idx]).sum(-1).numpy()
x = tk[idx].to(dev); perm = torch.arange(N).repeat(n, 1).to(dev)
for name in ["ml_en_s42", "ml_en_s43", "ml_en_s44", "ml_mixed_s42", "ml_mixed_s43", "ml_mixed_s44", "ml_null_s42", "ml_null_s43", "ml_null_s44"]:
    if not os.path.exists(R + f"ckpt/ar_{name}.pt"): print("skip", name); continue
    m = AR().to(dev); m.load_state_dict(torch.load(R + f"ckpt/ar_{name}.pt", map_location="cpu")); m.eval()
    for cn, Ec in conds.items():
        if "null" in name and cn != "null": continue
        with torch.no_grad():
            lp = F.log_softmax(m(x, perm, Ec[idx].to(dev)), -1); nll = -lp.gather(-1, x[..., None]).squeeze(-1); ent = -(lp.exp() * lp).sum(-1)
        for k, v in [("nll_ex", nll.mean(1)), ("nll_pos", nll.mean(0)), ("ent_ex", ent.mean(1)), ("ent_pos", ent.mean(0))]: res[f"{name}/{cn}/{k}"] = v.cpu().numpy()
    print("done", name, flush=True)
np.savez(R + "logs/ml_analysis.npz", **res); print("ANALYSIS_DONE")
