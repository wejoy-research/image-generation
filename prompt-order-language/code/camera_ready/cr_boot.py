"""Paired bootstrap over the 1,000 test prompts (review W3): uncertainty of FID(adaptive) - FID(fixed) and of the recall difference, for the configurations
selected on the validation prompts (cr_select.py). Each resample draws 1,000 prompts with replacement and keeps all 5 samples of every drawn prompt, the SAME
prompts for both decoding rules, all three languages and all three seeds, so the interval of the 3-seed, 3-language mean difference accounts for prompt sampling."""
import os
nproc = os.cpu_count() or 8; P = max(1, min(16, nproc // 4))
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = str(max(1, nproc // P))
import json, time, numpy as np, torch
from multiprocessing import Pool
R = "$ROOT/"; os.chdir(R)
SEEDS = [42, 43, 44]; L3 = ("en", "hi", "bn"); CONDS = ("cfixcr", "cadacr"); B = 200
RELI = ["smile", "glasses", "hat", "beard", "blond", "male", "female"]
need = [f"logs/ps_mleval_ml_en_s{s}_{c}_{l}.npz" for s in SEEDS for c in CONDS for l in L3]
while not all(os.path.exists(f) for f in need): time.sleep(30)
time.sleep(20)
names = json.load(open("data/attr_names.json")); ri = [names.index(n) for n in RELI]
Y = torch.load("data/attr_labels.pt").numpy()[:, ri]
rr = np.load("data/fid_real.npz"); mu_r, S_r = rr["mu"], rr["sigma"]
w, V = np.linalg.eigh(S_r); Rh = (V * np.sqrt(np.clip(w, 0, None))) @ V.T; trSr = float(np.trace(S_r))
def fid(f):  # tr sqrt(S S_r) = sum of sqrt eigenvalues of S_r^1/2 S S_r^1/2 (S_r fixed, so its square root is computed once)
    mu = f.mean(0); S = np.cov(f, rowvar=False); M = Rh @ S @ Rh; ev = np.clip(np.linalg.eigvalsh((M + M.T) / 2), 0, None)
    return float(((mu - mu_r) ** 2).sum() + np.trace(S) + trSr - 2 * np.sqrt(ev).sum())
D = {}
for s in SEEDS:
    for l in L3:
        for c in CONDS:
            z = np.load(f"logs/ps_mleval_ml_en_s{s}_{c}_{l}.npz"); ids = z["ids"]; D[(s, l, c)] = (ids, z["pred"][:, ri].astype(float), z["inc"].astype(np.float64))
prompts = np.unique(D[(42, "en", "cfixcr")][0])
groups = {k: [np.where(v[0] == p)[0] for p in prompts] for k, v in D.items()}
def stats(sel):
    out = {}
    for k, (ids, pr, f) in D.items():
        rows = np.concatenate([groups[k][i] for i in sel]); yy = Y[ids[rows]]
        out[k] = (fid(f[rows]), float((pr[rows] * yy).sum() / yy.sum()))
    return out
def one(b):
    rng = np.random.default_rng(1000 + b); return stats(rng.integers(0, len(prompts), len(prompts)))
def summ(st):
    dF = {s: np.mean([st[(s, l, "cadacr")][0] - st[(s, l, "cfixcr")][0] for l in L3]) for s in SEEDS}
    dR = {s: {l: st[(s, l, "cadacr")][1] - st[(s, l, "cfixcr")][1] for l in L3} for s in SEEDS}
    return dF, dR
if __name__ == "__main__":
    obs = stats(np.arange(len(prompts))); dF0, dR0 = summ(obs)
    with Pool(P) as pool: boots = pool.map(one, range(B))
    bF = np.array([[summ(st)[0][s] for s in SEEDS] for st in boots])
    bR = {l: np.array([[summ(st)[1][s][l] for s in SEEDS] for st in boots]) for l in L3}
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    out = {"B": B, "n_prompts": int(len(prompts)), "observed": {f"{s}|{l}|{c}": {"fid": obs[(s, l, c)][0], "recall": obs[(s, l, c)][1]} for s in SEEDS for l in L3 for c in CONDS},
           "dFID_langmean_by_seed": {s: {"obs": float(dF0[s]), "ci95": ci(bF[:, i])} for i, s in enumerate(SEEDS)},
           "dFID_langmean_seedmean": {"obs": float(np.mean(list(dF0.values()))), "ci95": ci(bF.mean(1)), "share_resamples_below_0": float((bF.mean(1) < 0).mean())},
           "dRecall_seedmean_by_lang": {l: {"obs": float(np.mean([dR0[s][l] for s in SEEDS])), "ci95": ci(bR[l].mean(1))} for l in L3}}
    json.dump(out, open("logs/cr_boot.json", "w"), indent=1); print(json.dumps(out["dFID_langmean_seedmean"]), flush=True); print("BOOT_DONE")
