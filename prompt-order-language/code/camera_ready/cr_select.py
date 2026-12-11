"""Camera-ready decoding selection (review W3). Criterion fixed before looking at any result: the configuration with the lowest FID averaged over the three
prompt languages and the three M1 seeds on the 1,000 VALIDATION prompts (3 samples each). The best fixed temperature and the best entropy-adaptive schedule
are then evaluated once on the untouched TEST prompts (5 samples each, all three seeds, Inception features kept for a paired bootstrap: cr_boot.py)."""
import json, os, time
R = "$ROOT/"; os.chdir(R)
FIX = ["04", "05", "06", "07", "08", "09", "10"]
ADA = {"aA": (2.5, 3, 0.6), "aB": (2.5, 3, 0.4), "aC": (4, 3, 0.4), "a1.0_0.1": (1, 3, 0.1), "a2.5_0.1": (2.5, 3, 0.1), "a1.0_0.2": (1, 3, 0.2), "a2.5_0.2": (2.5, 3, 0.2),
       "a1.0_0.3": (1, 3, 0.3), "a2.5_0.3": (2.5, 3, 0.3), "a1.0_0.4": (1, 3, 0.4), "a2.5_0.2_1.5": (2.5, 1.5, 0.2), "a2.5_0.2_6": (2.5, 6, 0.2), "a1.0_0.2_1.5": (1, 1.5, 0.2), "a1.0_0.2_6": (1, 6, 0.2)}
CFG = ["f" + t for t in FIX] + list(ADA); SEEDS = [42, 43, 44]; L3 = ("en", "hi", "bn")
need = [f"logs/mleval_ml_en_s{s}_val_{c}.json" for s in SEEDS for c in CFG]
while not all(os.path.exists(f) for f in need): time.sleep(30)
res = {}
for c in CFG:
    v = [json.load(open(f"logs/mleval_ml_en_s{s}_val_{c}.json")) for s in SEEDS]
    res[c] = {"mean_fid": sum(r[L]["fid"] for r in v for L in L3) / 9, "mean_recall": sum(r[L]["attr_recall"] for r in v for L in L3) / 9,
              "mean_T": sum(r[L]["mean_T"] for r in v for L in L3) / 9, "fid_by_seed": {s: sum(r[L]["fid"] for L in L3) / 3 for s, r in zip(SEEDS, v)}}
fixed = {c: res[c]["mean_fid"] for c in CFG if c.startswith("f")}; ada = {c: res[c]["mean_fid"] for c in CFG if c.startswith("a")}
bf = min(fixed, key=fixed.get); ba = min(ada, key=ada.get)
arg = lambda c: f"--temp {int(c[1:]) / 10}" if c.startswith("f") else "--adapt %s,%s,%s" % ADA[c]
json.dump({"criterion": "lowest FID averaged over en/hi/bn and M1 seeds 42-44 on the 1,000 validation prompts (3 samples per prompt)", "best_fixed": bf, "best_adaptive": ba,
           "args": {"best_fixed": arg(bf), "best_adaptive": arg(ba)}, "configs": res}, open("logs/cr_selection.json", "w"), indent=1)
HDR = ("# GPU-LOCK (8 Dec): one evaluation at a time per GPU, started only when the GPU has room (two evaluations do not fit in 11 GB)\n"
       "exec 9>$ROOT/jobs/locks/gpu${CUDA_VISIBLE_DEVICES:-x}.lock; flock 9\n"
       'for _w in $(seq 1 90); do _u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i ${CUDA_VISIBLE_DEVICES:-0} 2>/dev/null | head -n 1); [ -n "$_u" ] && [ "$_u" -lt 4000 ] && break; sleep 20; done\n')
THR = "export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4   # THREADS (9 Dec): three evaluations share 40 cores\n"
def job(path, body):   # written under a temporary name and renamed, so that a worker never runs a partly written job
    tmp = f"jobs/.tmp_{os.path.basename(path)}.part"; open(tmp, "w").write(body); os.replace(tmp, path)
n = 5000
for s in SEEDS:
    for name, c in (("cfixcr", bf), ("cadacr", ba)):
        n += 1; job(f"jobs/{n}_conf_{name}_{s}.sh", "#EVAL\n" + THR + HDR + f"python src/ml_eval_cr.py --name ml_en_s{s} --reps 5 {arg(c)} --tag {name} --save_feats >> logs/cr_confirm.log 2>&1\n")
job("jobs/5100_boot.sh", "# GPU-LOCK: none (CPU only; it waits for the confirmation runs and must not hold a GPU lock meanwhile; cr_boot.py sets its own threads)\n" + "python src/cr_boot.py > logs/cr_boot.log 2>&1\n")
print("selected", bf, ba, flush=True)
