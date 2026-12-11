"""Compute accounting for the supplement, counted from the result files (run counts) and the per-epoch timings logged by the training runs."""
import sys, csv; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
L = f"{RES}/logs"
def runs(pred):
    out = []
    for f in sorted(glob.glob(f"{L}/ar_*.csv")):
        if "vqvae" in f or not pred(os.path.basename(f)): continue
        rows = list(csv.DictReader(open(f)))
        if rows: out.append((f, len(rows), [float(r["sec"]) for r in rows if "sec" in r and r["sec"]]))
    return out
small = runs(lambda n: "_big" not in n); big = runs(lambda n: "_big" in n)
small_done = [r for r in small if r[1] >= 50]; big50 = [r for r in big if r[1] >= 50]; big20 = [r for r in big if 20 <= r[1] < 50]
ep_small = float(np.mean([x for r in small_done for x in r[2]])) if small_done else float("nan")
ep_big = float(np.mean([x for r in big50 + big20 for x in r[2]])) if (big50 or big20) else float("nan")
n_eval_order = len(glob.glob(f"{L}/eval_*.json")); n_eval_ml = len(glob.glob(f"{L}/mleval_*.json"))
train_h = sum(sum(r[2]) for r in small_done + big50 + big20) / 3600; eval_h = (n_eval_order + n_eval_ml) * 9 / 60
txt = (f"The study comprises {len(small_done)} completed $1.0$M-parameter autoregressive training runs of $50$ epochs each ($218$ steps per epoch; {ep_small:.1f}\\,s per epoch on average with up to three jobs sharing a GPU, "
       f"about $6.6$\\,s alone) and {len(big50) + len(big20)} runs of the $5.2$M-parameter probe ({len(big50)} of $50$ and {len(big20)} of $20$ epochs; {ep_big:.0f}\\,s per epoch), "
       f"{n_eval_order} order-study and {n_eval_ml} language-study evaluation runs (sampling, Inception features, CLIP features, FID; roughly $4$--$15$ minutes each on a shared GPU), "
       f"one VQ-VAE ($30$ epochs), one saliency head, one attribute probe, $2\\times8{{,}}470$ translations with $8{{,}}223$ (Hindi) and $8{{,}}225$ (Bengali) back-translations by NLLB "
       f"(about $10$--$15$ minutes per language on a shared GPU) and a second translation system for the test prompts. "
       f"Rough total: $\\approx{train_h + eval_h:.0f}$ GPU-hours on GTX~1080~Ti cards.")
open(f"{TAB}/compute_summary.tex", "w").write(txt + "\n"); print(txt)
