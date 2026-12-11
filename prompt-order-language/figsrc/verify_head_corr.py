"""Held-out correlation of the text-only relevance head: per-prompt Pearson correlation between the predicted map (pred_sal.npy) and the MaskCLIP target map (saliency.npy),
against a constant map equal to the training-set mean target (what a head that ignores the text would predict). Writes results/head_corr.json."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
S_ = np.load(f"{RES}/data/saliency.npy"); P = np.load(f"{RES}/data/pred_sal.npy"); sp = jload(f"{RES}/data/split.json")
def corr(a, b): a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True); return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)
out = {}
for k in ("val", "test"):
    i = np.array(sp[k]); mm = np.broadcast_to(S_[sp["train"]].mean(0), (len(i), 64)); out[k] = {"head": float(corr(P[i], S_[i]).mean()), "constant_mean_map": float(corr(mm, S_[i]).mean())}
# How much of the predicted maps is just their mean map (training prompts)? The order of the cells depends only on the variation ACROSS the 64 cells of a map, so the share is
# computed after removing each map's own mean over its cells (within-map variance): the quoted number is "share_within_map_variance_mean_map".
Pt = P[sp["train"]]; Pc = Pt - Pt.mean(1, keepdims=True)
out["share_within_map_variance_mean_map"] = float(1 - ((Pc - Pc.mean(0)) ** 2).sum() / (Pc ** 2).sum())
# Kept for transparency only: the same ratio with the UNCENTRED sum of squares in the denominator. It is dominated by the common mean level of the maps (about 0.45), so it is a share of
# the second moment (about 0.93), not of the variance, and it says nothing about the order of the cells.
out["share_second_moment_mean_map_uncentred"] = float(1 - ((Pt - Pt.mean(0)) ** 2).sum() / (Pt ** 2).sum())
json.dump(out, open(f"{RES}/head_corr.json", "w"), indent=1); print(out)
