"""Supplementary data/tokenizer figures: images vs VQ reconstructions, codebook usage, attribute prevalence and caption length.
Camera-ready restyle: drawn at the printed width (recon grid: SUPPW; statistics: 0.9 SUPPW), labels in ink, '(a) ...' panel titles, one hue for the single-series panels.
data_stats.json is unchanged."""
import sys, textwrap, matplotlib.ticker; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
pk = np.load(f"{RES}/pack/vis_pack.npz"); caps = jload(f"{RES}/data/captions.json"); sp = jload(f"{RES}/data/split.json")
ONE = "#1F4E96"                       # single-series hue
# ---------- images / reconstructions
n = 10; ridx = pk["rec_idx"][:n]
W, x0, g = SUPPW, 0.70, 0.03; t = (W - x0 - 0.005 - (n - 1) * g) / n; H = 2 * t + g + 0.01; fig = plt.figure(figsize=(W, H))
for j in range(n):
    for r, im in enumerate((pk["rec_orig"][j], pk["rec_recon"][j])):
        a = fig.add_axes([(x0 + j * (t + g)) / W, (H - 0.005 - (r + 1) * t - r * g) / H, t / W, t / H]); a.imshow(im); a.axis("off")
for r, lab in enumerate(("Test image", "VQ-VAE\nreconstruction")): fig.text((x0 - 0.05) / W, (H - 0.005 - r * (t + g) - t / 2) / H, lab, fontsize=6.5, color=INK, ha="right", va="center", linespacing=1.1)
savefig(fig, "fig_supp_recon", tight=False)
# ---------- statistics   (printed at 0.9 of the text width)
fl = attr_flags(caps); words = [len(c.split()) for c in caps]; cnt = np.sort(pk["code_counts"])[::-1]
fig, ax = plt.subplots(1, 3, figsize=(0.9 * SUPPW, 1.85))
ax[0].bar(range(len(RELI)), [fl[a].mean() for a in RELI], 0.66, color=ONE, zorder=2); ax[0].set_xticks(range(len(RELI))); ax[0].set_xticklabels(["smile", "glasses", "hat", "beard", "blond", "man", "woman"], rotation=45, ha="right", rotation_mode="anchor", fontsize=6.5)
ax[0].tick_params(axis="x", length=0); ax[0].set_ylabel("Share of captions"); ygrid(ax[0]); sub(ax[0], "a", "Attribute prevalence")
ax[1].hist(words, bins=range(4, 30), color=ONE, edgecolor="white", linewidth=0.35, zorder=2); ax[1].set_xlabel("Caption length (words)"); ax[1].set_ylabel("Captions"); ygrid(ax[1]); sub(ax[1], "b", "Caption length")
ax[1].text(0.97, 0.95, f"{len(set(caps)):,} distinct\nof {len(caps):,} captions", transform=ax[1].transAxes, fontsize=6.3, color=INK2, ha="right", va="top", linespacing=1.1)
ax[1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0"))
ax[2].semilogy(np.arange(1, 513), cnt / cnt.sum(), color=ONE, lw=1.3); ax[2].set_xlabel("Code rank"); ax[2].set_ylabel("Usage frequency"); ax[2].set_xlim(1, 512); ax[2].set_ylim(1e-4, 1e-2); ygrid(ax[2]); sub(ax[2], "c", "Codebook usage (all 512 used)")
ax[2].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
plt.tight_layout(pad=0.3, w_pad=1.0); savefig(fig, "fig_supp_stats")
json.dump({"n_images": len(caps), "n_distinct_captions": len(set(caps)), "mean_words": float(np.mean(words)), "min_words": int(min(words)), "max_words": int(max(words)),
           "attr_prevalence": {a: float(fl[a].mean()) for a in RELI}, "test_mse": float(pk["test_mse"]), "codes_used": int((pk["code_counts"] > 0).sum()),
           "code_perplexity": float(np.exp(-(pk["code_counts"] / pk["code_counts"].sum() * np.log(pk["code_counts"] / pk["code_counts"].sum() + 1e-12)).sum()))}, open(f"{RES}/data_stats.json", "w"), indent=1)
print(open(f"{RES}/data_stats.json").read())
