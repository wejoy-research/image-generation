"""Figure 5 of the camera-ready version (review W3): the decoding sweep of the English-only model M1 on the 1,000 VALIDATION prompts (three seeds, 3 samples per
prompt and language), in the style of fig_lang_study.fig_temp. FID averaged over the three prompt languages and seeds against the mean temperature a schedule realises;
shaded band: range over the three seeds (fixed temperatures); circled: the configurations selected by the rule of cr_select.py (lowest mean FID), which were then
evaluated once on the test prompts. Writes figures/fig_temp_val.pdf/.png."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
LG = os.environ.get("CR_DIR", ROOT + "/results_cr") + "/logs"; FIGD = os.environ.get("CR_FIG", FIG)
FIX = ["04", "05", "06", "07", "08", "09", "10"]
ADA = {"aA": (2.5, 3, 0.6), "aB": (2.5, 3, 0.4), "aC": (4, 3, 0.4), "a1.0_0.1": (1, 3, 0.1), "a2.5_0.1": (2.5, 3, 0.1), "a1.0_0.2": (1, 3, 0.2), "a2.5_0.2": (2.5, 3, 0.2),
       "a1.0_0.3": (1, 3, 0.3), "a2.5_0.3": (2.5, 3, 0.3), "a1.0_0.4": (1, 3, 0.4), "a2.5_0.2_1.5": (2.5, 1.5, 0.2), "a2.5_0.2_6": (2.5, 6, 0.2), "a1.0_0.2_1.5": (1, 1.5, 0.2), "a1.0_0.2_6": (1, 6, 0.2)}
def load(c):
    v = [f"{LG}/mleval_ml_en_s{s}_val_{c}.json" for s in SEEDS]
    if not all(os.path.exists(p) for p in v): return None
    v = [jload(p) for p in v]
    return {"fid": float(np.mean([r[L]["fid"] for r in v for L in LANGS])), "fid_seed": [float(np.mean([r[L]["fid"] for L in LANGS])) for r in v],
            "T": float(np.mean([r[L]["mean_T"] for r in v for L in LANGS]))}
D = {c: load(c) for c in ["f" + t for t in FIX] + list(ADA)}
if not all(D.values()): print("validation sweep incomplete:", [c for c, d in D.items() if not d]); sys.exit(0)
sel = jload(f"{LG}/cr_selection.json") if os.path.exists(f"{LG}/cr_selection.json") else None
fx = ["f" + t for t in FIX]; mk = {1.0: "^", 2.5: "D", 4.0: "s"}
# camera-ready style (common.py): fixed temperatures in ink with the seed band, adaptive schedules in ADAPT_COL with white rings, selected configurations ringed in ink
fig, a = plt.subplots(figsize=(COLW, 1.93)); fs = 6.4
a.fill_between([int(c[1:]) / 10 for c in fx], [min(D[c]["fid_seed"]) for c in fx], [max(D[c]["fid_seed"]) for c in fx], color=INK2, alpha=0.16, lw=0, zorder=1)
a.plot([int(c[1:]) / 10 for c in fx], [D[c]["fid"] for c in fx], color=INK2, marker="o", ms=3.2, lw=1.2, label="fixed $T$ (band: seed range)", zorder=2)
for T0 in (1.0, 2.5, 4.0):
    cs = [c for c in ADA if ADA[c][0] == T0]
    a.scatter([D[c]["T"] for c in cs], [D[c]["fid"] for c in cs], marker=mk[T0], s=17, color=ADAPT_COL, edgecolors="white", linewidths=0.4, zorder=3, label=f"adaptive, $T_0{{=}}{T0:g}$")
if sel:
    for c in (sel["best_fixed"], sel["best_adaptive"]):
        x = int(c[1:]) / 10 if c.startswith("f") else D[c]["T"]; a.scatter([x], [D[c]["fid"]], s=72, facecolor="none", edgecolor=INK, lw=0.8, zorder=4)
    a.scatter([], [], s=40, facecolor="none", edgecolor=INK, lw=0.8, label="selected (then tested once)")
lo = min(min(d["fid_seed"]) for d in D.values()); hi_ = max(d["fid"] for d in D.values())
a.set_xlabel("Mean temperature realised", fontsize=fs + 0.8); a.set_ylabel("Validation FID ↓ (3 languages)", fontsize=fs + 0.8); a.set_xlim(0.3, 1.4)
a.set_ylim(np.floor(lo / 5) * 5 - 2, min(hi_, 260) + 0.08 * (min(hi_, 260) - lo)); a.tick_params(labelsize=fs + 0.4); a.set_xticks([0.4, 0.6, 0.8, 1.0, 1.2, 1.4]); ygrid(a)
a.legend(fontsize=fs - 0.3, loc="upper center", bbox_to_anchor=(0.5, 1.03), handletextpad=0.3, labelspacing=0.25)   # the empty upper middle: at the upper right the legend touched the schedule at mean T 1.30
plt.tight_layout(pad=0.3); os.makedirs(FIGD, exist_ok=True)
for ext, kw in (("pdf", {}), ("png", {"dpi": 220})): fig.savefig(f"{FIGD}/fig_temp_val.{ext}", bbox_inches="tight", pad_inches=0.015, metadata={"CreationDate": None} if ext == "pdf" else None, **kw)
print("fig_temp_val written;", "selected:", sel and (sel["best_fixed"], sel["best_adaptive"]))
