"""Figures for the language study (RQ2/RQ3): grouped results, translation retention vs. degradation, entropy analysis, temperature Pareto, cost of flexibility.
Camera-ready restyle: drawn at the printed width (Fig. 3: text width TEXTW; supplement: SUPPW), panel titles '(a) ...', text in ink, colour only on the marks,
no bar on a truncated axis (seed dots + mean ticks instead). The derived numbers (translation_corr.json, analysis_summary.json) are unchanged."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
from matplotlib.lines import Line2D
from matplotlib import transforms as mtr
from matplotlib import patheffects as pe
S = jload(f"{RES}/summary.json")
MCOL = MODEL_COL
def mean(v): return float(np.mean(v))
def L(k): return S["lang"].get(k)
def minus(t): return t.replace("-", "−")
LEDGE = "#1F4E96"                     # ring of the Hindi / Bengali markers (the darkest language blue), so that the light blue stays visible on white

# ---------------- grouped strips: attribute recall, FID and entropy by language for M1/M3/M2 (+ reference levels)   [supplement]
def fig_bars():
    fig, ax = plt.subplots(1, 3, figsize=(SUPPW, 2.05)); w = 0.27
    for p, (m, lab) in enumerate([("attr_recall", "Attribute recall ↑"), ("fid", "FID ↓"), ("entropy", "Per-token entropy (nats)")]):
        for gi, g in enumerate(LANGS):
            mods = [mod for mod in ["M1", "M3", "M2"] if L(f"{mod}/{g}")]
            for mi, mod in enumerate(mods):
                v = L(f"{mod}/{g}")[m]; x = gi + (mi - (len(mods) - 1) / 2) * w
                ax[p].hlines(mean(v), x - 0.11, x + 0.11, color=MCOL[mod], lw=1.8, zorder=3)
                ax[p].scatter([x] * len(v), v, s=12, color=MCOL[mod], zorder=4, edgecolors="white", linewidths=0.4)
        ax[p].set_xticks(range(3)); ax[p].set_xticklabels([LANG_LAB[g] for g in LANGS]); ax[p].tick_params(axis="x", length=0); ax[p].set_xlim(-0.5, 2.5); ygrid(ax[p]); sub(ax[p], "abc"[p], lab)
        for x_ in (0.5, 1.5): ax[p].axvline(x_, color=GRIDC, lw=0.5, zorder=0)
        if m == "attr_recall":
            ax[p].set_ylim(0.3, 0.78)
            ch, nt = mean(S["ref"]["shuffled_prompt"][m]), mean(S["ref"]["null_text"][m])
            ax[p].axhline(ch, color=INK2, lw=0.8, ls=(0, (1, 1.5)), zorder=2); ax[p].axhline(nt, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=2)
            ax[p].text(-0.45, max(ch, nt) + 0.008, f"no text {nt:.2f} (dashed)\nwrong caption {ch:.2f} (dotted)", fontsize=5.9, color=INK2, ha="left", va="bottom", linespacing=1.1)
        if m == "fid": ax[p].set_ylim(110, 140)
        if m == "entropy": ax[p].set_ylim(4.62, 4.72)
    fig.legend([Line2D([], [], ls="none", marker="o", ms=4, color=MCOL[k], markeredgecolor="white", markeredgewidth=0.4) for k in ("M1", "M3", "M2")], [MODEL_LAB[k] for k in ("M1", "M3", "M2")],
               loc="upper center", ncol=3, fontsize=6.4, bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=1.4)
    plt.tight_layout(w_pad=1.0, pad=0.3, rect=(0, 0, 1, 0.9)); savefig(fig, "fig_lang_bars")

# ---------------- translation retention vs degradation   [main paper, Fig. 3, text width]
def fig_translation():
    if not os.path.exists(f"{RES}/retention.json") or not L("M1/en"): return
    ret = jload(f"{RES}/retention.json")["per_lang"]; fig, ax = plt.subplots(1, 2, figsize=(TEXTW, 1.835)); mk = {"hi": "o", "bn": "s"}; corr_out = {}
    short = {"smile": "smile", "glasses": "glasses", "hat": "hat", "beard": "beard", "blond": "blond", "male": "man", "female": "woman"}
    # label offsets (points, ha) chosen by hand for the labelled points only: (lang, attribute) -> (dx, dy, ha)
    OFF = {"M1": {("bn", "male"): (-4, 1, "right"), ("bn", "smile"): (4, 1, "left"), ("bn", "beard"): (-4, 0, "right"), ("bn", "glasses"): (4, -1, "left"), ("bn", "blond"): (4, 3, "left"), ("hi", "blond"): (4, 3, "left"),
                 ("bn", "female"): (-5, 3, "right")},
           "M3": {("bn", "beard"): (-4, 1, "right"), ("bn", "male"): (4, 0, "left"), ("bn", "blond"): (4, 3, "left"), ("hi", "blond"): (4, 3, "left")}}
    for p, mod in enumerate(["M1", "M3"]):
        xs, ys, labs = [], [], []
        for g in ["hi", "bn"]:
            if g not in ret or not L(f"{mod}/{g}"): continue
            for a in RELI:
                x = ret[g]["retention"][a]; y = mean(L("M1/en")["by"][a]) - mean(L(f"{mod}/{g}")["by"][a]); xs.append(x); ys.append(y); labs.append(a)
                ax[p].scatter(x, y, marker=mk[g], s=22, color=LANG_COL[g], edgecolor=LEDGE, lw=0.5, zorder=3)
                if (g, a) in OFF[mod]:
                    dx, dy, ha = OFF[mod][(g, a)]; ax[p].annotate(short[a], (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=6.5, color=INK, ha=ha, va="center")
        if len(xs) > 3:
            keep = [i for i, lab in enumerate(labs) if lab != "blond"]; r = np.corrcoef(xs, ys)[0, 1]; r2 = np.corrcoef([xs[i] for i in keep], [ys[i] for i in keep])[0, 1]
            ax[p].text(0.03, 0.96, minus(f"Pearson $r={r:.2f}$ ($n={len(xs)}$)"), transform=ax[p].transAxes, fontsize=6.5, va="top", color=INK2)
            corr_out[mod] = (float(r), float(r2))
        ax[p].axhline(0, color=AXC, lw=0.6, zorder=1); ax[p].set_xlabel("Round-trip keyword retention of the attribute", fontsize=7.2); ygrid(ax[p])
        sub(ax[p], "ab"[p], {"M1": "Zero-shot prompts (M1)", "M3": "Prompts translated back to English (M3)"}[mod])
        ax[p].set_ylabel("Recall drop vs. English", fontsize=7.2); ax[p].tick_params(labelsize=6.8)
    ax[0].legend([Line2D([], [], ls="none", marker=mk[g], ms=4.4, color=LANG_COL[g], markeredgecolor=LEDGE, markeredgewidth=0.5) for g in ("hi", "bn")], ["Hindi", "Bengali"],
                 fontsize=6.6, loc="center left", bbox_to_anchor=(0.02, 0.5), handletextpad=0.2)
    plt.tight_layout(pad=0.3, w_pad=1.5); savefig(fig, "fig_translation"); json.dump(corr_out, open(f"{RES}/translation_corr.json", "w"))

# ---------------- entropy by position + per-example NLL shift vs embedding distance   [supplement]
def fig_entropy():
    p = f"{RES}/logs/ml_analysis.npz"
    if not os.path.exists(p): return
    A = np.load(p); TM = A["split_is_test"]   # headline analysis numbers use the 1,000 TEST images (as in Table 2); position profiles pool val+test (2,000 images)
    fig, ax = plt.subplots(1, 3, figsize=(SUPPW, 2.0), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    pos = np.arange(64)
    for g in LANGS:
        e = np.stack([A[f"ml_en_s{s}/{g}/ent_pos"] for s in SEEDS]); ax[0].plot(pos, e.mean(0), color=LANG_COL[g], label=LANG_LAB[g], lw=1.1)
        if g != "en": ax[0].fill_between(pos, e.min(0), e.max(0), color=LANG_COL[g], alpha=0.22, lw=0)
    ax[0].set_xlabel("Generation step (raster position)"); ax[0].set_ylabel("Predictive entropy (nats)"); ax[0].legend(fontsize=6.3); sub(ax[0], "a", "Entropy by position")
    # difference in per-position NLL (lang - en)
    for g in ["hi", "bn"]:
        d = np.stack([A[f"ml_en_s{s}/{g}/nll_pos"] - A[f"ml_en_s{s}/en/nll_pos"] for s in SEEDS]); ax[1].plot(pos, d.mean(0), color=LANG_COL[g], label=LANG_LAB[g], lw=1.1); ax[1].fill_between(pos, d.min(0), d.max(0), color=LANG_COL[g], alpha=0.22, lw=0)
    ax[1].axhline(0, color=AXC, lw=0.6); ax[1].set_xlabel("Generation step"); ax[1].set_ylabel("NLL increase vs. English (nats)"); sub(ax[1], "b", "NLL increase by position")
    # per-example delta NLL vs (1 - cos)
    for g in ["hi", "bn"]:
        x = (1 - A[f"cos_en_{g}"])[TM]; y = np.mean([A[f"ml_en_s{s}/{g}/nll_ex"] - A[f"ml_en_s{s}/en/nll_ex"] for s in SEEDS], 0)[TM]
        ax[2].scatter(x, y, s=2, alpha=0.2, color=LANG_COL[g], lw=0, rasterized=True)
        bins = np.quantile(x, np.linspace(0, 1, 11)); idx = np.digitize(x, bins[1:-1]); bx = [x[idx == b].mean() for b in range(10)]; by = [y[idx == b].mean() for b in range(10)]
        ax[2].plot(bx, by, color=LANG_COL[g], marker="o" if g == "hi" else "s", ms=3.6, lw=1.3, markeredgecolor=LEDGE, markeredgewidth=0.5, zorder=4, label=minus(f"{LANG_LAB[g]} ($r={np.corrcoef(x, y)[0, 1]:.2f}$)"),
                   path_effects=[pe.Stroke(linewidth=2.8, foreground="white"), pe.Normal()])
    ax[2].axhline(0, color=AXC, lw=0.6); ax[2].set_xlabel("1 − cos(English, translated embedding)"); ax[2].set_ylabel("Per-image NLL increase"); ax[2].legend(fontsize=6.0); sub(ax[2], "c", "NLL increase vs. embedding shift")
    for a_ in ax: ygrid(a_)
    plt.tight_layout(pad=0.3, w_pad=0.9); savefig(fig, "fig_entropy")
    out = {}
    for g in ["hi", "bn"]:
        x = (1 - A[f"cos_en_{g}"])[TM]; y = np.mean([A[f"ml_en_s{s}/{g}/nll_ex"] - A[f"ml_en_s{s}/en/nll_ex"] for s in SEEDS], 0)[TM]; out[f"corr_dnll_vs_embshift_{g}"] = float(np.corrcoef(x, y)[0, 1]); out[f"mean_cos_{g}"] = float(A[f"cos_en_{g}"][TM].mean())
    for g in ["hi", "bn"]:
        d = np.mean([A[f"ml_en_s{s}/{g}/nll_pos"] - A[f"ml_en_s{s}/en/nll_pos"] for s in SEEDS], 0); top = np.sort(d)[::-1][:5]; out[f"top_five_share_{g}"] = float(top.sum() / d.sum()); out[f"top_positions_{g}"] = [int(i) for i in np.argsort(d)[::-1][:5]]
        out[f"ent_increase_{g}"] = float(np.mean([A[f"ml_en_s{s}/{g}/ent_ex"][TM].mean() - A[f"ml_en_s{s}/en/ent_ex"][TM].mean() for s in SEEDS])); out[f"nll_increase_{g}"] = float(np.mean([A[f"ml_en_s{s}/{g}/nll_ex"][TM].mean() - A[f"ml_en_s{s}/en/nll_ex"][TM].mean() for s in SEEDS]))
    for c in ["en", "hi", "bn", "shuf_en", "hi2en", "bn2en"]:
        k = f"ml_en_s42/{c}/nll_ex"
        if k in A: out[f"M1_nll_{c}"] = float(np.mean([A[f"ml_en_s{s}/{c}/nll_ex"][TM].mean() for s in SEEDS])); out[f"M1_ent_{c}"] = float(np.mean([A[f"ml_en_s{s}/{c}/ent_ex"][TM].mean() for s in SEEDS]))
    if "ml_null_s42/null/nll_ex" in A: out["null_nll"] = float(np.mean([A[f"ml_null_s{s}/null/nll_ex"][TM].mean() for s in SEEDS if f"ml_null_s{s}/null/nll_ex" in A]))
    json.dump(out, open(f"{RES}/analysis_summary.json", "w"), indent=1); print(out)

# ---------------- decoding sweep (seed 42, 3,000 samples): FID against the MEAN temperature each schedule realises (single column) + FID/recall two-panel version (supplement)
def fig_temp():
    p = f"{RES}/logs/ml_tempstats.json"
    if not S["temp"] or not os.path.exists(p): return
    ts = jload(p)["configs"]; fixed = sorted([t for t in S["temp"] if t["kind"] == "fixed"], key=lambda t: t["T"]); adap = [t for t in S["temp"] if t["kind"] == "adaptive" and t["tag"] in ts]
    mk = {1.0: "^", 2.5: "D", 4.0: "s"}; f = lambda t: float(np.mean([t["res"][L]["fid"] for L in LANGS]))
    def panel_fid(a, fs=6.4, ms=16, legend=True):
        a.plot([t["T"] for t in fixed], [f(t) for t in fixed], color=INK2, marker="o", ms=3.2, lw=1.2, label="fixed $T$", zorder=2)
        for T0 in (1.0, 2.5, 4.0):
            pts = [t for t in adap if t["adapt"][0] == T0]
            if pts: a.scatter([ts[t["tag"]]["en"]["mean_T"] for t in pts], [f(t) for t in pts], marker=mk[T0], s=ms, color=ADAPT_COL, edgecolors="white", linewidths=0.4, zorder=3, label=f"adaptive, $T_0{{=}}{T0:g}$")
        a.set_xlabel("Mean temperature realised", fontsize=fs + 0.8); a.set_ylabel("FID, mean of 3 languages ↓", fontsize=fs + 0.8); a.set_ylim(100, 215); a.set_xlim(0.25, 1.45); a.tick_params(labelsize=fs + 0.4); ygrid(a)
        if legend: a.legend(fontsize=fs, loc="upper center", handletextpad=0.3, labelspacing=0.25)
    fig, a = plt.subplots(figsize=(COLW, 1.95)); panel_fid(a); plt.tight_layout(pad=0.3); savefig(fig, "fig_temp")
    fig, ax = plt.subplots(1, 2, figsize=(SUPPW, 2.05), gridspec_kw={"width_ratios": [1, 1.25]}); panel_fid(ax[0], 6.0, 16); sub(ax[0], "a", "Image quality")
    for L_ in LANGS:
        ax[1].plot([t["T"] for t in fixed], [t["res"][L_]["attr_recall"] for t in fixed], color=LANG_COL[L_], marker="o", ms=3.2, lw=1.2, label=f"{LANG_LAB[L_]}, fixed $T$", zorder=2)
        for t in adap: ax[1].scatter(ts[t["tag"]]["en"]["mean_T"], t["res"][L_]["attr_recall"], marker=mk[t["adapt"][0]], s=13, color=LANG_COL[L_], edgecolor=ADAPT_COL, lw=0.8, zorder=3)
    hs, ls_ = ax[1].get_legend_handles_labels(); hs.append(Line2D([], [], ls="none", marker="D", ms=3.4, markerfacecolor="white", markeredgecolor=ADAPT_COL, markeredgewidth=0.8)); ls_.append("adaptive (shape: $T_0$)")
    ax[1].set_xlabel("Mean temperature realised"); ax[1].set_ylabel("Attribute recall ↑"); ax[1].set_xlim(0.25, 1.45); ax[1].set_ylim(0.36, 0.88); ygrid(ax[1]); sub(ax[1], "b", "Alignment by prompt language")
    ax[1].legend(hs, ls_, fontsize=6.0, loc="upper center", ncol=2, columnspacing=0.9, handlelength=1.5)
    plt.tight_layout(pad=0.3, w_pad=1.2); savefig(fig, "fig_temp_full")

# ---------------- cost of flexibility (the synthesis figure): NLL, FID and attribute recall   [supplement; full version of Fig. 1(c)]
def fig_cost():
    S_ = jload(f"{RES}/summary.json")
    if not S_["order"] or not S_["lang"].get("M1/en"): return
    base_o = S_["order"]["raster"]; base_l = S_["lang"]["M1/en"]
    def delta(a, b, key, scale=1.0):
        a_, b_ = np.asarray(a[key]), np.asarray(b[key]); sd2 = (a_.var(ddof=1) / len(a_) if len(a_) > 1 else 0.0) + (b_.var(ddof=1) / len(b_) if len(b_) > 1 else 0.0)
        return scale * float(a_.mean() - b_.mean()), scale * float(np.sqrt(sd2))
    o_ = S_["order"]; c_ = S_.get("ctrl") or {}
    rows = [("Random order (fixed)", o_["random"], base_o, ORD_COL["random"]), ("Centre-out order (fixed)", o_["centre"], base_o, ORD_COL["centre"])]
    if c_.get("mfirst"): rows.append(("Mean-relevance-first (fixed)", c_["mfirst"], base_o, CTRL_COL["mfirst"]))
    rows += [("Prompt-last order", o_["plast"], base_o, ORD_COL["plast"]), ("Prompt-first order", o_["pfirst"], base_o, ORD_COL["pfirst"]), ("Prompt-shuffled (control)", o_["pshuf"], base_o, ORD_COL["pshuf"])]
    if c_.get("pshufl"): rows.append(("Prompt-shuffled, last (control)", c_["pshufl"], base_o, CTRL_COL["pshufl"]))
    for k_, lab_ in [("prand", "Per-image random order"), ("prand_dyn", "Resampled random order")]:
        if k_ in o_: rows.append((lab_, o_[k_], base_o, CTRL_COL[k_]))
    n_o = len(rows)
    for mod, labm in [("M1", "zero-shot"), ("M3", "translate-back"), ("M2", "mixed-trained")]:
        for g in ["hi", "bn"]:
            d = S_["lang"].get(f"{mod}/{g}")
            if d: rows.append((f"{LANG_LAB[g]} prompt, {labm}", d, base_l, LANG_COL[g]))
    n_l = len(rows)
    for key, lab_ in [("shuffled_prompt", "Wrong caption (M1)"), ("null_text", "No text")]:
        if S_["ref"].get(key): rows.append((lab_, S_["ref"][key], base_l, "#B0B0B0"))
    # layout: a bold header row above each group (order / language / references)
    heads = [(0, "Order (vs. raster)"), (n_o, "Language (vs. English prompt, M1)"), (n_l, "References (vs. English prompt, M1)")]
    ypos, y = [], 0.0
    hy = {}
    for i in range(len(rows)):
        for i0, t in heads:
            if i == i0: hy[t] = y; y += 1.0
        ypos.append(y); y += 1.0
    fig, ax = plt.subplots(1, 3, figsize=(SUPPW, 0.168 * y + 0.62), sharey=True)
    panels = [("test_nll", "Test NLL (nats/token)", 1.0, "{:+.3f}", 0.006), ("fid", "FID", 1.0, "{:+.1f}", 0.6), ("attr_recall_mentioned", "Attribute recall (points)", 100.0, "{:+.1f}", 0.8)]
    for p_, (key, xl, sc_, fm, off) in enumerate(panels):
        for i, (lab, a, b, c) in enumerate(rows):
            kk = key if (key != "attr_recall_mentioned" or i < n_o) else "attr_recall"
            if i >= n_o and key == "test_nll": kk = "test_nll"
            if i >= n_o and key == "fid": kk = "fid"
            ref = i >= n_l; m, s_ = delta(a, b, kk, sc_); yy = ypos[i]
            ax[p_].barh(yy, m, xerr=s_, color=c, height=0.68, error_kw=dict(lw=0.6, capsize=1.2, ecolor=INK2), zorder=2, lw=0, hatch="//////" if ref else None, edgecolor="white" if ref else c)
            small = abs(m) < (0.0005 if key == "test_nll" else 0.05); pos_side = m >= 0 or small
            ax[p_].text(m + (s_ + off if pos_side else -(s_ + off)), yy, fm.format(0.0).replace("+", "") if small else minus(fm.format(m)), va="center", ha="left" if pos_side else "right", fontsize=5.8, color=INK2)
        ax[p_].axvline(0, color=INK2, lw=0.6, zorder=3); ax[p_].set_xlabel("change vs. default", fontsize=6.8); sub(ax[p_], "abc"[p_], xl)
        ax[p_].grid(axis="x", zorder=0); ax[p_].tick_params(axis="y", length=0); ax[p_].spines["left"].set_visible(False)
        for t, yh in hy.items(): ax[p_].axhline(yh + 0.5, color="#CFCFCF", lw=0.6, zorder=1)
        ax[p_].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: minus(f"{v:g}")))
    ax[0].set_yticks(ypos); ax[0].set_yticklabels([r[0] for r in rows], fontsize=6.4, color=INK); ax[0].set_ylim(y - 0.4, -0.6)
    ax[2].set_xlim(ax[2].get_xlim()[0] - 6, ax[2].get_xlim()[1] + 2); ax[1].set_xlim(ax[1].get_xlim()[0], ax[1].get_xlim()[1] + 6); ax[0].set_xlim(ax[0].get_xlim()[0], ax[0].get_xlim()[1] + 0.07)
    plt.tight_layout(w_pad=0.6, pad=0.3)
    tr_ = mtr.blended_transform_factory(fig.transFigure, ax[0].transData)
    for t, yh in hy.items(): fig.text(0.004, yh, t, transform=tr_, fontsize=6.6, fontweight="bold", color=INK, ha="left", va="center")
    savefig(fig, "fig_cost")

if __name__ == "__main__":
    for f in (fig_bars, fig_translation, fig_entropy, fig_temp, fig_cost):
        try: f(); print("ok", f.__name__)
        except Exception as e: print("FAILED", f.__name__, repr(e))
