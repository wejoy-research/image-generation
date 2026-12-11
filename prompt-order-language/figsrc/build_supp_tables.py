"""Supplementary tables (complete tabular environments): translation examples (Indic text, typeset with XeLaTeX) and per-attribute retention vs recall."""
import sys, csv; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
def esc(t): return t.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("_", r"\_").replace("$", r"\$")
def write(name, header, rows, colspec):
    open(f"{TAB}/{name}.tex", "w").write("\\begin{tabular}{" + colspec + "}\n\\toprule\n" + header + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
rows = list(csv.DictReader(open(f"{ROOT}/notes/translation_spotcheck.csv")))
strip = lambda t: t.replace("A photograph of ", "").replace("A picture of ", "").replace("A photography of ", "")
out = []
for k, r in enumerate(rows[:14]):
    out.append(f"{k + 1} & {esc(r['english'].replace('a photography of ', ''))} & {{\\hindifont {esc(r['hindi'])}}} & {esc(strip(r['hindi_back_to_english']))} & {{\\bengalifont {esc(r['bengali'])}}} & {esc(strip(r['bengali_back_to_english']))} \\\\")
write("tab_translation_examples", "\\# & English & Hindi & Hindi$\\to$En & Bengali & Bengali$\\to$En", out, "@{}rp{2.0cm}p{3.1cm}p{2.0cm}p{3.1cm}p{2.0cm}@{}")
S = jload(f"{RES}/summary.json"); ret = jload(f"{RES}/retention.json")["per_lang"] if os.path.exists(f"{RES}/retention.json") else None
if ret:
    names = {"smile": "smile", "glasses": "glasses", "hat": "hat", "beard": "beard", "blond": "blond", "male": "man", "female": "woman"}
    lines = []
    for a in RELI:
        n = ret["hi"]["n_with_attr"][a]; cells = [names[a], f"{n:,}", f"{100 * ret['hi']['retention'][a]:.1f}", f"{100 * ret['bn']['retention'][a]:.1f}"]
        for key in ["M1/en", "M1/hi", "M3/hi", "M2/hi", "M1/bn", "M3/bn", "M2/bn"]:
            d = S["lang"].get(key); cells.append(f"{np.mean(d['by'][a]):.2f}" if d else "--")
        lines.append(" & ".join(cells) + r" \\")
    write("tab_retention", "Attribute & $n$ & \\multicolumn{2}{c}{Retention (\\%)} & En & \\multicolumn{3}{c}{Hindi recall} & \\multicolumn{3}{c}{Bengali recall} \\\\\n & & hi & bn & M1 & M1 & M3 & M2 & M1 & M3 & M2", lines, "@{}lrrrrrrrrrr@{}")
    lines = [f"{LANG_LAB[L]} & {100 * ret[L]['unigram_f1']:.1f} & {100 * ret[L]['man_to_woman']:.1f} & {100 * ret[L]['woman_to_man']:.1f} \\\\" for L in ["hi", "bn"]]
    write("tab_roundtrip_fidelity", "Language & F$_1$ (\\%) & man$\\to$woman & woman$\\to$man", lines, "@{}lrrr@{}")
print("supp tables written")

# ---- first eight test prompts in three languages (unselected) for the qualitative figures
caps = jload(f"{RES}/data/captions.json"); hi_ = jload(f"{RES}/data/captions_hi.json"); bn_ = jload(f"{RES}/data/captions_bn.json"); te = jload(f"{RES}/data/split.json")["test"]
lines = [f"\\#{k + 1} & {esc(caps[i].replace('a photography of ', ''))} & {{\\hindifont {esc(hi_[i])}}} & {{\\bengalifont {esc(bn_[i])}}} \\\\" for k, i in enumerate(te[:8])]
write("tab_prompts", "\\# & English & Hindi & Bengali", lines, "@{}rp{3.0cm}p{4.9cm}p{4.9cm}@{}")
# ---- mean realised temperature of each adaptive schedule (teacher-forced entropies of M1, seed 42, val+test)
if os.path.exists(f"{RES}/logs/ml_tempstats.json"):
    ts = jload(f"{RES}/logs/ml_tempstats.json"); q = ts["entropy_quantiles"]; lines = []
    for k, v in ts["configs"].items():
        if k == "llamagen_default": continue
        T0, al, th = {"aA": (2.5, 3, .6), "aB": (2.5, 3, .4), "aC": (4, 3, .4)}.get(k, None) or (lambda p: (float(p[0]), float(p[2]) if len(p) > 2 else 3.0, float(p[1])))(k[1:].split("_"))
        lines.append(f"$({T0:g},{al:g},{th:g})$ & {v['en']['mean_T']:.2f} & {v['hi']['mean_T']:.2f} & {v['bn']['mean_T']:.2f} & {v['en']['min_T']:.2f}--{v['en']['max_T']:.2f} \\\\")
    write("tab_tempstats", "$(T_0,\\alpha,\\theta)$ & mean $T$ (en) & mean $T$ (hi) & mean $T$ (bn) & range (en)", lines, "@{}lcccc@{}")

# ---- NLL / entropy of M1, M2 and the no-text model under each prompt condition (1,000 test images, mean of three seeds)
if os.path.exists(f"{RES}/logs/ml_analysis.npz"):
    A = np.load(f"{RES}/logs/ml_analysis.npz"); rows = []
    def v(model, cond, key):
        ks = [f"{model}_s{s}/{cond}/{key}" for s in SEEDS if f"{model}_s{s}/{cond}/{key}" in A]
        return float(np.mean([A[k][A["split_is_test"]].mean() for k in ks])) if ks else None
    for cond, lab in [("en", "English prompt"), ("hi", "Hindi prompt"), ("bn", "Bengali prompt"), ("hi2en", "Hindi prompt translated back to English"), ("bn2en", "Bengali prompt translated back to English"), ("shuf_en", "English prompt of another image"), ("null", "no text (zero vector)")]:
        cells = []
        for model in ["ml_en", "ml_mixed", "ml_null"]:
            for key in ["nll_ex", "ent_ex"]:
                x = v(model, cond, key); cells.append(f"{x:.3f}" if x is not None else "--")
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    write("tab_nll_refs", "Prompt condition & \\multicolumn{2}{c}{M1 (English-only)} & \\multicolumn{2}{c}{M2 (mixed)} & \\multicolumn{2}{c}{No-text model} \\\\\n & NLL & entropy & NLL & entropy & NLL & entropy", rows, "@{}lcccccc@{}")

# ---- attribute probe reliability on real test reconstructions (selection of the seven reported attributes)
pr = jload(f"{RES}/probe_stats.json"); names = {"smile": "smile", "glasses": "glasses", "hat": "hat", "beard": "beard", "blond": "blond", "male": "man", "female": "woman", "necklace": "necklace", "earrings": "earrings", "tie": "tie"}
rows = [f"{names[a]} & {100 * pr['prevalence'][a]:.1f}\\% & {pr['acc'][a]:.3f} & {pr['recall'][a]:.3f} & {'yes' if a in RELI else 'no'} \\\\" for a in names]
write("tab_probe", "Attribute & share of captions & probe accuracy & probe recall & reported", rows, "@{}lrrrr@{}")

# ---- per-attribute recall of the order study (mean of 3 seeds, T=1) and matched-minus-shuffled differences
rows = []; vals = {}
for o in ORD:
    rs = [order_eval(o, sd) for sd in SEEDS]; rs = [r for r in rs if r]
    if not rs: continue
    vals[o] = [np.mean([r["attr_recall_by"][a] for r in rs]) for a in RELI]
    rows.append(f"{ORD_LAB[o]} & " + " & ".join(f"{v:.2f}" for v in vals[o]) + r" \\")
def _attr_vals(o):
    rs = [order_eval(o, sd) for sd in SEEDS]; rs = [r for r in rs if r]
    return [np.mean([r["attr_recall_by"][a] for r in rs]) for a in RELI] if rs else None
vals["pshufl"] = _attr_vals("pshufl")
if "pshuf" in vals:
    rows.append(r"\midrule")
    if vals.get("pshufl"): rows.insert(len(rows) - 1, "Prompt-shuffled (last) & " + " & ".join(f"{v:.2f}" for v in vals["pshufl"]) + r" \\")
    for o, c_, lab_ in (("pfirst", "pshuf", "Prompt-first $-$ shuffled (first)"), ("plast", "pshufl" if vals.get("pshufl") else "pshuf", "Prompt-last $-$ shuffled (last)")):
        if o in vals: rows.append(f"{lab_} & " + " & ".join(sg(a - b, 2) for a, b in zip(vals[o], vals[c_])) + r" \\")
write("tab_order_perattr", "Order & smile & glasses & hat & beard & blond & man & woman", rows, "@{}lccccccc@{}")
