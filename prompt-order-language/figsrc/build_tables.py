"""Aggregate raw per-seed JSON into results/summary.json and LaTeX tables (tables/*.tex). Every number in the paper comes from here.
Standard deviations are SAMPLE std (ddof=1) over the 3 training seeds. Each table file is a COMPLETE tabular environment (an \\input inside a tabular
body breaks \\bottomrule with the current LaTeX kernel)."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
S = {"order": {}, "order_T07": {}, "lang": {}, "temp": [], "ref": {}}
OM = ["test_nll", "test_acc", "fid", "clip_score", "attr_recall_mentioned"]
ALLORD = ORD + ["pshuf2", "prand", "prand_dyn"]
for o in ALLORD:
    rs = [order_eval(o, s) for s in SEEDS]; rs = [r for r in rs if r]
    if rs: S["order"][o] = {m: [r[m] for r in rs] for m in OM}
    r7 = order_eval(o, 42, "_T07")
    if r7: S["order_T07"][o] = {m: [r7[m]] for m in OM}
conv = jload(f"{RES}/logs/convergence.json")["conv_epoch"] if os.path.exists(f"{RES}/logs/convergence.json") else {}
LM = ["test_nll", "entropy", "fid", "clip_score_en", "attr_recall"]
def lang_metrics(name_fn, tag, lang):
    rs = [ml_eval(name_fn(s), tag) for s in SEEDS]; rs = [r[lang] for r in rs if r and lang in r]
    return ({m: [r[m] for r in rs] for m in LM + ["acc"]} | {"by": {a: [r["attr_recall_by"][a] for r in rs] for a in RELI}}) if rs else None
for L in LANGS: S["lang"][f"M1/{L}"] = lang_metrics(lambda s: f"ml_en_s{s}", "t1", L); S["lang"][f"M2/{L}"] = lang_metrics(lambda s: f"ml_mixed_s{s}", "t1", L)
for L in ["hi", "bn"]: S["lang"][f"M3/{L}"] = lang_metrics(lambda s: f"ml_en_s{s}", "m3", L)
S["ref"]["shuffled_prompt"] = lang_metrics(lambda s: f"ml_en_s{s}", "shuf", "en"); S["ref"]["null_text"] = lang_metrics(lambda s: f"ml_null_s{s}", "null", "en")
# temperature sweep (seed 42 only, reps=3): fixed T and entropy-adaptive configs
for f in sorted(glob.glob(f"{RES}/logs/mleval_ml_en_s42_*.json")):
    tag = f.rsplit("s42_", 1)[1][:-5]
    if tag in ("t1", "m3", "shuf", "null", "cfix", "cada", "t07", "m3t07", "alt", "m3alt"): continue
    r = jload(f); kind = "fixed" if tag.startswith("f") else "adaptive"
    T = int(tag[1:]) / 10 if tag.startswith("f") else None; par = None
    if kind == "adaptive":
        if tag.startswith("a") and "_" in tag:
            parts = tag[1:].split("_"); par = (float(parts[0]), float(parts[2]) if len(parts) > 2 else 3.0, float(parts[1]))
        else: par = {"aA": (2.5, 3.0, 0.6), "aB": (2.5, 3.0, 0.4), "aC": (4.0, 3.0, 0.4)}[tag]
    S["temp"].append({"tag": tag, "kind": kind, "T": T, "adapt": par, "res": r})
# three-seed confirmation of the selected fixed / adaptive temperature (5 samples per prompt, comparable to the main tables)
S["confirm"] = {}
for nm in ("cfix", "cada"):
    rs = [ml_eval(f"ml_en_s{s}", nm) for s in SEEDS]; rs = [r for r in rs if r]
    if rs: S["confirm"][nm] = {L: {m: [r[L][m] for r in rs] for m in LM} for L in LANGS}
if os.path.exists(f"{RES}/logs/confirm_selection.json"): S["confirm_selection"] = jload(f"{RES}/logs/confirm_selection.json")
json.dump(S, open(f"{RES}/summary.json", "w"), indent=1)
def write(name, header, rows, colspec):
    body = "\\begin{tabular}{" + colspec + "}\n\\toprule\n" + header + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    open(f"{TAB}/{name}.tex", "w").write(body)
def best(vals, hi): return (max if hi else min)(vals)

# ---------------- Table 1 (order, T=1) and T=0.7  (bold only for NLL and FID: CLIP / recall differences are within noise)
HI = {"test_nll": False, "test_acc": True, "fid": False, "clip_score": True, "attr_recall_mentioned": True}
D = {"test_nll": 3, "test_acc": 2, "fid": 1, "clip_score": 2, "attr_recall_mentioned": 3}
BOLD = {"test_nll", "fid"}
TD = {"raster": "nothing", "random": "nothing", "centre": "nothing", "mfirst": "nothing", "pfirst": "own prompt", "plast": "own prompt", "pshuf": "other prompt", "pshufl": "other prompt", "pshuf2": "other prompt", "prand": "image", "prand_dyn": "step"}
LAB = dict(ORD_LAB, mfirst="Fixed mean-relevance-first", pshuf="Prompt-shuffled (first)", pshufl="Prompt-shuffled (last)", pshuf2="Prompt-shuffled, 2nd pairing", prand="Per-image random", prand_dyn="Resampled random")
ctrl = S.get("ctrl", {}) if "ctrl" in S else {}
for k_ in ("mfirst", "pshufl"):
    d_ = seeds_of_early(k_) if False else None
def load_ctrl(o):
    rs = [order_eval(o, sd) for sd in SEEDS]; rs = [r for r in rs if r]; return {m: [r[m] for r in rs] for m in OM} if rs else None
for k_ in ("mfirst", "pshufl"):
    d_ = load_ctrl(k_)
    if d_: S["order"][k_] = d_
def col(src, o, m): v = src[o][m]; return [x * 100 for x in v] if m == "test_acc" else v
COLS_ = ["test_nll", "fid", "clip_score", "attr_recall_mentioned"]
for T07, name in [(False, "tab_order"), (True, "tab_order_T07")]:
    src = S["order_T07"] if T07 else S["order"]; main = [o for o in ["raster", "random", "centre", "mfirst", "pfirst", "plast", "pshuf", "pshufl"] if o in src]; extra = [o for o in ["pshuf2", "prand", "prand_dyn"] if o in src]
    if not main: continue
    bm = {m: best([np.mean(col(src, o, m)) for o in main], HI[m]) for m in COLS_}
    def row(o):
        cs = []
        for m in COLS_:
            v = col(src, o, m); b = (o in main) and m in BOLD and abs(np.mean(v) - bm[m]) < 1e-9
            cs.append(fmt(v, D[m], bold=b) if not T07 else (("\\textbf{%.*f}" if b else "%.*f") % (D[m], np.mean(v))))
        return f"{LAB[o]} & {TD[o]} & " + " & ".join(cs) + r" \\"
    rows = [row(o) for o in main]
    if extra: rows += [r"\midrule"] + [row(o) for o in extra]
    hdr = "\\textbf{Order} & \\textbf{Depends on} & \\textbf{NLL}$\\downarrow$ & \\textbf{FID}$\\downarrow$ & \\textbf{CLIP}$\\uparrow$ & \\textbf{Recall}$\\uparrow$"
    write(name, hdr, rows, "@{}llcccc@{}")
# ---------------- Table 2: language
def lrow(label_model, label_lang, d, bests=None):
    cs = []
    for m, dg in zip(LM, [3, 3, 1, 2, 3]):
        v = d[m]; b = bests is not None and abs(np.mean(v) - bests[m]) < 1e-9; cs.append(fmt(v, dg, bold=b))
    return f"{label_model} & {label_lang} & " + " & ".join(cs) + r" \\"
keys = [("M1", "en", "M1/en"), ("M1", "hi", "M1/hi"), ("M1", "bn", "M1/bn"), ("M3", "hi", "M3/hi"), ("M3", "bn", "M3/bn"), ("M2", "en", "M2/en"), ("M2", "hi", "M2/hi"), ("M2", "bn", "M2/bn")]
pool = [S["lang"][k] for _, _, k in keys if S["lang"].get(k)]
HIL = {"test_nll": False, "entropy": False, "fid": False, "clip_score_en": True, "attr_recall": True}
bests = {m: best([np.mean(d[m]) for d in pool], HIL[m]) for m in LM}
lines = []; last = None
for mod, lang, k in keys:
    if not S["lang"].get(k): continue
    if last and mod != last: lines.append(r"\midrule")
    lines.append(lrow(mod if mod != last else "", LANG_LAB[lang], S["lang"][k], None)); last = mod
refl = []
if S["ref"]["shuffled_prompt"]: refl.append(lrow("Ref.", "wrong caption (M1)", S["ref"]["shuffled_prompt"]))
if S["ref"]["null_text"]: refl.append(lrow("Ref.", "no text (null model)", S["ref"]["null_text"]))
if refl: lines += [r"\midrule"] + refl
write("tab_lang", "\\textbf{Model} & \\textbf{Prompt} & \\textbf{NLL}$\\downarrow$ & \\textbf{Entropy} & \\textbf{FID}$\\downarrow$ & \\textbf{CLIP}$\\uparrow$ & \\textbf{Recall}$\\uparrow$", lines, "@{}llccccc@{}")
# ---------------- per-attribute recall (supplement)
pa = []
for label, k in [("M1 en", "M1/en"), ("M1 hi", "M1/hi"), ("M1 bn", "M1/bn"), ("M3 hi", "M3/hi"), ("M3 bn", "M3/bn"), ("M2 en", "M2/en"), ("M2 hi", "M2/hi"), ("M2 bn", "M2/bn")]:
    d = S["lang"].get(k)
    if d: pa.append(f"{label} & " + " & ".join(f"{np.mean(d['by'][a]):.2f}" for a in RELI) + r" \\")
if pa: write("tab_perattr", "Condition & smile & glasses & hat & beard & blond & man & woman", pa, "@{}lccccccc@{}")
# ---------------- temperature sweep (supplement)
tl = []
for t in sorted(S["temp"], key=lambda t: (t["kind"] != "fixed", t["T"] if t["T"] else 0, t["adapt"] or (0, 0, 0))):
    r = t["res"]; lab = f"fixed $T{{=}}{t['T']:.1f}$" if t["kind"] == "fixed" else "adaptive $(T_0,\\alpha,\\theta){=}(%g,%g,%g)$" % t["adapt"]
    tl.append(f"{lab} & " + " & ".join(f"{r[L]['attr_recall']:.3f} & {r[L]['fid']:.1f}" for L in LANGS) + r" \\")
if tl: write("tab_temp", "Sampling & \\multicolumn{2}{c}{English} & \\multicolumn{2}{c}{Hindi} & \\multicolumn{2}{c}{Bengali} \\\\\n & recall & FID & recall & FID & recall & FID", tl, "@{}lcccccc@{}")
print("tables written:", sorted(os.listdir(TAB)))
for k, v in S["lang"].items():
    if v: print(k, {m: round(float(np.mean(v[m])), 3) for m in LM})
for k, v in S["ref"].items():
    if v: print("ref", k, {m: round(float(np.mean(v[m])), 3) for m in LM})

# ---------------- scale probe: 5.2M-parameter transformer. (a) 50 epochs, seed 42 (overfits: validation NLL is lowest around epoch 20); (b) early-stopped at 20 epochs, three seeds for the orders, seed 42 for the language models
S["scale"] = {"order": {}, "lang": {}}; S["scale20"] = {"order": {}, "lang": {}}
for o in ["raster", "pfirst", "pshuf"]:
    r = order_eval(f"{o}_big", 42)
    if r: S["scale"]["order"][o] = {m: r[m] for m in OM}
    rs = [order_eval(f"{o}_big20", sd) for sd in SEEDS]; rs = [r_ for r_ in rs if r_]
    if rs: S["scale20"]["order"][o] = {m: [r_[m] for r_ in rs] for m in OM}
for md, name, nm20 in [("M1", "ml_en_big_s42", "ml_en_big20_s42"), ("M2", "ml_mixed_big_s42", "ml_mixed_big20_s42")]:
    r = ml_eval(name, "t1")
    if r:
        for L in LANGS: S["scale"]["lang"][f"{md}/{L}"] = {m: r[L][m] for m in LM}
    r = ml_eval(nm20, "t1")
    if r:
        for L in LANGS: S["scale20"]["lang"][f"{md}/{L}"] = {m: r[L][m] for m in LM}
json.dump(S, open(f"{RES}/summary.json", "w"), indent=1)
rows = []
def _c(d, m, dg, one=False):   # cell: mean(+-sd) of a list, or a single value
    if d is None: return "--"
    v = d[m]; return f"{v:.{dg}f}" if (one or not isinstance(v, list)) else (fmt(v, dg) if len(v) > 1 else f"{v[0]:.{dg}f}")
if S["scale"]["order"] or S["scale20"]["order"]:
    for o in ["raster", "pfirst", "pshuf"]:
        if o in S["order"]:
            sm_ = S["order"][o]; b = S["scale"]["order"].get(o); e = S["scale20"]["order"].get(o)
            cells = [fmt(sm_["test_nll"], 3), fmt(sm_["fid"], 1), fmt(sm_["attr_recall_mentioned"], 3)]
            cells += [(f"{b['test_nll']:.3f}", f"{b['fid']:.1f}", f"{b['attr_recall_mentioned']:.3f}") if b else ("--",) * 3][0]
            cells += [(fmt(e["test_nll"], 3), fmt(e["fid"], 1), fmt(e["attr_recall_mentioned"], 3)) if e else ("--",) * 3][0]
            rows.append(f"{LAB[o]} & " + " & ".join(cells) + " \\\\")
if S["scale"]["lang"] or S["scale20"]["lang"]:
    if rows: rows.append("\\midrule")
    for key, lab in [("M1/en", "M1, English"), ("M1/hi", "M1, Hindi"), ("M1/bn", "M1, Bengali"), ("M2/en", "M2, English"), ("M2/hi", "M2, Hindi"), ("M2/bn", "M2, Bengali")]:
        if S["lang"].get(key):
            sm_ = S["lang"][key]; b = S["scale"]["lang"].get(key); e = S["scale20"]["lang"].get(key)
            cells = [fmt(sm_["test_nll"], 3), fmt(sm_["fid"], 1), fmt(sm_["attr_recall"], 3)]
            cells += [(f"{b['test_nll']:.3f}", f"{b['fid']:.1f}", f"{b['attr_recall']:.3f}") if b else ("--",) * 3][0]
            cells += [(f"{e['test_nll']:.3f}", f"{e['fid']:.1f}", f"{e['attr_recall']:.3f}") if e else ("--",) * 3][0]
            rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
if rows: write("tab_scale", "& \\multicolumn{3}{c}{1.0M, 50 epochs (3 seeds)} & \\multicolumn{3}{c}{5.2M, 50 epochs (seed 42)} & \\multicolumn{3}{c}{5.2M, 20 epochs (3 seeds; language: seed 42)} \\\\\n Condition & NLL & FID & recall & NLL & FID & recall & NLL & FID & recall", rows, "@{}l" + "ccc" * 3 + "@{}")
# ---------------- Table 3 (main paper): cost of each flexibility on three scales
if S["order"].get("raster") and S["lang"].get("M1/en") and S["ref"].get("shuffled_prompt") and S["ref"].get("null_text"):
    rng_ = np.mean(S["lang"]["M1/en"]["attr_recall"]) - np.mean(S["ref"]["shuffled_prompt"]["attr_recall"])
    def crow(lab, d, b, kd, kb):
        dn = np.mean(d["test_nll"]) - np.mean(b["test_nll"]); df = np.mean(d["fid"]) - np.mean(b["fid"]); dr = 100 * (np.mean(d[kd]) - np.mean(b[kb]))
        return f"{lab} & {sg(dn, 3)} & {sg(df, 1)} & {sg(dr, 1)} & {-dr / rng_:.0f}\\% \\\\"
    bo, bl = S["order"]["raster"], S["lang"]["M1/en"]; rows = []
    for o, lab in [("pfirst", "Prompt-first order"), ("plast", "Prompt-last order"), ("pshuf", "Prompt-shuffled order"), ("prand", "Per-image random order")]:
        if S["order"].get(o): rows.append(crow(lab, S["order"][o], bo, "attr_recall_mentioned", "attr_recall_mentioned"))
    rows.append("\\midrule")
    for k, lab in [("M1/hi", "Hindi, zero-shot"), ("M1/bn", "Bengali, zero-shot"), ("M3/bn", "Bengali, translate-back"), ("M2/bn", "Bengali, mixed-language")]:
        if S["lang"].get(k): rows.append(crow(lab, S["lang"][k], bl, "attr_recall", "attr_recall"))
    rows.append("\\midrule")
    rows.append(crow("Wrong caption (M1)", S["ref"]["shuffled_prompt"], bl, "attr_recall", "attr_recall")); rows.append(crow("No text", S["ref"]["null_text"], bl, "attr_recall", "attr_recall"))
    write("tab_cost", "Condition & $\\Delta$NLL & $\\Delta$FID & $\\Delta$recall & lost", rows, "@{}lrrrr@{}")
# stubs for tables whose experiments have not finished (so that the LaTeX build never stops on a missing file)
for nm in ["tab_scale", "tab_temp", "tab_perattr", "tab_order_T07", "tab_order", "tab_lang", "tab_cost", "tab_robust"]:
    if not os.path.exists(f"{TAB}/{nm}.tex"): open(f"{TAB}/{nm}.tex", "w").write("\\textbf{[pending: experiments still running]}\n")

# ---------------- confirmation table: default T=1 vs best fixed vs best adaptive (3 seeds, 5 samples per prompt)
if S["confirm"] and S["lang"].get("M1/en"):
    rows = []
    for key, lab in [("t1", "fixed $T{=}1.0$ (default)"), ("cfix", "best fixed $T$"), ("cada", "best entropy-adaptive")]:
        cells = []
        for L in LANGS:
            d = S["lang"][f"M1/{L}"] if key == "t1" else S["confirm"].get(key, {}).get(L)
            cells += [fmt(d["attr_recall"], 3) if d else "--", fmt(d["fid"], 1) if d else "--"]
        name = lab
        if key == "cfix" and "confirm_selection" in S: name = f"best fixed ($T{{=}}{int(S['confirm_selection']['best_fixed'][1:]) / 10:.1f}$)"
        if key == "cada" and "confirm_selection" in S:
            tg = S["confirm_selection"]["best_adaptive"]; par = {"aA": (2.5, 3.0, 0.6), "aB": (2.5, 3.0, 0.4), "aC": (4.0, 3.0, 0.4)}.get(tg) or (lambda p: (float(p[0]), float(p[2]) if len(p) > 2 else 3.0, float(p[1])))(tg[1:].split("_"))
            name = "best adaptive $(%g,%g,%g)$" % par
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    write("tab_confirm", "Sampling & \\multicolumn{2}{c}{English} & \\multicolumn{2}{c}{Hindi} & \\multicolumn{2}{c}{Bengali} \\\\\n & recall & FID & recall & FID & recall & FID", rows, "@{}lcccccc@{}")
if not os.path.exists(f"{TAB}/tab_confirm.tex"): open(f"{TAB}/tab_confirm.tex", "w").write("\\textbf{[pending: experiments still running]}\n")

# =====================================================================================================================
# Additional controls and robustness checks added after the independent review (all optional: skipped when files are missing)
# =====================================================================================================================
def seeds_of(pattern, key_list):
    rs = []
    for s in SEEDS:
        p = f"{RES}/logs/{pattern.format(s=s)}"
        if os.path.exists(p): rs.append(jload(p))
    return {m: [r[m] for r in rs] for m in key_list} if rs else None
S["dbl"] = {o: seeds_of(f"eval_{o}_dbl_s{{s}}.json", OM) for o in ["raster", "pfirst", "pshuf", "prand", "prand_dyn"]}
S["kord"] = {k: seeds_of(f"eval_kord{k}_s{{s}}.json", OM) for k in (2, 4, 16, 256)}
S["ctrl"] = {o: seeds_of(f"eval_{o}_s{{s}}.json", OM) for o in ("mfirst", "pshufl")}
S["T07b"] = {}
for o in ["raster", "pfirst", "plast", "pshuf"]:
    rs = [order_eval(o, s, "_T07") for s in SEEDS]; rs = [r for r in rs if r]
    if len(rs) == 3: S["T07b"][o] = {m: [r[m] for r in rs] for m in OM}
S["ss"] = {}
for o in ["raster", "pfirst", "pshuf"]:
    rs = [order_eval(o, 42)] + [jload(f"{RES}/logs/eval_{o}_s42_ss{k}.json") for k in (1, 2, 3) if os.path.exists(f"{RES}/logs/eval_{o}_s42_ss{k}.json")]
    if len(rs) == 4: S["ss"][o] = {m: [r[m] for r in rs] for m in OM}
# 4x training budget (200 epochs; raster/prompt-first seeds 42,43, prompt-shuffled seed 42) and temperature controls for the order comparison (seed-42 checkpoints)
S["long"] = {o: seeds_of(f"eval_{o}_e200_s{{s}}.json", OM) for o in ["raster", "pfirst", "pshuf"]}
S["longdbl"] = {o: seeds_of(f"eval_{o}_dbl_e200_s{{s}}.json", OM) for o in ["raster", "pfirst", "pshuf"]}   # own-cell embedding AND 4x training (seed 42)
S["Tsw"] = {}
for tg, tv in (("T05", 0.5), ("T06", 0.6), ("T07", 0.7), ("T08", 0.8), ("", 1.0)):
    S["Tsw"][tv] = {o: order_eval(o, 42, ("_" + tg) if tg else "") for o in ("raster", "pfirst", "pshuf")}
S["vqfid"] = jload(f"{RES}/logs/vq_fid.json") if os.path.exists(f"{RES}/logs/vq_fid.json") else None
json.dump(S, open(f"{RES}/summary.json", "w"), indent=1)
def row3(label, d, dg=(3, 1, 2, 3), with_std=True):
    cs = []
    for m, g in zip(["test_nll", "fid", "clip_score", "attr_recall_mentioned"], dg): cs.append(fmt(d[m], g) if with_std else f"{np.mean(d[m]):.{g}f}")
    return f"{label} & " + " & ".join(cs) + r" \\"
# (a) position-binding ablation: own-cell embedding of the previous token ("double encoding")
if all(S["dbl"].get(o) for o in ("raster", "pfirst", "pshuf")):
    rows = []; rm, rd = S["order"]["raster"], S["dbl"]["raster"]
    for o, lab in [("raster", "Raster"), ("pfirst", "Prompt-first"), ("pshuf", "Prompt-shuffled"), ("prand", "Per-image random"), ("prand_dyn", "Resampled random")]:
        if S["dbl"].get(o) and S["order"].get(o):
            a_, b_ = S["order"][o], S["dbl"][o]
            if o == "raster":
                rows.append(f"{LAB[o]} & {fmt(a_['test_nll'], 3)} & {fmt(a_['fid'], 1)} & -- & -- & {fmt(b_['test_nll'], 3)} & {fmt(b_['fid'], 1)} & -- & -- \\\\"); continue
            rows.append(f"{LAB[o]} & {fmt(a_['test_nll'], 3)} & {fmt(a_['fid'], 1)} & {sg(np.mean(a_['test_nll']) - np.mean(rm['test_nll']), 3)} & {sg(np.mean(a_['fid']) - np.mean(rm['fid']), 1)} & "
                        f"{fmt(b_['test_nll'], 3)} & {fmt(b_['fid'], 1)} & {sg(np.mean(b_['test_nll']) - np.mean(rd['test_nll']), 3)} & {sg(np.mean(b_['fid']) - np.mean(rd['fid']), 1)} \\\\")
    write("tab_dbl", "& \\multicolumn{4}{c}{main design (target cell only)} & \\multicolumn{4}{c}{+ own cell of the previous token} \\\\\nOrder & NLL & FID & $\\Delta$NLL & $\\Delta$FID & NLL & FID & $\\Delta$NLL & $\\Delta$FID", rows, "@{}l" + "cccc" * 2 + "@{}")
# (b) number of distinct orders
if any(S["kord"].values()):
    rows = []
    entries = [("Fixed random permutation", 1, S["order"].get("random")), ("Fixed centre-out", 1, S["order"].get("centre")), ("Fixed raster", 1, S["order"].get("raster"))]
    for k in (2, 4, 16, 256): entries.append((f"{k} random permutations", k, S["kord"].get(k)))
    entries += [("Prompt-conditioned (first)", 8057, S["order"].get("pfirst")), ("Prompt-conditioned (last)", 8057, S["order"].get("plast")), ("Prompt-shuffled", 8057, S["order"].get("pshuf")), ("Per-image random", 28000, S["order"].get("prand"))]
    for lab, k, d in entries:
        if d: rows.append(row3(f"{lab} & {k:,}".replace(",", "{,}"), d))
    write("tab_kord", "Order & distinct orders & NLL & FID & CLIP & recall", rows, "@{}lrcccc@{}")
# (c) relevance controls
if S["ctrl"].get("mfirst") or S["ctrl"].get("pshufl"):
    rows = []
    for lab, d in [("Prompt-first", S["order"].get("pfirst")), ("Prompt-shuffled (first)", S["order"].get("pshuf")), ("Fixed mean-relevance-first", S["ctrl"].get("mfirst")), ("Prompt-last", S["order"].get("plast")), ("Prompt-shuffled (last)", S["ctrl"].get("pshufl"))]:
        if d: rows.append(row3(lab, d))
    write("tab_ctrl", "Order & NLL & FID & CLIP & recall", rows, "@{}lcccc@{}")
# (d) sampling-noise calibration
if S["ss"]:
    rows = []
    for o in ("raster", "pfirst", "pshuf"):
        if o in S["ss"]: rows.append(f"{LAB[o]} & {np.std(S['ss'][o]['fid'], ddof=1):.2f} & {np.std(S['ss'][o]['clip_score'], ddof=1):.3f} & {np.std(S['ss'][o]['attr_recall_mentioned'], ddof=1):.4f} & {np.ptp(S['ss'][o]['attr_recall_mentioned']):.4f} \\\\")
    write("tab_ss", "Checkpoint (seed 42) & SD of FID & SD of CLIP & SD of recall & range of recall", rows, "@{}lcccc@{}")
# (e) T=0.7 with three seeds
if S["T07b"]:
    rows = [row3(LAB[o], S["T07b"][o]) for o in ["raster", "pfirst", "plast", "pshuf"] if o in S["T07b"]]
    write("tab_order_T07b", "Order & NLL & FID & CLIP & recall", rows, "@{}lcccc@{}")
# ---------------- Table 4 (main paper): robustness of the cost of a varying order to design, budget, size and temperature
def _d(a, b, key): return float(np.mean(a[key]) - np.mean(b[key])) if (a and b) else None
def _cell(v, dg): return "--" if v is None else sg(v, dg)
if S["order"].get("raster") and S["order"].get("pfirst"):
    rows = []
    def rrow(lab, f_ref, f_pf, f_ps, nll=True):
        cs = []
        for o_ in (f_pf, f_ps): cs += [_cell(_d(o_, f_ref, "test_nll"), 3) if nll else "--", _cell(_d(o_, f_ref, "fid"), 1)]
        return f"{lab} & " + " & ".join(cs) + " \\\\"
    rows.append(rrow("Main design", S["order"]["raster"], S["order"]["pfirst"], S["order"].get("pshuf")))
    if S["dbl"].get("raster") and S["dbl"].get("pfirst"): rows.append(rrow("+ own-cell embedding", S["dbl"]["raster"], S["dbl"]["pfirst"], S["dbl"].get("pshuf")))
    if S["long"].get("raster") and S["long"].get("pfirst"): rows.append(rrow("$4\\times$ training", S["long"]["raster"], S["long"]["pfirst"], S["long"].get("pshuf")))
    if S["longdbl"].get("raster") and S["longdbl"].get("pfirst"): rows.append(rrow("own-cell + $4\\times$ training", S["longdbl"]["raster"], S["longdbl"]["pfirst"], S["longdbl"].get("pshuf")))
    if S["scale"]["order"].get("raster") and S["scale"]["order"].get("pfirst"): rows.append(rrow("$5.2$M, $50$ epochs (overfits)", S["scale"]["order"]["raster"], S["scale"]["order"]["pfirst"], S["scale"]["order"].get("pshuf")))
    if S["scale20"]["order"].get("raster") and S["scale20"]["order"].get("pfirst"): rows.append(rrow("$5.2$M, $20$ epochs", S["scale20"]["order"]["raster"], S["scale20"]["order"]["pfirst"], S["scale20"]["order"].get("pshuf")))
    if S["T07b"].get("raster") and S["T07b"].get("pfirst"): rows.append(rrow("$T{=}0.7$", S["T07b"]["raster"], S["T07b"]["pfirst"], S["T07b"].get("pshuf"), nll=False))
    bt = {}
    for o_ in ("raster", "pfirst", "pshuf"):
        cand = [(r_["fid"], tv) for tv, d_ in S["Tsw"].items() for r_ in [d_.get(o_)] if r_]
        if cand: bt[o_] = min(cand)
    if all(o_ in bt for o_ in ("raster", "pfirst", "pshuf")) and len(S["Tsw"][0.5]) and all(S["Tsw"][tv].get("raster") for tv in (0.5, 0.6, 0.8)):
        rows.append("best $T$ per order & -- & " + sg(bt["pfirst"][0] - bt["raster"][0], 1) + " & -- & " + sg(bt["pshuf"][0] - bt["raster"][0], 1) + " \\\\")
    write("tab_robust", "& \\multicolumn{2}{c}{Prompt-first} & \\multicolumn{2}{c}{Prompt-shuffled} \\\\\nSetting & $\\Delta$NLL & $\\Delta$FID & $\\Delta$NLL & $\\Delta$FID", rows, "@{}lrrrr@{}")
print("extra tables:", [n for n in ("tab_dbl", "tab_kord", "tab_ctrl", "tab_ss", "tab_order_T07b") if os.path.exists(f"{TAB}/{n}.tex")])
for nm in ["tab_dbl", "tab_kord", "tab_ctrl", "tab_ss", "tab_order_T07b"]:
    if not os.path.exists(f"{TAB}/{nm}.tex"): open(f"{TAB}/{nm}.tex", "w").write("\\textbf{[pending: experiments still running]}\n")

# ---------------- language study at T=0.7 (three seeds): M1, M3, M2
S["lang_T07"] = {}
for L in LANGS: S["lang_T07"][f"M1/{L}"] = lang_metrics(lambda s: f"ml_en_s{s}", "t07", L); S["lang_T07"][f"M2/{L}"] = lang_metrics(lambda s: f"ml_mixed_s{s}", "t07", L)
for L in ["hi", "bn"]: S["lang_T07"][f"M3/{L}"] = lang_metrics(lambda s: f"ml_en_s{s}", "m3t07", L)
json.dump(S, open(f"{RES}/summary.json", "w"), indent=1)
if S["lang_T07"].get("M1/en") and S["lang_T07"].get("M2/bn") and S["lang_T07"].get("M3/bn"):
    lines = []; last = None
    for mod, lang in [("M1", "en"), ("M1", "hi"), ("M1", "bn"), ("M3", "hi"), ("M3", "bn"), ("M2", "en"), ("M2", "hi"), ("M2", "bn")]:
        d = S["lang_T07"].get(f"{mod}/{lang}")
        if not d: continue
        if last and mod != last: lines.append(r"\midrule")
        lines.append(lrow(mod if mod != last else "", LANG_LAB[lang], d, None)); last = mod
    write("tab_lang_T07", "\\textbf{Model} & \\textbf{Prompt} & \\textbf{NLL} & \\textbf{Entropy} & \\textbf{FID}$\\downarrow$ & \\textbf{CLIP}$\\uparrow$ & \\textbf{Recall}$\\uparrow$", lines, "@{}llccccc@{}")
else:
    open(f"{TAB}/tab_lang_T07.tex", "w").write("\\textbf{[pending: experiments still running]}\n")

# ---------------- second translation system for the test prompts (NLLB-200 distilled 1.3B; training captions and the models are unchanged)
S["lang_alt"] = {}
for L in ["hi", "bn"]:
    S["lang_alt"][f"M1/{L}"] = lang_metrics(lambda s: f"ml_en_s{s}", "alt", L); S["lang_alt"][f"M2/{L}"] = lang_metrics(lambda s: f"ml_mixed_s{s}", "alt", L); S["lang_alt"][f"M3/{L}"] = lang_metrics(lambda s: f"ml_en_s{s}", "m3alt", L)
json.dump(S, open(f"{RES}/summary.json", "w"), indent=1)
if all(S["lang_alt"].get(f"{m}/bn") for m in ("M1", "M2", "M3")):
    rows = []
    for mod, lab in [("M1", "M1 zero-shot"), ("M3", "M3 translate-back"), ("M2", "M2 mixed-language")]:
        for L in ["hi", "bn"]:
            a, b = S["lang"][f"{mod}/{L}"], S["lang_alt"][f"{mod}/{L}"]
            rows.append(f"{lab} & {LANG_LAB[L]} & {fmt(a['attr_recall'], 3)} & {fmt(b['attr_recall'], 3)} & {fmt(a['fid'], 1)} & {fmt(b['fid'], 1)} \\\\")
    write("tab_alt", "Model & Prompt & \\multicolumn{2}{c}{recall} & \\multicolumn{2}{c}{FID} \\\\\n & & main MT & second MT & main MT & second MT", rows, "@{}llcccc@{}")
else:
    open(f"{TAB}/tab_alt.tex", "w").write("\\textbf{[pending: experiments still running]}\n")
