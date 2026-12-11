"""Camera-ready analyses that need only the raw results of the submitted paper (CPU).
(1) Macro-averaged attribute recall (mean of the seven per-attribute recalls, review W4) for every condition of Tables 1 and 3.
(2) Synonym-aware round-trip retention of 'blond' (review W4: 'golden' is a synonym, not a loss).
Writes tables/numbers_cr_a.tex (macros \\crA...) and tables/tab_cr_macro.tex; the verified pipeline (build_numbers.py etc.) is untouched."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
M = {}
def mac(d): return float(np.mean([d["attr_recall_by"][a] for a in RELI]))
def pooled(d, key): return float(d[key])
KEYO = {"raster": "Raster", "random": "Random", "centre": "Centre", "mfirst": "Mfirst", "pfirst": "Pfirst", "plast": "Plast", "pshuf": "Pshuf", "pshufl": "Pshufl", "pshuf2": "Pshufb", "prand": "Prand", "prand_dyn": "Pranddyn"}
def put(k, v, d=3): M[k] = f"{v:.{d}f}"
def putsg(k, v, d=1): M[k] = f"{v:+.{d}f}".replace("-", "$-$") if round(v, d) != 0 else f"{0:.{d}f}"
# ---------- (1a) order study, T=1, three seeds (sampling stream 0 for the main orders; training seed for mean-relevance-first and the prompt-last control, as in the paper)
ORDS = [("raster", "Raster"), ("random", "Random"), ("centre", "Centre-out"), ("mfirst", "Fixed mean-relevance-first"), ("pfirst", "Prompt-first"), ("plast", "Prompt-last"),
        ("pshuf", "Prompt-shuffled (first)"), ("pshufl", "Prompt-shuffled (last)"), ("pshuf2", "Prompt-shuffled, 2nd pairing"), ("prand", "Per-image random"), ("prand_dyn", "Resampled random")]
O = {}
for o, _ in ORDS:
    ev = [order_eval(o, s) for s in SEEDS]
    if all(ev): O[o] = {"pooled": [e["attr_recall_mentioned"] for e in ev], "macro": [mac(e) for e in ev]}
rows = []
for o, lab in ORDS:
    if o not in O: continue
    pm, ps_ = ms(O[o]["pooled"]); mm, msd = ms(O[o]["macro"])
    rows.append(f"{lab} & {pm:.3f}$\\pm${ps_:.3f} & {mm:.3f}$\\pm${msd:.3f} \\\\"); put("crAMacro" + KEYO[o], mm)
# paired seed differences in macro recall: matched order minus its shuffled control (same comparisons as the paper's pooled-recall statement)
pairs = [("pfirst", "pshuf"), ("pfirst", "pshuf2"), ("plast", "pshufl")]
dm = [100 * (O[a]["macro"][i] - O[b]["macro"][i]) for a, b in pairs for i in range(3)]
dp = [100 * (O[a]["pooled"][i] - O[b]["pooled"][i]) for a, b in pairs for i in range(3)]
put("crAMacroRelMinPts", min(dm), 1); put("crAMacroRelMaxPts", max(dm), 1); M["crAMacroRelPos"] = str(sum(x > 0 for x in dm)); M["crAMacroRelN"] = str(len(dm))
putsg("crAMacroPfirstMinusRasterPts", 100 * (np.mean(O["pfirst"]["macro"]) - np.mean(O["raster"]["macro"]))); putsg("crAMacroPshufMinusRasterPts", 100 * (np.mean(O["pshuf"]["macro"]) - np.mean(O["raster"]["macro"])))
order_tab = rows
# ---------- (1b) language study, T=1, three seeds
def lm(name_fn, tag, lang):
    v = [ml_eval(name_fn(s), tag) for s in SEEDS]
    return None if not all(v) else {"pooled": [x[lang]["attr_recall"] for x in v], "macro": [mac(x[lang]) for x in v]}
KEYL = ["MoneEn", "MoneHi", "MoneBn", "MthreeHi", "MthreeBn", "MtwoEn", "MtwoHi", "MtwoBn", "Wrong", "Null"]
LC = [("M1", "English", lm(lambda s: f"ml_en_s{s}", "t1", "en")), ("M1", "Hindi (zero-shot)", lm(lambda s: f"ml_en_s{s}", "t1", "hi")), ("M1", "Bengali (zero-shot)", lm(lambda s: f"ml_en_s{s}", "t1", "bn")),
      ("M3", "Hindi$\\to$English", lm(lambda s: f"ml_en_s{s}", "m3", "hi")), ("M3", "Bengali$\\to$English", lm(lambda s: f"ml_en_s{s}", "m3", "bn")),
      ("M2", "English", lm(lambda s: f"ml_mixed_s{s}", "t1", "en")), ("M2", "Hindi", lm(lambda s: f"ml_mixed_s{s}", "t1", "hi")), ("M2", "Bengali", lm(lambda s: f"ml_mixed_s{s}", "t1", "bn")),
      ("Ref.", "wrong caption (M1)", lm(lambda s: f"ml_en_s{s}", "shuf", "en")), ("Ref.", "no text", lm(lambda s: f"ml_null_s{s}", "null", "en"))]
lang_tab = []
for (mdl, lab, d), key in zip(LC, KEYL):
    if not d: continue
    pm, ps_ = ms(d["pooled"]); mm, msd = ms(d["macro"]); lang_tab.append(f"{mdl} & {lab} & {pm:.3f}$\\pm${ps_:.3f} & {mm:.3f}$\\pm${msd:.3f} \\\\")
    put("crAMacro" + key, mm)
en, bn, hi = (np.mean(LC[i][2]["macro"]) for i in (0, 2, 1)); null_ = np.mean(LC[9][2]["macro"]); wrong = np.mean(LC[8][2]["macro"])
M["crAMacroLostBnPct"] = f"{100 * (en - bn) / (en - wrong):.0f}"; M["crAMacroLostHiPct"] = f"{100 * (en - hi) / (en - wrong):.0f}"
m2bn = np.mean(LC[7][2]["macro"]); m3bn = np.mean(LC[4][2]["macro"]); M["crAMacroLostMtwoBnPct"] = f"{100 * (en - m2bn) / (en - wrong):.0f}"; M["crAMacroLostMthreeBnPct"] = f"{100 * (en - m3bn) / (en - wrong):.0f}"
# ---------- (2) synonym-aware retention of 'blond'
caps = jload(f"{RES}/data/captions.json"); fl = attr_flags(caps); syn = {}
for L in ("hi", "bn"):
    bt = [x.lower() for x in jload(f"{RES}/data/captions_{L}2en.json")]; idx = np.where(fl["blond"])[0]
    kw = np.mean([bool(re.search("blond", bt[i])) for i in idx]); sy = np.mean([bool(re.search(r"blond|gold|yellow", bt[i])) for i in idx])
    syn[L] = {"keyword": float(kw), "keyword_or_synonym": float(sy), "n": int(len(idx))}; M[f"crARetSyn{L.capitalize()}Blond"] = f"{100 * sy:.1f}"
json.dump({"order_macro": O, "lang_macro": {f"{m}|{l}": d for m, l, d in LC if d}, "blond_synonym_retention": syn, "macros": M}, open(f"{RES}/cr_analysis.json", "w"), indent=1)
open(f"{TAB}/numbers_cr_a.tex", "w").write("% camera-ready analyses of the submitted runs (figsrc/cr_analysis.py)\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(M.items())))
open(f"{TAB}/tab_cr_macro.tex", "w").write("\\begin{tabular}{@{}lcc@{}}\n\\toprule\nOrder ($T{=}1$) & pooled recall & macro recall \\\\\n\\midrule\n" + "\n".join(order_tab) +
    "\n\\bottomrule\n\\end{tabular}\\hfill\n\\begin{tabular}{@{}llcc@{}}\n\\toprule\nModel & prompt & pooled recall & macro recall \\\\\n\\midrule\n" + "\n".join(lang_tab) + "\n\\bottomrule\n\\end{tabular}\n")
print(json.dumps(M, indent=0)); print(json.dumps(syn))
