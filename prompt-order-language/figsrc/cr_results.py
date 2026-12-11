"""Camera-ready re-runs for the reviews: tables and LaTeX macros from the server logs pulled into results_cr/logs.
  E1 (W1)  order study re-run with CAPTION-level shuffled controls (pshufc, pshuflc: one order per caption, taken from another caption), T=1 and T=0.7;
           temperature grid T in {0.5,0.6,0.7,0.8,1} on the test and the validation prompts (best temperature per order chosen on VALIDATION).
  E2 (W2)  language study re-run: attribute recall on the test prompts whose caption never occurs in training, all three seeds, 20 samples per prompt.
  E3 (W3)  decoding configurations selected on the VALIDATION prompts (cr_select.py), confirmed once on the test prompts with a paired bootstrap (cr_boot.py).
  E4 (W2)  caption-disjoint training set (every training image whose caption occurs in the test split removed).
Writes tables/numbers_cr.tex (macros \\crB...), tables/tab_cr_*.tex, tables/tab_robust_cr.tex and results_cr/cr_results.json. Missing inputs are listed and skipped.
Recall is recomputed from the per-sample probe decisions (ps_*.npz) with the caption-keyword labels of common.attr_flags and checked against the server's value."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
CR = os.environ.get("CR_DIR", ROOT + "/results_cr"); LG = CR + "/logs"; BOOT = 10000; TAB = os.environ.get("CR_TAB", TAB)   # env overrides: tests only
M, OUT, MISSING, CHECK = {}, {}, [], []
def put(k, v, d=3, sign=False):
    if v is None or (isinstance(v, float) and np.isnan(v)): return
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    if float(s) == 0: s = f"{0:.{d}f}"
    M[k] = s.replace("-", "$-$")
def J(p):
    q = f"{LG}/{p}"
    if os.path.exists(q): return jload(q)
    MISSING.append(p); return None
caps = jload(f"{RES}/data/captions.json"); sp = jload(f"{RES}/data/split.json"); te = np.array(sp["test"]); trc = set(caps[i] for i in sp["train"])
names = jload(f"{RES}/data/attr_names.json"); RI = [names.index(a) for a in RELI]; fl = attr_flags(caps)
Yall = np.stack([fl[a] for a in RELI], 1).astype(float)                      # keyword labels of every image (RELI order)
unseen_ids = np.array([i for i in te if caps[i] not in trc]); seen_ids = np.array([i for i in te if caps[i] in trc])
def ps(fname, ref_recall=None):
    q = f"{LG}/{fname}"
    if not os.path.exists(q): MISSING.append(fname); return None
    z = np.load(q); ids, pred = z["ids"].astype(int), z["pred"][:, RI].astype(float)
    if ref_recall is not None: CHECK.append((fname, abs(rec(ids, pred) - ref_recall)))
    return ids, pred
def rec(ids, pred): y = Yall[ids]; return float((pred * y).sum() / y.sum())
def keep(ids, pred, allowed): m = np.isin(ids, allowed); return ids[m], pred[m]
def per_prompt(ids, pred, prompts):
    pos = {p: k for k, p in enumerate(prompts)}; k = np.array([pos[i] for i in ids]); y = Yall[ids]
    return np.bincount(k, (pred * y).sum(1), len(prompts)), np.bincount(k, y.sum(1), len(prompts))
_CNT = {}
def counts(P):
    if P not in _CNT: _CNT[P] = np.random.default_rng(12345).multinomial(P, np.full(P, 1 / P), size=BOOT).astype(np.float64)
    return _CNT[P]
def boot_diff(pairs, prompts):
    """Paired bootstrap over prompts (the same resampled prompts for both conditions and every seed). pairs: per seed ((ids_a, pred_a), (ids_b, pred_b)).
    Returns the seed-mean difference a-b in recall points, its 95% interval and the per-seed differences."""
    C = counts(len(prompts)); obs, bs = [], []
    for A, B_ in pairs:
        ha, da = per_prompt(*A, prompts); hb, db = per_prompt(*B_, prompts)
        obs.append(100 * (ha.sum() / da.sum() - hb.sum() / db.sum())); bs.append(100 * ((C @ ha) / (C @ da) - (C @ hb) / (C @ db)))
    b = np.mean(bs, 0); return float(np.mean(obs)), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], [float(x) for x in obs]
def boot_level(runs, prompts):
    """seed-mean recall of one condition and its 95% prompt-bootstrap interval"""
    C = counts(len(prompts)); v, bs = [], []
    for r in runs: h, d = per_prompt(*r, prompts); v.append(h.sum() / d.sum()); bs.append((C @ h) / (C @ d))
    b = np.mean(bs, 0); return float(np.mean(v)), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
mac = lambda by: float(np.mean([by[a] for a in RELI]))
pm = lambda v: fmt(v, 3) if len(v) > 1 else f"{v[0]:.3f}"
def ci_txt(c, d=1): return f"[{c[0]:.{d}f}, {c[1]:.{d}f}]".replace("-", "$-$")
def sgn(v, d=1): t = f"{v:+.{d}f}"; return f"{0:.{d}f}" if float(t) == 0 else t.replace("-", "$-$")
ON = {"raster": "Raster", "pfirst": "Pfirst", "pshuf": "Pshuf", "pshufc": "Pshufc", "plast": "Plast", "pshufl": "Pshufl", "pshuflc": "Pshuflc"}
SUB = {"raster": "raster", "pfirst": "pfirst", "pshuf": "pshuf", "plast": "plast", "pshufl": "pshufl"}    # submitted runs with the same name
TT = {0.5: "_T05", 0.6: "_T06", 0.7: "_T07", 0.8: "_T08", 1.0: ""}; TV = {0.5: "_val_T05", 0.6: "_val_T06", 0.7: "_val_T07", 0.8: "_val_T08", 1.0: "_val_T10"}

# ============ E1: order study re-run with caption-level controls ============
ORDCR = [("raster", "Raster", "nothing"), ("pfirst", "Prompt-first", "own prompt"), ("pshuf", "Shuffled (first)", "other prompt, per image"),
         ("pshufc", "Shuffled (first)", "other caption, per caption"), ("plast", "Prompt-last", "own prompt"),
         ("pshufl", "Shuffled (last)", "other prompt, per image"), ("pshuflc", "Shuffled (last)", "other caption, per caption")]
E = {}; PS = {}
for o, _, _ in ORDCR:
    for tag in ("", "_T07", "_T05", "_T06", "_T08", "_val_T05", "_val_T06", "_val_T07", "_val_T08", "_val_T10"):
        ev = [J(f"eval_{o}_s{s}{tag}.json") for s in SEEDS] if (tag in ("", "_T07") or o in ("raster", "pfirst", "pshuf", "pshufc")) else None
        if ev and all(ev): E[(o, tag)] = ev
    for tag in ("", "_T07"):
        if (o, tag) in E:
            r = [ps(f"ps_eval_{o}_s{s}{tag}.npz", e["attr_recall_mentioned"]) for s, e in zip(SEEDS, E[(o, tag)])]
            if all(r): PS[(o, tag)] = r
def col(o, tag, key): return [e[key] for e in E[(o, tag)]]
rows = []
for o, lab, dep in ORDCR:
    if (o, "") not in E: continue
    t1 = E[(o, "")]; t7 = E.get((o, "_T07"))
    cells = [fmt(col(o, "", "test_nll"), 3), fmt(col(o, "", "fid"), 1), fmt(col(o, "", "clip_score"), 2), fmt(col(o, "", "attr_recall_mentioned"), 3), fmt([mac(e["attr_recall_by"]) for e in t1], 3)]
    cells += [fmt(col(o, "_T07", "fid"), 1), fmt(col(o, "_T07", "attr_recall_mentioned"), 3)] if t7 else ["--", "--"]
    rows.append(f"{lab} & {dep} & " + " & ".join(cells) + " \\\\" + ("\n\\midrule" if o in ("raster", "pshufc") else ""))
    for key, nm, d in (("test_nll", "NLL", 3), ("fid", "FID", 1), ("clip_score", "CLIP", 2), ("attr_recall_mentioned", "Rec", 3)):
        put(f"crB{ON[o]}{nm}", float(np.mean(col(o, "", key))), d)
        if t7 and key != "test_nll": put(f"crBT{ON[o]}{nm}", float(np.mean(col(o, "_T07", key))), d)
    put(f"crB{ON[o]}Macro", float(np.mean([mac(e["attr_recall_by"]) for e in t1])), 3)
if rows:
    open(f"{TAB}/tab_cr_order.tex", "w").write("\\begin{tabular}{@{}llccccccc@{}}\n\\toprule\n& & \\multicolumn{5}{c}{$T{=}1$} & \\multicolumn{2}{c}{$T{=}0.7$} \\\\\n\\cmidrule(lr){3-7}\\cmidrule(l){8-9}\n"
        "Order & depends on & NLL$\\downarrow$ & FID$\\downarrow$ & CLIP$\\uparrow$ & recall$\\uparrow$ & macro$\\uparrow$ & FID$\\downarrow$ & recall$\\uparrow$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
# reproduction of the submitted runs (same code, data, seeds and sampling stream; differences come from the re-trained tokenizer and GPU non-determinism)
rep = {}
for o, so in SUB.items():
    if (o, "") in E and all(order_eval(so, s) for s in SEEDS):
        sub_ = [order_eval(so, s) for s in SEEDS]
        rep[o] = {k: float(np.mean(col(o, "", k)) - np.mean([e[k] for e in sub_])) for k in ("test_nll", "fid", "attr_recall_mentioned", "clip_score")}
if rep:
    OUT["reproduction_rerun_minus_submitted"] = rep
    put("crBReproMaxNLL", max(abs(v["test_nll"]) for v in rep.values()), 3); put("crBReproMaxFID", max(abs(v["fid"]) for v in rep.values()), 1)
    put("crBReproMaxRecPts", 100 * max(abs(v["attr_recall_mentioned"]) for v in rep.values()), 1)
# matched order vs its controls: NLL/FID per seed, recall with a paired bootstrap over the 1,000 test prompts
def cmp_(a, b, tag, key):
    if (a, tag) not in E or (b, tag) not in E: return None
    d = [x[key] - y[key] for x, y in zip(E[(a, tag)], E[(b, tag)])]; return float(np.mean(d)), d
for tag, pre in (("", "crB"), ("_T07", "crBT")):
    for a, b, nm in (("pfirst", "pshufc", "CapFirst"), ("pfirst", "pshuf", "ImgFirst"), ("plast", "pshuflc", "CapLast"), ("plast", "pshufl", "ImgLast"),
                     ("pshufc", "pshuf", "ConsFirst"), ("pshuflc", "pshufl", "ConsLast"), ("pfirst", "raster", "PfirstRaster"), ("pshufc", "raster", "PshufcRaster")):
        if (a, tag) in PS and (b, tag) in PS:
            obs, ci, per = boot_diff(list(zip(PS[(a, tag)], PS[(b, tag)])), te)
            OUT[f"{pre}d{nm}Rec"] = {"obs_pts": obs, "ci95_pts": ci, "per_seed_pts": per}
            put(f"{pre}d{nm}RecPts", obs, 1, sign=True); put(f"{pre}d{nm}RecLo", ci[0], 1, sign=True); put(f"{pre}d{nm}RecHi", ci[1], 1, sign=True)
            put(f"{pre}d{nm}RecMinPts", min(per), 1, sign=True); put(f"{pre}d{nm}RecMaxPts", max(per), 1, sign=True); M[f"{pre}d{nm}RecNpos"] = str(sum(x > 0 for x in per))
        for key, k2, d in (("test_nll", "NLL", 3), ("fid", "FID", 1), ("clip_score", "CLIP", 2)):
            if tag == "_T07" and key == "test_nll": continue
            c = cmp_(a, b, tag, key)
            if c:
                put(f"{pre}d{nm}{k2}", c[0], d, sign=True); put(f"{pre}d{nm}{k2}Min", min(c[1]), d, sign=True); put(f"{pre}d{nm}{k2}Max", max(c[1]), d, sign=True)
                OUT[f"{pre}d{nm}{k2}"] = {"mean": c[0], "per_seed": c[1]}
# temperature grid (three seeds): best temperature per order chosen by FID on the VALIDATION prompts, reported on the test prompts
CORE = ["raster", "pfirst", "pshuf", "pshufc"]; grid = {}
for o in CORE:
    v = {t: float(np.mean(col(o, TV[t], "fid"))) for t in TV if (o, TV[t]) in E}; ts = {t: float(np.mean(col(o, TT[t], "fid"))) for t in TT if (o, TT[t]) in E}
    tr_ = {t: float(np.mean(col(o, TT[t], "attr_recall_mentioned"))) for t in TT if (o, TT[t]) in E}
    if len(v) == 5 and len(ts) == 5:
        tb = min(v, key=v.get); grid[o] = {"val_fid": v, "test_fid": ts, "test_recall": tr_, "T_val": tb, "test_fid_at_T_val": ts[tb], "T_test_oracle": min(ts, key=ts.get)}
if grid:
    OUT["temperature_grid"] = grid
    for o, g in grid.items(): put(f"crBBestT{ON[o]}T", g["T_val"], 1); put(f"crBBestT{ON[o]}FID", g["test_fid_at_T_val"], 1)
    M["crBBestTSameAsOracleN"] = str(sum(g["T_val"] == g["T_test_oracle"] for g in grid.values())); M["crBBestTN"] = str(len(grid))
    if "raster" in grid:
        for o in ("pfirst", "pshuf", "pshufc"):
            if o in grid: put(f"crBdBestT{ON[o]}FID", grid[o]["test_fid_at_T_val"] - grid["raster"]["test_fid_at_T_val"], 1, sign=True)
    rows = []
    for o in CORE:
        if o not in grid: continue
        g = grid[o]; lab = dict((x[0], x[1] + (", per caption" if x[0] == "pshufc" else (", per image" if x[0] == "pshuf" else ""))) for x in ORDCR)[o]
        rows.append(f"{lab} & " + " & ".join(("\\textbf{%.1f}" if t == g["T_val"] else "%.1f") % g["val_fid"][t] for t in sorted(TV)) + " & " +
                    " & ".join(("\\textbf{%.1f}" if t == g["T_val"] else "%.1f") % g["test_fid"][t] for t in sorted(TT)) + f" & {g['T_val']:.1f} \\\\")
    open(f"{TAB}/tab_cr_bestT.tex", "w").write("\\begin{tabular}{@{}lccccccccccc@{}}\n\\toprule\n& \\multicolumn{5}{c}{FID, validation prompts} & \\multicolumn{5}{c}{FID, test prompts} & \\\\\n"
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\nOrder & $0.5$ & $0.6$ & $0.7$ & $0.8$ & $1$ & $0.5$ & $0.6$ & $0.7$ & $0.8$ & $1$ & chosen $T$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    # recall gains of prompt-first over its controls along the temperature grid (seed means)
    if all(o in grid for o in ("pfirst", "pshuf", "pshufc", "raster")):
        gc = [100 * (grid["pfirst"]["test_recall"][t] - grid["pshufc"]["test_recall"][t]) for t in sorted(TT)]
        gi = [100 * (grid["pfirst"]["test_recall"][t] - grid["pshuf"]["test_recall"][t]) for t in sorted(TT)]
        gr = [100 * (grid["pfirst"]["test_recall"][t] - grid["raster"]["test_recall"][t]) for t in sorted(TT)]
        OUT["grid_recall_gain_pts"] = {"T": sorted(TT), "pfirst_minus_pshufc": gc, "pfirst_minus_pshuf": gi, "pfirst_minus_raster": gr}
        put("crBGridCapMinPts", min(gc), 1, sign=True); put("crBGridCapMaxPts", max(gc), 1, sign=True); put("crBGridImgMinPts", min(gi), 1, sign=True); put("crBGridImgMaxPts", max(gi), 1, sign=True)
        put("crBGridRasterMinPts", min(gr), 1, sign=True); put("crBGridRasterMaxPts", max(gr), 1, sign=True)
        # per-seed signs along the grid (H1b in the main text: "of the same sign in every seed", "exceeds raster at T=0.5 in every seed")
        ps_ = lambda a, b, t: [x["attr_recall_mentioned"] - y["attr_recall_mentioned"] for x, y in zip(E[(a, TT[t])], E[(b, TT[t])])]
        M["crBGridCapPosN"] = str(sum(d > 0 for t in TT for d in ps_("pfirst", "pshufc", t))); M["crBGridImgPosN"] = str(sum(d > 0 for t in TT for d in ps_("pfirst", "pshuf", t))); M["crBGridCmpN"] = str(len(TT) * len(SEEDS))
        M["crBGridRasterHalfPosN"] = str(sum(d > 0 for d in ps_("pfirst", "raster", 0.5)))
        put("crBGridPfirstRecHalf", grid["pfirst"]["test_recall"][0.5], 3); put("crBGridRasterRecHalf", grid["raster"]["test_recall"][0.5], 3)
        put("crBGriddFIDHalf", grid["pfirst"]["test_fid"][0.5] - grid["raster"]["test_fid"][0.5], 1, sign=True)
        rows = [f"{lab} & " + " & ".join(f"{grid[o]['test_recall'][t]:.3f}" for t in sorted(TT)) + " \\\\" for o, lab in
                (("raster", "Raster"), ("pfirst", "Prompt-first"), ("pshuf", "Shuffled, per image"), ("pshufc", "Shuffled, per caption"))]
        rows += ["\\midrule", "Prompt-first $-$ per-caption control (points) & " + " & ".join(sgn(x) for x in gc) + " \\\\", "Prompt-first $-$ per-image control (points) & " + " & ".join(sgn(x) for x in gi) + " \\\\"]
        open(f"{TAB}/tab_cr_Trecall.tex", "w").write("\\begin{tabular}{@{}lccccc@{}}\n\\toprule\nAttribute recall, test prompts & $T{=}0.5$ & $0.6$ & $0.7$ & $0.8$ & $1$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    # every seed chooses the same temperature as the three-seed mean (validation FID), for how many orders
    agree = [o for o in grid if all(min(TV, key=lambda t: E[(o, TV[t])][i]["fid"]) == grid[o]["T_val"] for i in range(len(SEEDS)))]
    M["crBBestTSeedAgreeN"] = str(len(agree))
# Table 2 (robustness) of the paper with the best-temperature row replaced by the validation-selected, three-seed values of the re-run
if grid and all(o in grid for o in ("raster", "pfirst", "pshuf")) and os.path.exists(f"{TAB}/tab_robust.tex"):
    src = open(f"{TAB}/tab_robust.tex").read().split("\n"); i = [k for k, l in enumerate(src) if l.startswith("best $T$ per order")]
    if i:
        f_ = lambda o: sgn(grid[o]["test_fid_at_T_val"] - grid["raster"]["test_fid_at_T_val"]); src[i[0]] = f"best $T$ per order (validation) & -- & {f_('pfirst')} & -- & {f_('pshuf')} \\\\"
        open(f"{TAB}/tab_robust_cr.tex", "w").write("\n".join(src))

# ============ E2: unseen-caption prompts, three seeds, 20 samples per prompt ============
LANGC = [("M1", "en", "ml_en_s{}", "unseen20", "t1"), ("M1", "hi", "ml_en_s{}", "unseen20", "t1"), ("M1", "bn", "ml_en_s{}", "unseen20", "t1"),
         ("M3", "hi", "ml_en_s{}", "m3unseen20", "m3"), ("M3", "bn", "ml_en_s{}", "m3unseen20", "m3"),
         ("M2", "en", "ml_mixed_s{}", "unseen20", "t1"), ("M2", "hi", "ml_mixed_s{}", "unseen20", "t1"), ("M2", "bn", "ml_mixed_s{}", "unseen20", "t1")]
KN = {("M1", "en"): "MoneEn", ("M1", "hi"): "MoneHi", ("M1", "bn"): "MoneBn", ("M3", "hi"): "MthreeHi", ("M3", "bn"): "MthreeBn", ("M2", "en"): "MtwoEn", ("M2", "hi"): "MtwoHi", ("M2", "bn"): "MtwoBn"}
LL = {"en": "English", "hi": "Hindi", "bn": "Bengali"}
UN, SEEN, FULL = {}, {}, {}
for mdl, lang, nm, tagu, tagf in LANGC:
    ju = [J(f"mleval_{nm.format(s)}_{tagu}.json") for s in SEEDS]; jf = [J(f"mleval_{nm.format(s)}_{tagf}.json") for s in SEEDS]
    if all(ju):
        r = [ps(f"ps_mleval_{nm.format(s)}_{tagu}_{lang}.npz", j[lang]["attr_recall"]) for s, j in zip(SEEDS, ju)]
        if all(r): UN[(mdl, lang)] = r
    if all(jf):
        FULL[(mdl, lang)] = jf
        r = [ps(f"ps_mleval_{nm.format(s)}_{tagf}_{lang}.npz", j[lang]["attr_recall"]) for s, j in zip(SEEDS, jf)]
        if all(r): SEEN[(mdl, lang)] = [keep(i_, p_, seen_ids) for i_, p_ in r]
M["crBUnN"] = str(len(unseen_ids)); M["crBSeenN"] = str(len(seen_ids))
rows = []
for (mdl, lang), r in UN.items():
    lv, ci = boot_level(r, unseen_ids); per = [rec(*x) for x in r]; put(f"crBUn{KN[(mdl, lang)]}", lv, 3); put(f"crBUn{KN[(mdl, lang)]}Lo", ci[0], 3); put(f"crBUn{KN[(mdl, lang)]}Hi", ci[1], 3)
    sv = boot_level(SEEN[(mdl, lang)], seen_ids) if (mdl, lang) in SEEN else None
    if sv: put(f"crBSeen{KN[(mdl, lang)]}", sv[0], 3)
    OUT[f"unseen_{mdl}_{lang}"] = {"recall": lv, "ci95": ci, "per_seed": per, "seen_recall": sv[0] if sv else None}
    rows.append(f"{mdl} & {LL[lang]} & {(f'{sv[0]:.3f}' if sv else '--')} & {pm(per)} & [{ci[0]:.3f}, {ci[1]:.3f}] \\\\")
for mdl, lang in (("M1", "hi"), ("M1", "bn"), ("M3", "hi"), ("M3", "bn"), ("M2", "hi"), ("M2", "bn"), ("M2", "en")):
    a_, b_ = (("M2", "en") if mdl == "M2" and lang != "en" else ("M1", "en")), (mdl, lang)   # M2 Hindi/Bengali against M2 English; M2 English, M1/M3 against M1 English
    if a_ in UN and b_ in UN:
        obs, ci, per = boot_diff(list(zip(UN[a_], UN[b_])), unseen_ids); k = f"crBUnGap{KN[b_]}"
        put(k + "Pts", obs, 1); put(k + "Lo", ci[0], 1); put(k + "Hi", ci[1], 1); put(k + "MinPts", min(per), 1); put(k + "MaxPts", max(per), 1)
        M[k + "Npos"] = str(sum(x > 0 for x in per)); OUT[k] = {"ref": "-".join(a_), "obs_pts": obs, "ci95_pts": ci, "per_seed_pts": per}
    if a_ in SEEN and b_ in SEEN:
        obs, ci, per = boot_diff(list(zip(SEEN[a_], SEEN[b_])), seen_ids); k = f"crBSeenGap{KN[b_]}"
        put(k + "Pts", obs, 1); put(k + "Lo", ci[0], 1); put(k + "Hi", ci[1], 1); OUT[k] = {"ref": "-".join(a_), "obs_pts": obs, "ci95_pts": ci, "per_seed_pts": per}
if rows:
    open(f"{TAB}/tab_cr_unseen.tex", "w").write("\\begin{tabular}{@{}llccc@{}}\n\\toprule\n& & seen captions & \\multicolumn{2}{c}{unseen captions ($20$ samples per prompt)} \\\\\n\\cmidrule(l){4-5}\n"
        f"Model & prompt & recall ($n{{=}}{len(seen_ids)}$) & recall ($n{{=}}{len(unseen_ids)}$), mean$\\pm$std & $95\\%$ interval (prompts) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ============ E4: caption-disjoint training set ============
DJ = [("M1", "en", "ml_en_disj_s{}", "t1", "ml_en_s{}", "t1"), ("M1", "hi", "ml_en_disj_s{}", "t1", "ml_en_s{}", "t1"), ("M1", "bn", "ml_en_disj_s{}", "t1", "ml_en_s{}", "t1"),
      ("M3", "hi", "ml_en_disj_s{}", "m3", "ml_en_s{}", "m3"), ("M3", "bn", "ml_en_disj_s{}", "m3", "ml_en_s{}", "m3"),
      ("M2", "en", "ml_mixed_disj_s{}", "t1", "ml_mixed_s{}", "t1"), ("M2", "hi", "ml_mixed_disj_s{}", "t1", "ml_mixed_s{}", "t1"), ("M2", "bn", "ml_mixed_disj_s{}", "t1", "ml_mixed_s{}", "t1")]
rows = []; DJR = {}
for mdl, lang, nm, tg, nf, tf in DJ:
    jd = [J(f"mleval_{nm.format(s)}_{tg}.json") for s in SEEDS]; jf = [J(f"mleval_{nf.format(s)}_{tf}.json") for s in SEEDS]
    if not all(jd): continue
    d = {k: [j[lang][k] for j in jd] for k in ("nll", "fid", "clip_score_en", "attr_recall")}; d["macro"] = [mac(j[lang]["attr_recall_by"]) for j in jd]; DJR[(mdl, lang)] = d
    full = [j[lang]["attr_recall"] for j in jf] if all(jf) else None
    for k, nmk, dg in (("nll", "NLL", 3), ("fid", "FID", 1), ("attr_recall", "Rec", 3), ("clip_score_en", "CLIP", 2)): put(f"crBDisj{KN[(mdl, lang)]}{nmk}", float(np.mean(d[k])), dg)
    rows.append(f"{mdl} & {LL[lang]} & {fmt(d['nll'], 3)} & {fmt(d['fid'], 1)} & {fmt(d['clip_score_en'], 2)} & {fmt(d['attr_recall'], 3)} & {(fmt(full, 3) if full else '--')} \\\\")
for mdl, lang in (("M1", "hi"), ("M1", "bn"), ("M3", "hi"), ("M3", "bn"), ("M2", "hi"), ("M2", "bn")):
    ref = ("M1", "en") if mdl in ("M1", "M3") else ("M2", "en")
    if ref in DJR and (mdl, lang) in DJR:
        g = [100 * (x - y) for x, y in zip(DJR[ref]["attr_recall"], DJR[(mdl, lang)]["attr_recall"])]; k = f"crBDisjGap{KN[(mdl, lang)]}"
        put(k + "Pts", float(np.mean(g)), 1); put(k + "MinPts", min(g), 1); put(k + "MaxPts", max(g), 1); OUT[k] = {"ref": "-".join(ref), "per_seed_pts": g}
# paired bootstrap over the 1,000 test prompts for the gaps of the caption-disjoint models (per-sample files of the same runs)
DJP = {}
for mdl, lang, nm, tg, nf, tf in DJ:
    if (mdl, lang) in DJR:
        r = [ps(f"ps_mleval_{nm.format(s)}_{tg}_{lang}.npz", J(f"mleval_{nm.format(s)}_{tg}.json")[lang]["attr_recall"]) for s in SEEDS]
        if all(r): DJP[(mdl, lang)] = r
for mdl, lang in (("M1", "hi"), ("M1", "bn"), ("M3", "hi"), ("M3", "bn"), ("M2", "hi"), ("M2", "bn")):
    ref = ("M1", "en") if mdl in ("M1", "M3") else ("M2", "en")
    if ref in DJP and (mdl, lang) in DJP:
        obs, ci, per = boot_diff(list(zip(DJP[ref], DJP[(mdl, lang)])), te); k = f"crBDisjGap{KN[(mdl, lang)]}"
        put(k + "Lo", ci[0], 1); put(k + "Hi", ci[1], 1); OUT[k]["ci95_pts"] = ci
# the caption-disjoint M1 has seen none of the test captions: its gaps on the two subsets (seen / unseen by the FULL training split) separate a property of the prompts from memorisation
for lang in ("hi", "bn"):
    if ("M1", "en") in DJP and ("M1", lang) in DJP:
        for sub, ids in (("Seen", seen_ids), ("Un", unseen_ids)):
            obs, ci, per = boot_diff([(keep(*a, ids), keep(*b, ids)) for a, b in zip(DJP[("M1", "en")], DJP[("M1", lang)])], ids); k = f"crBDisjSub{KN[('M1', lang)]}{sub}"
            put(k + "Pts", obs, 1); put(k + "Lo", ci[0], 1); put(k + "Hi", ci[1], 1); OUT[k] = {"obs_pts": obs, "ci95_pts": ci, "per_seed_pts": per}
if ("M1", "en") in DJP:
    for sub, ids in (("Seen", seen_ids), ("Un", unseen_ids)): put(f"crBDisjSubMoneEn{sub}Rec", float(np.mean([rec(*keep(*r, ids)) for r in DJP[("M1", "en")]])), 3)
if ("M1", "en") in DJR and ("M2", "en") in DJR:
    put("crBDisjMtwoEnMinusMoneEnPts", 100 * (np.mean(DJR[("M2", "en")]["attr_recall"]) - np.mean(DJR[("M1", "en")]["attr_recall"])), 1, sign=True)
    put("crBDisjMtwoEnCostPts", 100 * (np.mean(DJR[("M1", "en")]["attr_recall"]) - np.mean(DJR[("M2", "en")]["attr_recall"])), 1)   # M1 minus M2 in English
# the same gaps for the models trained on the full training set (re-run, test prompts), for comparison with the caption-disjoint ones
FR = {(mdl, lang): [j[lang]["attr_recall"] for j in FULL[(mdl, lang)]] for mdl, lang, *_ in LANGC if (mdl, lang) in FULL}
for (mdl, lang), v in FR.items(): put(f"crBFull{KN[(mdl, lang)]}Rec", float(np.mean(v)), 3)
for mdl, lang in (("M1", "hi"), ("M1", "bn"), ("M3", "hi"), ("M3", "bn"), ("M2", "hi"), ("M2", "bn")):
    ref = ("M1", "en") if mdl in ("M1", "M3") else ("M2", "en")
    if ref in FR and (mdl, lang) in FR: put(f"crBFullGap{KN[(mdl, lang)]}Pts", 100 * (np.mean(FR[ref]) - np.mean(FR[(mdl, lang)])), 1)
if ("M1", "en") in FR and ("M2", "en") in FR: put("crBFullMtwoEnCostPts", 100 * (np.mean(FR[("M1", "en")]) - np.mean(FR[("M2", "en")])), 1)
lg_ = [f"{LG}/ar_ml_en_disj_{s}.log" for s in SEEDS]
for p in lg_:
    if os.path.exists(p):
        t_ = re.findall(r"caption-disjoint train size (\d+)", open(p).read())
        if t_: M["crBDisjTrainN"] = f"{int(t_[0]):,}".replace(",", "{,}")
if rows:
    open(f"{TAB}/tab_cr_disj.tex", "w").write("\\begin{tabular}{@{}llccccc@{}}\n\\toprule\n& & \\multicolumn{4}{c}{caption-disjoint training set} & full training set \\\\\n\\cmidrule(lr){3-6}\\cmidrule(l){7-7}\n"
        "Model & prompt & NLL$\\downarrow$ & FID$\\downarrow$ & CLIP$\\uparrow$ & recall$\\uparrow$ & recall$\\uparrow$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ============ E3: decoding selected on the validation prompts, confirmed on the test prompts ============
sel = J("cr_selection.json"); bo = J("cr_boot.json")
def cfg_txt(c):
    if c.startswith("f"): return f"$T{{=}}{int(c[1:]) / 10:.1f}$"
    ADA = {"aA": (2.5, 3, 0.6), "aB": (2.5, 3, 0.4), "aC": (4, 3, 0.4), "a1.0_0.1": (1, 3, 0.1), "a2.5_0.1": (2.5, 3, 0.1), "a1.0_0.2": (1, 3, 0.2), "a2.5_0.2": (2.5, 3, 0.2),
           "a1.0_0.3": (1, 3, 0.3), "a2.5_0.3": (2.5, 3, 0.3), "a1.0_0.4": (1, 3, 0.4), "a2.5_0.2_1.5": (2.5, 1.5, 0.2), "a2.5_0.2_6": (2.5, 6, 0.2), "a1.0_0.2_1.5": (1, 1.5, 0.2), "a1.0_0.2_6": (1, 6, 0.2)}
    t0, al, th = ADA[c]; return f"$({t0:g}, {al:g}, {th:g})$"
if sel:
    bf, ba = sel["best_fixed"], sel["best_adaptive"]; C_ = sel["configs"]; OUT["selection"] = {"best_fixed": bf, "best_adaptive": ba}
    put("crBSelFixT", int(bf[1:]) / 10, 1); M["crBSelAdaCfg"] = cfg_txt(ba); put("crBSelAdaMeanT", C_[ba]["mean_T"], 2)
    put("crBSelValFidFix", C_[bf]["mean_fid"], 1); put("crBSelValFidAda", C_[ba]["mean_fid"], 1); put("crBSelValdFID", C_[ba]["mean_fid"] - C_[bf]["mean_fid"], 1, sign=True)
    rows = []
    VJ = {c: [J(f"mleval_ml_en_s{s}_val_{c}.json") for s in SEEDS] for c in C_}   # per-language recall of every configuration (validation, mean over the seeds)
    def vrec(c, l): return f"{np.mean([j[l]['attr_recall'] for j in VJ[c]]):.3f}" if all(VJ[c]) else "--"
    def vfid(c, l): return f"{np.mean([j[l]['fid'] for j in VJ[c]]):.1f}" if all(VJ[c]) else "--"
    for c in sorted(C_, key=lambda c: (not c.startswith("f"), C_[c]["mean_T"])):
        b = "\\textbf{%s}" if c in (bf, ba) else "%s"
        rows.append(("fixed" if c.startswith("f") else "adaptive") + f" & {cfg_txt(c)} & {C_[c]['mean_T']:.2f}" + "".join(f" & {vfid(c, l)}" for l in ("en", "hi", "bn")) + " & " + b % f"{C_[c]['mean_fid']:.1f}"
                    + "".join(f" & {vrec(c, l)}" for l in ("en", "hi", "bn")) + " \\\\")
    M["crBSelNFix"] = str(sum(c.startswith("f") for c in C_)); M["crBSelNAda"] = str(sum(c.startswith("a") for c in C_))
    vj = {c: [J(f"mleval_ml_en_s{s}_val_{c}.json") for s in SEEDS] for c in C_ if c.startswith("f")}   # recall range over the fixed temperatures, per language (validation, seed means)
    if all(all(v) for v in vj.values()):
        for l in ("en", "hi", "bn"):
            r_ = [float(np.mean([j[l]["attr_recall"] for j in v])) for v in vj.values()]; put(f"crBVal{LL[l][:2]}RecMin", min(r_), 3); put(f"crBVal{LL[l][:2]}RecMax", max(r_), 3)
        OUT["val_fixed_recall_by_lang"] = {l: {c: float(np.mean([j[l]["attr_recall"] for j in v])) for c, v in vj.items()} for l in ("en", "hi", "bn")}
    open(f"{TAB}/tab_cr_valsweep.tex", "w").write("\\begin{tabular}{@{}llc cccc ccc@{}}\n\\toprule\n& & & \\multicolumn{4}{c}{FID$\\downarrow$} & \\multicolumn{3}{c}{recall$\\uparrow$} \\\\\n\\cmidrule(lr){4-7}\\cmidrule(l){8-10}\n"
        "Rule & $T$ or $(T_0,\\alpha,\\theta)$ & mean $T$ & English & Hindi & Bengali & mean & English & Hindi & Bengali \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
cf = [J(f"mleval_ml_en_s{s}_cfixcr.json") for s in SEEDS]; ca = [J(f"mleval_ml_en_s{s}_cadacr.json") for s in SEEDS]
if all(cf) and all(ca):
    L3 = ("en", "hi", "bn"); ffix = [np.mean([j[l]["fid"] for l in L3]) for j in cf]; fada = [np.mean([j[l]["fid"] for l in L3]) for j in ca]
    put("crBConfFidFix", float(np.mean(ffix)), 1); put("crBConfFidAda", float(np.mean(fada)), 1)
    dd = [a - b for a, b in zip(fada, ffix)]; put("crBConfdFIDMin", min(dd), 1, sign=True); put("crBConfdFIDMax", max(dd), 1, sign=True); M["crBConfdFIDNneg"] = str(sum(x < 0 for x in dd))
    for l in L3:
        put(f"crBConf{LL[l][:2]}RecFix", float(np.mean([j[l]["attr_recall"] for j in cf])), 3); put(f"crBConf{LL[l][:2]}RecAda", float(np.mean([j[l]["attr_recall"] for j in ca])), 3)
        put(f"crBConf{LL[l][:2]}FidFix", float(np.mean([j[l]["fid"] for j in cf])), 1); put(f"crBConf{LL[l][:2]}FidAda", float(np.mean([j[l]["fid"] for j in ca])), 1)
    put("crBConfMeanTAda", float(np.mean([j[l]["mean_T"] for j in ca for l in L3])), 2)
    OUT["confirmation"] = {"fid_fixed_by_seed": ffix, "fid_adaptive_by_seed": fada}
    rows = []
    for s, a_, b_ in zip(SEEDS, cf, ca):
        db = bo["dFID_langmean_by_seed"][str(s)] if bo else None
        rows.append(f"{s} & " + " & ".join(f"{a_[l]['fid']:.1f} / {b_[l]['fid']:.1f}" for l in L3) + f" & {sgn(np.mean([b_[l]['fid'] - a_[l]['fid'] for l in L3]), 2)}" + (f" {ci_txt(db['ci95'], 2)}" if db else "") + " \\\\")   # two decimals: the differences are a few tenths, and one decimal would print bounds of -0.02 and -0.04 as "-0.0"
    if bo:
        g = bo["dFID_langmean_seedmean"]; rows.append("mean & " + " & ".join(f"{np.mean([j[l]['fid'] for j in cf]):.1f} / {np.mean([j[l]['fid'] for j in ca]):.1f}" for l in L3) + f" & {sgn(g['obs'], 2)} {ci_txt(g['ci95'], 2)} \\\\")
    # recall block: the text cites the recall differences and their intervals, so the table shows them too
    rr = ["\\midrule\n\\multicolumn{5}{@{}l}{\\emph{recall$\\uparrow$, fixed / adaptive}} \\\\"]
    for s, a_, b_ in zip(SEEDS, cf, ca): rr.append(f"{s} & " + " & ".join(f"{a_[l]['attr_recall']:.3f} / {b_[l]['attr_recall']:.3f}" for l in L3) + " & \\\\")
    rr.append("mean & " + " & ".join(f"{np.mean([j[l]['attr_recall'] for j in cf]):.3f} / {np.mean([j[l]['attr_recall'] for j in ca]):.3f}" for l in L3) + " & \\\\")
    if bo:
        rb = bo["dRecall_seedmean_by_lang"]; rr.append("$\\Delta$, points & " + " & ".join(f"{sgn(100 * rb[l]['obs'])} {ci_txt([100 * x for x in rb[l]['ci95']])}" for l in L3) + " & \\\\")
    open(f"{TAB}/tab_cr_confirm.tex", "w").write("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n"
        "Seed & English & Hindi & Bengali & mean of languages \\\\\n\\midrule\n"
        "\\multicolumn{5}{@{}l}{\\emph{FID$\\downarrow$, fixed / adaptive; last column: adaptive $-$ fixed}} \\\\\n" + "\n".join(rows) + "\n" + "\n".join(rr) + "\n\\bottomrule\n\\end{tabular}\n")
if bo:
    g = bo["dFID_langmean_seedmean"]; put("crBConfdFID", g["obs"], 1, sign=True); put("crBConfdFIDLo", g["ci95"][0], 1, sign=True); put("crBConfdFIDHi", g["ci95"][1], 1, sign=True)
    put("crBConfdFIDShareNegPct", 100 * g["share_resamples_below_0"], 0); OUT["boot"] = bo
    put("crBConfGainFID", -g["obs"], 1); put("crBConfGainFIDLo", -g["ci95"][1], 1, sign=True); put("crBConfGainFIDHi", -g["ci95"][0], 1, sign=True)   # gain = FID(fixed) - FID(adaptive)
    for l in ("en", "hi", "bn"):
        r_ = bo["dRecall_seedmean_by_lang"][l]; put(f"crBConfdRec{LL[l][:2]}Pts", 100 * r_["obs"], 1, sign=True); put(f"crBConfdRec{LL[l][:2]}Lo", 100 * r_["ci95"][0], 1, sign=True); put(f"crBConfdRec{LL[l][:2]}Hi", 100 * r_["ci95"][1], 1, sign=True)

# ============ set-up of the re-run: tokenizer, dataset revision, control self-test ============
if os.path.exists(f"{LG}/vqvae.log"):
    t_ = re.findall(r"TEST_MSE\s+([0-9.]+)", open(f"{LG}/vqvae.log").read()); u_ = re.findall(r"final usage (\d+) / (\d+)", open(f"{LG}/vqvae.log").read())
    if t_: put("crBVqMse", float(t_[-1]), 3)
    if u_: M["crBVqUsed"] = u_[-1][0]
vq = J("vq_fid.json")
if os.path.exists(f"{LG}/prep_eval.log"):   # probe of the re-trained tokenizer: do the same seven attributes pass the paper's recall threshold (0.43)?
    m_ = re.search(r"probe test recall (\{.*?\})", open(f"{LG}/prep_eval.log").read())
    if m_:
        pr_ = json.loads(m_.group(1).replace("'", '"')); OUT["probe_recall_rerun"] = pr_
        put("crBProbeMinSeven", min(pr_[a] for a in RELI), 2); put("crBProbeMaxOther", max(v for a, v in pr_.items() if a not in RELI), 2)
        M["crBProbeSameSeven"] = "yes" if min(pr_[a] for a in RELI) >= 0.43 > max(v for a, v in pr_.items() if a not in RELI) else "no"
if vq: put("crBVqFid", vq["fid_recon_5000"], 1); put("crBVqFidRealOther", vq["fid_real_other_5000"], 1)
if os.path.exists(f"{LG}/dataset_revision.txt"): M["crBDataRev"] = open(f"{LG}/dataset_revision.txt").read().strip()[:12]
if os.path.exists(f"{LG}/prep_check.log"):
    pc = open(f"{LG}/prep_check.log").read()
    m_ = re.search(r"prompt-first (\d+) caption-shuffled (\d+) image-shuffled (\d+) \| captions with >1 order under the image-level control: (\d+)", pc)
    if m_:
        for k_, v_ in zip(("crBOrdersPfirst", "crBOrdersCap", "crBOrdersImg", "crBCapsMultiOrderImg"), m_.groups()): M[k_] = f"{int(v_):,}".replace(",", "{,}")
    m_ = re.search(r"captions keeping their own order: (\d+) (\d+) of (\d+)", pc)
    if m_: M["crBCapsOwnOrder"] = m_.group(1); M["crBCapsN"] = f"{int(m_.group(3)):,}".replace(",", "{,}")
    OUT["prep_check"] = pc
# compute of the queued camera-ready jobs, from the worker log (times of day only: a time more than an hour before the previous line means the next day)
if os.path.exists(f"{LG}/worker.log"):
    day_, prev_, st_, du_, t0_, t1_, iv_ = 0, None, {}, {}, None, None, {}
    for l_ in open(f"{LG}/worker.log").read().splitlines():
        m_ = re.match(r"\[(\d\d):(\d\d):(\d\d)\] gpu(\d)/w(\d) (start|done) (\S+)(?: rc=(\d+))?", l_)
        if not m_: continue
        t_ = int(m_[1]) * 3600 + int(m_[2]) * 60 + int(m_[3])
        if prev_ is not None and t_ < prev_ - 3600: day_ += 1
        prev_ = t_; T_ = t_ + 86400 * day_; t0_ = T_ if t0_ is None else t0_; t1_ = T_; k_ = (m_[4], m_[5], m_[7])
        if m_[6] == "start": st_[k_] = T_
        elif k_ in st_:
            s0_ = st_.pop(k_); iv_.setdefault(m_[4], []).append((s0_, T_))
            if m_[8] == "0": du_[m_[7]] = T_ - s0_
    trn = [n for n in du_ if n.split("_")[1] == "tr"]
    M["crBJobsTrain"] = str(len(trn)); M["crBJobsTrainOrd"] = str(sum("_ml_" not in n for n in trn)); M["crBJobsTrainDisj"] = str(sum(n.endswith("_disj") or "_disj_" in n for n in trn))
    M["crBJobsTrainLang"] = str(len(trn) - int(M["crBJobsTrainOrd"]) - int(M["crBJobsTrainDisj"])); M["crBJobsOther"] = str(len(du_) - len(trn))
    def busy_(v):   # length of the union of the job intervals of one GPU: time in which the card ran at least one job (a job waiting for the GPU lock overlaps the running one)
        v = sorted(v); u, (a0, b0) = 0, v[0]
        for a1, b1 in v[1:]:
            if a1 > b0: u += b0 - a0; a0, b0 = a1, b1
            else: b0 = max(b0, b1)
        return u + b0 - a0
    put("crBGpuHours", sum(busy_(v) for v in iv_.values()) / 3600, 0); put("crBWallHours", (t1_ - t0_) / 3600, 1)
    M["crBGpus"] = str(len(set(re.findall(r"\] gpu(\d)/w", open(f"{LG}/worker.log").read()))))   # GPUs the workers ran on

# ============ output ============
bad = [(f, d) for f, d in CHECK if d > 1e-4]
if bad: print("RECALL CHECK FAILED (label mismatch with the server):", bad[:5]); sys.exit(1)
OUT["recall_check"] = {"files": len(CHECK), "max_abs_diff": max([d for _, d in CHECK], default=None)}
os.makedirs(CR, exist_ok=True); json.dump({"macros": M, "results": OUT, "missing": sorted(set(MISSING))}, open(f"{CR}/cr_results.json", "w"), indent=1)
open(f"{TAB}/numbers_cr.tex", "w").write("% camera-ready re-runs (figsrc/cr_results.py, from results_cr/logs)\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(M.items())))
print(f"{len(M)} macros | recall check on {len(CHECK)} files, max |diff| {OUT['recall_check']['max_abs_diff']} | missing inputs: {len(set(MISSING))}")
for k in ("crBdCapFirstRecPts", "crBdImgFirstRecPts", "crBdConsFirstRecPts", "crBTdCapFirstRecPts", "crBdCapFirstNLL", "crBdCapFirstFID", "crBUnGapMoneHiPts", "crBUnGapMoneBnPts", "crBConfdFID", "crBdBestTPfirstFID"):
    if k in M: print(" ", k, M[k])
