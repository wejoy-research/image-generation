"""Generate tables/numbers.tex: LaTeX macros for every number quoted in the text, abstract and supplement (so text cannot drift from results).
Macro names use letters only: ord<Order><Metric> (T=1, mean over seeds), ordT<Order><Metric> (T=0.7, seed 42), lang<Model><Lang><Metric>, delta*, ref*."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
S = jload(f"{RES}/summary.json"); M = {}
def put(name, val, d=3, pct=False, sign=False):
    if val is None or (isinstance(val, float) and np.isnan(val)): return
    s = f"{val:+.{d}f}" if sign else f"{val:.{d}f}"
    if float(s) == 0: s = f"{0:.{d}f}"          # no signed zeros ("-0.0", "+0.0")
    s = s.replace("-", "$-$") if "-" in s else s
    M[name] = s
mean = lambda v: float(np.mean(v)); sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
ON = {"raster": "Raster", "random": "Random", "centre": "Centre", "pfirst": "Pfirst", "plast": "Plast", "pshuf": "Pshuf", "pshuf2": "Pshufb", "prand": "Prand", "prand_dyn": "Pranddyn", "mfirst": "Mfirst", "pshufl": "Pshufl"}
# order study: add per-image-random runs if present
for o in ["pshuf2", "prand", "prand_dyn"]:
    rs = [order_eval(o, s) for s in SEEDS]; rs = [r for r in rs if r]
    if rs: S["order"][o] = {m: [r[m] for r in rs] for m in ["test_nll", "test_acc", "fid", "clip_score", "attr_recall_mentioned"]}
    r7 = order_eval(o, 42, "_T07")
    if r7: S["order_T07"][o] = {m: [r7[m]] for m in ["test_nll", "test_acc", "fid", "clip_score", "attr_recall_mentioned"]}
MK = {"test_nll": ("NLL", 3), "test_acc": ("Acc", 2), "fid": ("FID", 1), "clip_score": ("CLIP", 2), "attr_recall_mentioned": ("Rec", 3)}
for o, d in S["order"].items():
    for m, (n, dg) in MK.items(): put(f"ord{ON[o]}{n}", mean(d[m]) * (100 if m == "test_acc" else 1), dg); put(f"ord{ON[o]}{n}Sd", sd(d[m]) * (100 if m == "test_acc" else 1), dg)
for o, d in S["order_T07"].items():
    for m, (n, dg) in MK.items(): put(f"ordT{ON[o]}{n}", mean(d[m]) * (100 if m == "test_acc" else 1), dg)
# order deltas vs raster
for o in S["order"]:
    if o != "raster":
        put(f"dord{ON[o]}NLL", mean(S["order"][o]["test_nll"]) - mean(S["order"]["raster"]["test_nll"]), 3, sign=True); put(f"dord{ON[o]}FID", mean(S["order"][o]["fid"]) - mean(S["order"]["raster"]["fid"]), 1, sign=True)
for o in S["order_T07"]:
    if o != "raster": put(f"dordT{ON[o]}FID", mean(S["order_T07"][o]["fid"]) - mean(S["order_T07"]["raster"]["fid"]), 1, sign=True)
# matched vs shuffled
for o in ["pfirst", "plast"]:
    ctl_ = "pshufl" if (o == "plast" and "pshufl" in S["order"]) else "pshuf"     # prompt-last is compared with its own control (prompt-last order of another prompt)
    put(f"dmatch{ON[o]}CLIP", mean(S["order"][o]["clip_score"]) - mean(S["order"][ctl_]["clip_score"]), 2, sign=True)
    put(f"dmatch{ON[o]}Rec", 100 * (mean(S["order"][o]["attr_recall_mentioned"]) - mean(S["order"][ctl_]["attr_recall_mentioned"])), 1, sign=True)
    if o in S["order_T07"] and "pshuf" in S["order_T07"]:
        put(f"dmatchT{ON[o]}CLIP", mean(S["order_T07"][o]["clip_score"]) - mean(S["order_T07"]["pshuf"]["clip_score"]), 2, sign=True); put(f"dmatchT{ON[o]}Rec", 100 * (mean(S["order_T07"][o]["attr_recall_mentioned"]) - mean(S["order_T07"]["pshuf"]["attr_recall_mentioned"])), 1, sign=True)
for o in ["pfirst", "plast"]:
    if o in S["order"] and "pshuf" in S["order"]:
        for m, nm in (("clip_score", "CLIP"), ("attr_recall_mentioned", "Rec")):
            a_, b_ = S["order"][o][m], S["order"]["pshuf"][m]; put(f"rmatch{ON[o]}{nm}", abs(mean(a_) - mean(b_)) / max(sd(a_), sd(b_), 1e-9), 0)
# per-attribute matched-minus-shuffled recall differences (order study, T=1, 3 seeds)
def attr_mean(o, a):
    rs = [order_eval(o, sd) for sd in SEEDS]; rs = [r for r in rs if r]; return float(np.mean([r["attr_recall_by"][a] for r in rs])) if rs else None
for o in ("pfirst", "plast"):
    for a in RELI:
        x, y = attr_mean(o, a), attr_mean("pshufl" if (o == "plast" and attr_mean("pshufl", a) is not None) else "pshuf", a)
        if x is not None and y is not None: put(f"gain{ON[o]}{a.capitalize()}", x - y, 2, sign=True)
if os.path.exists(f"{RES}/order_variability.json"):
    v = jload(f"{RES}/order_variability.json"); put("ordVarMeanRho", v["mean_pairwise_spearman"], 2); put("ordVarPlow", v["p5"], 2); put("ordVarPhigh", v["p95"], 2); put("ordVarIndex", 1 - v["mean_pairwise_spearman"], 2)
# language study
MN = {"M1": "Mone", "M2": "Mtwo", "M3": "Mthree"}; LK = {"en": "En", "hi": "Hi", "bn": "Bn"}
LMK = {"test_nll": ("NLL", 3), "entropy": ("Ent", 3), "fid": ("FID", 1), "clip_score_en": ("CLIP", 2), "attr_recall": ("Rec", 3), "acc": ("Acc", 4)}
for k, d in S["lang"].items():
    if not d: continue
    mod, L = k.split("/")
    for m, (n, dg) in LMK.items(): put(f"lang{MN[mod]}{LK[L]}{n}", mean(d[m]), dg); put(f"lang{MN[mod]}{LK[L]}{n}Sd", sd(d[m]), dg)
    put(f"lang{MN[mod]}{LK[L]}RecR", mean(d["attr_recall"]), 2)
    for a in RELI: put(f"lang{MN[mod]}{LK[L]}Rec{a.capitalize()}", mean(d["by"][a]), 2)
    if k not in ("M1/en",) and S["lang"].get("M1/en") and mod in ("M1", "M3", "M2"):
        b = S["lang"]["M1/en"]
        put(f"dlang{MN[mod]}{LK[L]}NLL", mean(d["test_nll"]) - mean(b["test_nll"]), 3, sign=True); put(f"dlang{MN[mod]}{LK[L]}Ent", mean(d["entropy"]) - mean(b["entropy"]), 3, sign=True)
        put(f"dlang{MN[mod]}{LK[L]}FID", mean(d["fid"]) - mean(b["fid"]), 1, sign=True); put(f"dlang{MN[mod]}{LK[L]}Rec", mean(d["attr_recall"]) - mean(b["attr_recall"]), 3, sign=True)
        put(f"dlang{MN[mod]}{LK[L]}RecPts", 100 * (mean(d["attr_recall"]) - mean(b["attr_recall"])), 1, sign=True); put(f"dlang{MN[mod]}{LK[L]}CLIP", mean(d["clip_score_en"]) - mean(b["clip_score_en"]), 2, sign=True)
        put(f"dlang{MN[mod]}{LK[L]}RecPtsAbs", abs(100 * (mean(d["attr_recall"]) - mean(b["attr_recall"]))), 1)
for L in ("hi", "bn"):
    if S["lang"].get("M1/en") and S["lang"].get(f"M1/{L}") and S["lang"].get(f"M3/{L}"):
        e, z, t = (mean(S["lang"][k]["attr_recall"]) for k in ("M1/en", f"M1/{L}", f"M3/{L}")); put(f"retRecovered{LK[L]}Pct", 100 * (t - z) / (e - z), 0)
for key, nm in [("shuffled_prompt", "Shuf"), ("null_text", "Null")]:
    d = S["ref"].get(key)
    if d:
        for m, (n, dg) in LMK.items(): put(f"ref{nm}{n}", mean(d[m]), dg)
        if S["lang"].get("M1/en"): put(f"ref{nm}NLLGain", mean(d["test_nll"]) - mean(S["lang"]["M1/en"]["test_nll"]), 3, sign=True); put(f"ref{nm}NLLBenefit", abs(mean(d["test_nll"]) - mean(S["lang"]["M1/en"]["test_nll"])), 3)
# costs relative to the value of the text (null-model NLL minus M1-English NLL, test set)
if S["ref"].get("null_text") and S["lang"].get("M1/en"):
    ben = mean(S["ref"]["null_text"]["test_nll"]) - mean(S["lang"]["M1/en"]["test_nll"]); put("refBenefit", ben, 3)
    for mod in ("M1", "M2", "M3"):
        for L in ("hi", "bn"):
            d = S["lang"].get(f"{mod}/{L}")
            if d: put(f"refCost{MN[mod]}{LK[L]}Pct", 100 * (mean(d["test_nll"]) - mean(S["lang"]["M1/en"]["test_nll"])) / ben, 0); put(f"refCost{MN[mod]}{LK[L]}Mult", (mean(d["test_nll"]) - mean(S["lang"]["M1/en"]["test_nll"])) / ben, 1)
    for o in ("pfirst", "plast", "pshuf", "prand"):
        if o in S["order"] and "raster" in S["order"]: put(f"refOrder{ON[o]}Mult", (mean(S["order"][o]["test_nll"]) - mean(S["order"]["raster"]["test_nll"])) / ben, 0)
# analysis summary
if os.path.exists(f"{RES}/analysis_summary.json"):
    a = jload(f"{RES}/analysis_summary.json")
    DW = {"0": "Zero", "1": "One", "2": "Two", "3": "Three"}
    for k, v in a.items():
        if isinstance(v, (int, float)): put("an" + "".join(DW.get(ch, ch) for ch in "".join(w.capitalize() for w in k.split("_"))), v, 3)
    for g in ("Hi", "Bn"):
        if f"top_five_share_{g.lower()}" in a: put(f"anTopFivePct{g}", 100 * a[f"top_five_share_{g.lower()}"], 0)
    if "M1_nll_en" in a and "null_nll" in a:
        put("anNullBenefit", a["null_nll"] - a["M1_nll_en"], 3); put("anBnWorseThanNull", a["M1_nll_bn"] - a["null_nll"], 3); put("anHiLostPct", 100 * (a["M1_nll_hi"] - a["M1_nll_en"]) / (a["null_nll"] - a["M1_nll_en"]), 0)
        put("anShufWorseThanNull", a["M1_nll_shuf_en"] - a["null_nll"], 3)
# retention
if os.path.exists(f"{RES}/retention.json"):
    r = jload(f"{RES}/retention.json")["per_lang"]
    for L in ["hi", "bn"]:
        for a in RELI: put(f"ret{LK[L]}{a.capitalize()}", 100 * r[L]["retention"][a], 1)
        put(f"ret{LK[L]}F", 100 * r[L]["unigram_f1"], 1); put(f"ret{LK[L]}ManToWoman", 100 * r[L]["man_to_woman"], 1)
        if "blond_rendering" in r[L]:
            for k_, nm_ in (("kept", "Kept"), ("golden", "Golden"), ("white", "White")): put(f"blond{LK[L]}{nm_}Pct", 100 * r[L]["blond_rendering"][k_], 0)
if os.path.exists(f"{RES}/translation_corr.json"):
    tc = jload(f"{RES}/translation_corr.json")
    for mod, (r1, r2) in tc.items(): put(f"retCorr{MN[mod]}All", r1, 2); put(f"retCorr{MN[mod]}NoBlond", r2, 2)
# temperature sweep
tf = [t for t in S["temp"] if t["kind"] == "fixed"]; ta = [t for t in S["temp"] if t["kind"] == "adaptive"]
if tf:
    for L in LANGS:
        bf = max(tf, key=lambda t: t["res"][L]["attr_recall"]); put(f"tempBestFixed{LK[L]}T", bf["T"], 1); put(f"tempBestFixed{LK[L]}Rec", bf["res"][L]["attr_recall"], 3); put(f"tempBestFixed{LK[L]}FID", bf["res"][L]["fid"], 1)
        if ta:
            ba = max(ta, key=lambda t: t["res"][L]["attr_recall"]); put(f"tempBestAdapt{LK[L]}Rec", ba["res"][L]["attr_recall"], 3); put(f"tempBestAdapt{LK[L]}FID", ba["res"][L]["fid"], 1)
            put(f"tempBestAdapt{LK[L]}TZero", ba["adapt"][0], 1); put(f"tempBestAdapt{LK[L]}Theta", ba["adapt"][2], 1)
            bff = min(tf, key=lambda t: t["res"][L]["fid"]); put(f"tempBestFidFixed{LK[L]}FID", bff["res"][L]["fid"], 1); put(f"tempBestFidFixed{LK[L]}T", bff["T"], 1)
            bfa = min(ta, key=lambda t: t["res"][L]["fid"]); put(f"tempBestFidAdapt{LK[L]}FID", bfa["res"][L]["fid"], 1)
    put("tempNumFixed", len(tf), 0); put("tempNumAdapt", len(ta), 0)
    if ta:
        mf = lambda t: float(np.mean([t["res"][L]["fid"] for L in LANGS])); mr = lambda t: float(np.mean([t["res"][L]["attr_recall"] for L in LANGS]))
        bf, ba = min(tf, key=mf), min(ta, key=mf)
        put("tempMeanFidBestFixed", mf(bf), 1); put("tempMeanFidBestAdapt", mf(ba), 1); put("tempMeanRecBestFixed", mr(bf), 3); put("tempMeanRecBestAdapt", mr(ba), 3)
        put("tempBestFixedMeanT", bf["T"], 1); put("tempMeanFidDefault", mf([t for t in tf if t["tag"] == "f10"][0]) if any(t["tag"] == "f10" for t in tf) else None, 1)
        put("tempAdaptWithin", mf(ba) - mf(bf), 1, sign=True)
# ---- additions after the independent review ------------------------------------------------------------
S = jload(f"{RES}/summary.json")
KN = {2: "Two", 4: "Four", 16: "Sixteen", 256: "TwoFiftySix"}
def m_(d, k): return float(np.mean(d[k]))
# alignment cost in recall points and as a share of the usable range (chance = M1 given another image's caption)
chance = m_(S["ref"]["shuffled_prompt"], "attr_recall") if S["ref"].get("shuffled_prompt") else None
if chance is not None and "raster" in S["order"] and S["lang"].get("M1/en"):
    put("refChanceRec", chance, 3); rng = m_(S["lang"]["M1/en"], "attr_recall") - chance; put("refRecRange", rng, 3)
    for o in ("pfirst", "plast", "pshuf", "prand", "prand_dyn", "random", "centre"):
        if o in S["order"]:
            put(f"drecOrder{ON[o]}Pts", 100 * (m_(S["order"][o], "attr_recall_mentioned") - m_(S["order"]["raster"], "attr_recall_mentioned")), 1, sign=True)
            put(f"rangeLostOrder{ON[o]}Pct", 100 * (m_(S["order"]["raster"], "attr_recall_mentioned") - m_(S["order"][o], "attr_recall_mentioned")) / rng, 0)
    for mod in ("M1", "M2", "M3"):
        for L in ("hi", "bn"):
            d = S["lang"].get(f"{mod}/{L}")
            if d: put(f"rangeLostLang{MN[mod]}{LK[L]}Pct", 100 * (m_(S["lang"]["M1/en"], "attr_recall") - m_(d, "attr_recall")) / rng, 0)
if S["ref"].get("shuffled_prompt") and S["lang"].get("M1/en"):
    put("refWrongCaptionNLLCost", m_(S["ref"]["shuffled_prompt"], "test_nll") - m_(S["lang"]["M1/en"], "test_nll"), 3, sign=True)
    put("refWrongCaptionFIDCost", m_(S["ref"]["shuffled_prompt"], "fid") - m_(S["lang"]["M1/en"], "fid"), 1, sign=True)
if S["ref"].get("null_text") and S["lang"].get("M1/en"):
    put("refNullFIDCost", m_(S["ref"]["null_text"], "fid") - m_(S["lang"]["M1/en"], "fid"), 1, sign=True)
    for L in ("hi", "bn"):
        if S["lang"].get(f"M1/{L}"): put(f"refZeroShot{LK[L]}FIDAboveNull", m_(S["lang"][f"M1/{L}"], "fid") - m_(S["ref"]["null_text"], "fid"), 1)
    for L in ("hi", "bn"):
        if S["lang"].get(f"M1/{L}"): put(f"refZeroShot{LK[L]}NLLvsNull", m_(S["lang"][f"M1/{L}"], "test_nll") - m_(S["ref"]["null_text"], "test_nll"), 3); put(f"refZeroShot{LK[L]}NLLLostPct", 100 * (m_(S["lang"][f"M1/{L}"], "test_nll") - m_(S["lang"]["M1/en"], "test_nll")) / (m_(S["ref"]["null_text"], "test_nll") - m_(S["lang"]["M1/en"], "test_nll")), 0)
_caps = jload(f"{RES}/data/captions.json"); _tr = jload(f"{RES}/data/split.json")["train"]      # counted from the data, not typed
put("distinctPrompt", len({_caps[i] for i in _tr}), 0); put("distinctPerImage", len(_tr), 0)
# position-binding ablation
if S.get("dbl") and S["dbl"].get("raster"):
    for o, d in S["dbl"].items():
        if d:
            for m, (n, dg) in MK.items():
                if m != "test_acc": put(f"dbl{ON[o]}{n}", m_(d, m), dg); put(f"dbl{ON[o]}{n}Sd", sd(d[m]), dg)
            if o != "raster": put(f"ddbl{ON[o]}NLL", m_(d, "test_nll") - m_(S["dbl"]["raster"], "test_nll"), 3, sign=True); put(f"ddbl{ON[o]}FID", m_(d, "fid") - m_(S["dbl"]["raster"], "fid"), 1, sign=True)
# share of the order cost removed by the own-cell embedding (range over the four orders that vary)
if S.get("dbl") and S["dbl"].get("raster") and all(S["dbl"].get(o) for o in ("pfirst", "pshuf", "prand", "prand_dyn")):
    rn, rf = [], []
    for o in ("pfirst", "pshuf", "prand", "prand_dyn"):
        c0n = m_(S["order"][o], "test_nll") - m_(S["order"]["raster"], "test_nll"); c1n = m_(S["dbl"][o], "test_nll") - m_(S["dbl"]["raster"], "test_nll")
        c0f = m_(S["order"][o], "fid") - m_(S["order"]["raster"], "fid"); c1f = m_(S["dbl"][o], "fid") - m_(S["dbl"]["raster"], "fid")
        rn.append(100 * (c0n - c1n) / c0n); rf.append(100 * (c0f - c1f) / c0f)
    put("ddblRedNLLMinPct", min(rn), 0); put("ddblRedNLLMaxPct", max(rn), 0); put("ddblRedFIDMinPct", min(rf), 0); put("ddblRedFIDMaxPct", max(rf), 0)
# paired (same seed) likelihood difference between a matched order and its shuffled control: positive = the matched order is better
def _paired(a, b):
    out = []
    for sd_ in SEEDS:
        x, y = order_eval(a, sd_), order_eval(b, sd_)
        if x and y: out.append(y["test_nll"] - x["test_nll"])
    return out
for nm, (a_, b_) in {"relNLL": ("pfirst", "pshuf"), "relNLLb": ("pfirst", "pshuf2")}.items():
    dd = _paired(a_, b_)
    if len(dd) == 3: put(f"{nm}Min", min(dd), 3); put(f"{nm}Max", max(dd), 3); put(f"{nm}Mean", float(np.mean(dd)), 3)
    if dd: put(f"{nm}Frac", 100 * (float(np.mean(dd))) / (m_(S["order"]["pshuf"], "test_nll") - m_(S["order"]["raster"], "test_nll")), 0)
# paired (same seed) recall difference between a matched order and its shuffled control, in points (prompt-last against its own control): positive = the matched order has the higher recall
def _paired_rec(a, b):
    out = []
    for sd_ in SEEDS:
        x, y = order_eval(a, sd_), order_eval(b, sd_)
        if x and y: out.append(100 * (x["attr_recall_mentioned"] - y["attr_recall_mentioned"]))
    return out
_rr = [d for a_, b_ in (("pfirst", "pshuf"), ("plast", "pshufl"), ("pfirst", "pshuf2")) for d in _paired_rec(a_, b_)]
if _rr: put("relRecN", len(_rr), 0); put("relRecPos", sum(1 for d in _rr if d > 0), 0); put("relRecMinPts", min(_rr), 1); put("relRecMaxPts", max(_rr), 1)
# number of distinct orders
for k, d in (S.get("kord") or {}).items():
    if d:
        for m, (n, dg) in MK.items():
            if m != "test_acc": put(f"kord{KN[int(k)]}{n}", m_(d, m), dg)
# relevance controls
for o, d in (S.get("ctrl") or {}).items():
    if d:
        for m, (n, dg) in MK.items():
            if m != "test_acc": put(f"ctrl{ON.get(o, o.capitalize())}{n}", m_(d, m), dg)
put  # noqa
# sampling-noise calibration (SD across four independent sampling seeds of the same checkpoint)
for o, d in (S.get("ss") or {}).items():
    put(f"ssFidSd{ON[o]}", sd(d["fid"]), 2); put(f"ssClipSd{ON[o]}", sd(d["clip_score"]), 3); put(f"ssRecSd{ON[o]}", sd(d["attr_recall_mentioned"]), 4)
if S.get("ss"):
    put("ssFidSdMax", max(sd(d["fid"]) for d in S["ss"].values()), 1); put("ssRecSdMax", max(sd(d["attr_recall_mentioned"]) for d in S["ss"].values()), 3); put("ssClipSdMax", max(sd(d["clip_score"]) for d in S["ss"].values()), 2)
# T=0.7 with three seeds for the key contrasts (overrides the single-seed macros of the same names)
for o, d in (S.get("T07b") or {}).items():
    for m, (n, dg) in MK.items(): put(f"ordT{ON[o]}{n}", m_(d, m) * (100 if m == "test_acc" else 1), dg); put(f"ordT{ON[o]}{n}Sd", sd(d[m]), dg)
if S.get("T07b") and "raster" in S["T07b"]:
    for o in ("pfirst", "plast", "pshuf"):
        if o in S["T07b"]: put(f"dordT{ON[o]}FID", m_(S["T07b"][o], "fid") - m_(S["T07b"]["raster"], "fid"), 1, sign=True); put(f"dordT{ON[o]}NLL", m_(S["T07b"][o], "test_nll") - m_(S["T07b"]["raster"], "test_nll"), 3, sign=True)
    for o in ("pfirst", "plast"):
        if o in S["T07b"] and "pshuf" in S["T07b"]:
            put(f"dmatchT{ON[o]}CLIP", m_(S["T07b"][o], "clip_score") - m_(S["T07b"]["pshuf"], "clip_score"), 2, sign=True); put(f"dmatchT{ON[o]}Rec", 100 * (m_(S["T07b"][o], "attr_recall_mentioned") - m_(S["T07b"]["pshuf"], "attr_recall_mentioned")), 1, sign=True)
if S.get("vqfid"):
    put("vqFidRecon", S["vqfid"]["fid_recon_5000"], 1); put("vqFidRealOther", S["vqfid"]["fid_real_other_5000"], 1)
    if "raster" in S["order"]: put("vqFidRasterAbove", m_(S["order"]["raster"], "fid") - S["vqfid"]["fid_recon_5000"], 1)
    if "pfirst" in S["order"]: put("vqFidPfirstAbove", m_(S["order"]["pfirst"], "fid") - S["vqfid"]["fid_recon_5000"], 1)
# entropy share of the NLL increase, unseen-caption subset
if os.path.exists(f"{RES}/analysis_summary.json"):
    an = jload(f"{RES}/analysis_summary.json")
    for g in ("hi", "bn"):
        if f"ent_increase_{g}" in an: put(f"anEntShare{LK[g]}Pct", 100 * an[f"ent_increase_{g}"] / an[f"nll_increase_{g}"], 0)
    if "top_five_share_bn" in an: put("anUniformFivePct", 100 * 5 / 64, 0)
if os.path.exists(f"{RES}/unseen_captions.json"):
    un = jload(f"{RES}/unseen_captions.json"); put("unseenN", un["n_unseen"], 0); put("unseenSeenPct", 100 * un["share_seen"], 0); put("distinctTestCaptions", un["n_distinct_test_captions"], 0)
    for c, nm in (("M1-en", "MoneEn"), ("M1-hi", "MoneHi"), ("M1-bn", "MoneBn"), ("M2-bn", "MtwoBn"), ("M2-en", "MtwoEn")):
        put(f"unseenRec{nm}", un[c]["unseen"][0], 3); put(f"unseenRec{nm}Lo", un[c]["unseen"][1], 3); put(f"unseenRec{nm}Hi", un[c]["unseen"][2], 3)
if os.path.exists(f"{RES}/head_corr.json"):
    hc = jload(f"{RES}/head_corr.json"); put("headCorrTest", hc["test"]["head"], 2); put("headCorrMeanMap", hc["test"]["constant_mean_map"], 2); put("headVarMeanMapPct", 100 * hc["share_within_map_variance_mean_map"], 0)
for k, d in (S.get("lang_alt") or {}).items():
    if d:
        mod, L = k.split("/"); put(f"alt{MN[mod]}{LK[L]}Rec", mean(d["attr_recall"]), 3); put(f"alt{MN[mod]}{LK[L]}FID", mean(d["fid"]), 1); put(f"alt{MN[mod]}{LK[L]}RecR", mean(d["attr_recall"]), 2)
# second translation system: agreement with the main system, retention, embedding cosine (parsed from the server log)
if os.path.exists(f"{RES}/mt_agreement.json"):
    ma = jload(f"{RES}/mt_agreement.json")
    for L in ("hi", "bn"):
        put(f"altChrf{LK[L]}", ma[f"chrf_{L}"], 1); put(f"altIdentical{LK[L]}Pct", 100 * ma[f"identical_{L}"], 0)
        for a, v in ma[f"retention_{L}"].items(): put(f"altRet{LK[L]}{a.capitalize()}", 100 * v["alt"], 1); put(f"altMainRet{LK[L]}{a.capitalize()}", 100 * v["main"], 1)
if os.path.exists(f"{RES}/logs/translate_alt.log"):
    mt_ = re.search(r"cos\(en, alt hi\) ([\d.]+) cos\(en, alt bn\) ([\d.]+) \| main pipeline: ([\d.]+) ([\d.]+)", open(f"{RES}/logs/translate_alt.log").read())
    if mt_: put("altCosHi", float(mt_.group(1)), 3); put("altCosBn", float(mt_.group(2)), 3)
# reading of the 30-caption translation sheet by the assistant (inference from the back-translations, NOT a native-reader judgement): figsrc/translation_screen.csv
import csv as _csv2
if os.path.exists(f"{ROOT}/figsrc/translation_screen.csv"):
    ann = list(_csv2.DictReader(open(f"{ROOT}/figsrc/translation_screen.csv")))
    put("screenBnErrN", len({r["sheet_row"] for r in ann if r["lang"] == "bn"}), 0)
    put("screenHiErrN", len({r["sheet_row"] for r in ann if r["lang"] == "hi" and r["type"] != "blond_white"}), 0)
    put("screenHiBlondWhiteN", len({r["sheet_row"] for r in ann if r["lang"] == "hi" and r["type"] == "blond_white"}), 0)
    sheet = list(_csv2.DictReader(open(f"{ROOT}/notes/translation_spotcheck.csv"))); put("screenSheetN", len(sheet), 0)
    put("screenBlondN", sum(1 for r in sheet if re.search("blond", r["english"].lower())), 0)
# second MT system: how much recall M2 (trained on the main system's translations) loses when the test prompts come from the other system
if "altMtwoBnRec" in M and "langMtwoBnRec" in M:
    put("altMtwoLossBnPts", 100 * (float(M["langMtwoBnRec"]) - float(M["altMtwoBnRec"])), 1); put("altMtwoLossHiPts", 100 * (float(M["langMtwoHiRec"]) - float(M["altMtwoHiRec"])), 1)
# scale probe
sc = S.get("scale", {"order": {}, "lang": {}})
for o, d in sc["order"].items():
    put(f"scaleBig{ON[o]}NLL", d["test_nll"], 3); put(f"scaleBig{ON[o]}FID", d["fid"], 1); put(f"scaleBig{ON[o]}CLIP", d["clip_score"], 2); put(f"scaleBig{ON[o]}Rec", d["attr_recall_mentioned"], 3)
    if o != "raster" and "raster" in sc["order"]:
        put(f"dscaleBig{ON[o]}NLL", d["test_nll"] - sc["order"]["raster"]["test_nll"], 3, sign=True); put(f"dscaleBig{ON[o]}FID", d["fid"] - sc["order"]["raster"]["fid"], 1, sign=True)
for k, d in sc["lang"].items():
    mod, L = k.split("/")
    for m, (n, dg) in LMK.items():
        if m in d: put(f"scaleBigLang{MN[mod]}{LK[L]}{n}", d[m], dg)
    if "M1/en" in sc["lang"] and k != "M1/en":
        b = sc["lang"]["M1/en"]; put(f"dscaleBigLang{MN[mod]}{LK[L]}Rec", 100 * (d["attr_recall"] - b["attr_recall"]), 1, sign=True); put(f"dscaleBigLang{MN[mod]}{LK[L]}FID", d["fid"] - b["fid"], 1, sign=True); put(f"dscaleBigLang{MN[mod]}{LK[L]}NLL", d["test_nll"] - b["test_nll"], 3, sign=True)
# early-stopped (20-epoch) 5.2M probe: orders with three seeds, language models with seed 42
s20 = S.get("scale20", {"order": {}, "lang": {}})
for o, d in s20["order"].items():
    for m, (n, dg) in MK.items():
        if m != "test_acc": put(f"es{ON[o]}{n}", m_(d, m), dg); put(f"es{ON[o]}{n}Sd", sd(d[m]), dg)
    put(f"es{ON[o]}Seeds", len(d["test_nll"]), 0)
if s20["order"].get("raster"):
    for o in ("pfirst", "pshuf"):
        if o in s20["order"]:
            put(f"dEs{ON[o]}NLL", m_(s20["order"][o], "test_nll") - m_(s20["order"]["raster"], "test_nll"), 3, sign=True); put(f"dEs{ON[o]}FID", m_(s20["order"][o], "fid") - m_(s20["order"]["raster"], "fid"), 1, sign=True)
            put(f"dEs{ON[o]}Rec", 100 * (m_(s20["order"][o], "attr_recall_mentioned") - m_(s20["order"]["raster"], "attr_recall_mentioned")), 1, sign=True)
    if "pfirst" in s20["order"] and "pshuf" in s20["order"]:
        put("dEsMatchPfirstCLIP", m_(s20["order"]["pfirst"], "clip_score") - m_(s20["order"]["pshuf"], "clip_score"), 2, sign=True)
        put("dEsMatchPfirstRec", 100 * (m_(s20["order"]["pfirst"], "attr_recall_mentioned") - m_(s20["order"]["pshuf"], "attr_recall_mentioned")), 1, sign=True)
for k, d in s20["lang"].items():
    mod, L = k.split("/")
    for m, (n, dg) in LMK.items():
        if m in d: put(f"esLang{MN[mod]}{LK[L]}{n}", d[m], dg)
    if "M1/en" in s20["lang"] and k != "M1/en":
        b = s20["lang"]["M1/en"]; put(f"dEsLang{MN[mod]}{LK[L]}Rec", 100 * (d["attr_recall"] - b["attr_recall"]), 1, sign=True); put(f"dEsLang{MN[mod]}{LK[L]}FID", d["fid"] - b["fid"], 1, sign=True); put(f"dEsLang{MN[mod]}{LK[L]}NLL", d["test_nll"] - b["test_nll"], 3, sign=True)
# overfitting of the 50-epoch 5.2M probe: best validation epoch and NLL against the final one
import csv as _csv
for o in ("raster", "pfirst", "pshuf"):
    pth = f"{RES}/logs/ar_{o}_big_s42.csv"
    if os.path.exists(pth):
        v = [float(r["val_nll"]) for r in _csv.DictReader(open(pth))]; put(f"bigBest{ON[o]}Epoch", int(np.argmin(v)) + 1, 0); put(f"bigBest{ON[o]}ValNLL", min(v), 3); put(f"bigFinal{ON[o]}ValNLL", v[-1], 3)
# cost of FIT rather than of generalisation: final-epoch training NLL (running mean over the epoch, dropout on) and the train-validation gap, mean over seeds
def _last(o, sd_, tag=""):
    pth = f"{RES}/logs/ar_{o}{tag}_s{sd_}.csv"
    if not os.path.exists(pth): return None
    r = list(_csv.DictReader(open(pth)))
    return (float(r[-1]["train_nll"]), float(r[-1]["val_nll"])) if len(r) >= 50 else None
gaps = []
for o in ("raster", "random", "centre", "pfirst", "plast", "pshuf", "prand"):
    v = [x for x in (_last(o, sd_) for sd_ in SEEDS) if x]
    if v:
        put(f"fit{ON[o]}Train", float(np.mean([x[0] for x in v])), 3); gaps.append(float(np.mean([x[1] - x[0] for x in v])))
if gaps: put("fitGapMax", max(gaps), 3)
_dt, _dv = [], []      # cost of prompt-first relative to raster in training NLL (running mean over the last epoch, dropout on) and in validation NLL
for sd_ in SEEDS:
    a_, b_ = _last("pfirst", sd_), _last("raster", sd_)
    if a_ and b_: _dt.append(a_[0] - b_[0]); _dv.append(a_[1] - b_[1])
if _dt: put("fitCostTrain", float(np.mean(_dt)), 3, sign=True); put("fitCostVal", float(np.mean(_dv)), 3, sign=True)
for o in ("raster", "pfirst", "pshuf"):
    x = _last(o, 42, "_big")
    if x: put(f"fitBig{ON[o]}Train", x[0], 3)
# 4x budget, temperature controls
lg = S.get("long", {})
for o, d in lg.items():
    if d:
        for m, (n, dg) in MK.items():
            if m != "test_acc": put(f"long{ON[o]}{n}", m_(d, m), dg)
        put(f"long{ON[o]}Seeds", len(d["test_nll"]), 0)
if lg.get("raster"):
    for o in ("pfirst", "pshuf"):
        if lg.get(o): put(f"dLong{ON[o]}NLL", m_(lg[o], "test_nll") - m_(lg["raster"], "test_nll"), 3, sign=True); put(f"dLong{ON[o]}FID", m_(lg[o], "fid") - m_(lg["raster"], "fid"), 1, sign=True)
    # validation-NLL gap of prompt-first over raster at the end of the 50- and 200-epoch runs is reported through the NLL macros above
ld = S.get("longdbl", {})
for o, d in ld.items():
    if d:
        for m, (n, dg) in MK.items():
            if m != "test_acc": put(f"longDbl{ON[o]}{n}", m_(d, m), dg)
if ld.get("raster"):
    for o in ("pfirst", "pshuf"):
        if ld.get(o): put(f"dLongDbl{ON[o]}NLL", m_(ld[o], "test_nll") - m_(ld["raster"], "test_nll"), 3, sign=True); put(f"dLongDbl{ON[o]}FID", m_(ld[o], "fid") - m_(ld["raster"], "fid"), 1, sign=True)
tsw = {float(k_): v_ for k_, v_ in S.get("Tsw", {}).items()}; bt = {}
for o in ("raster", "pfirst", "pshuf"):
    cand = [(r_["fid"], tv) for tv, d_ in tsw.items() for r_ in [d_.get(o)] if r_]
    if len(cand) >= 4: bt[o] = min(cand)
for o, (f_, tv) in bt.items(): put(f"bestT{ON[o]}FID", f_, 1); put(f"bestT{ON[o]}T", tv, 1)
if "raster" in bt:
    for o in ("pfirst", "pshuf"):
        if o in bt: put(f"dBestT{ON[o]}FID", bt[o][0] - bt["raster"][0], 1, sign=True)
gains_ = [100 * (tsw[tv]["pfirst"]["attr_recall_mentioned"] - tsw[tv]["pshuf"]["attr_recall_mentioned"]) for tv in sorted(tsw) if tsw[tv].get("pfirst") and tsw[tv].get("pshuf")]
if len(gains_) >= 5: put("tswRelGainMinPts", min(gains_), 1); put("tswRelGainMaxPts", max(gains_), 1)
if tsw.get(0.5) and tsw[0.5].get("pfirst") and tsw[0.5].get("raster"): put("tswHalfPfirstFIDAbove", tsw[0.5]["pfirst"]["fid"] - tsw[0.5]["raster"]["fid"], 1, sign=True)
for tv, tg in ((0.5, "Half"), (0.6, "Six"), (0.8, "Eight")):
    for o in ("raster", "pfirst", "pshuf"):
        r_ = tsw.get(tv, {}).get(o)
        if r_: put(f"tsw{tg}{ON[o]}FID", r_["fid"], 1); put(f"tsw{tg}{ON[o]}Rec", r_["attr_recall_mentioned"], 3)
# realised temperature of the selected adaptive schedule (1st-99th percentile of the next-code entropy of M1, English prompts) and range of Bengali recall over the fixed temperatures
if os.path.exists(f"{RES}/logs/confirm_selection.json") and os.path.exists(f"{RES}/logs/ml_tempstats.json"):
    _sel = jload(f"{RES}/logs/confirm_selection.json"); _ts = jload(f"{RES}/logs/ml_tempstats.json")["configs"]
    if _sel["best_adaptive"] in _ts:
        _c = _ts[_sel["best_adaptive"]]["en"]; put("tempAdaMeanT", _c["mean_T"], 2); put("tempAdaMinT", _c["min_T"], 2); put("tempAdaMaxT", _c["max_T"], 2)
if tf:
    put("tempFixedBnRecMin", min(t["res"]["bn"]["attr_recall"] for t in tf), 2); put("tempFixedBnRecMax", max(t["res"]["bn"]["attr_recall"] for t in tf), 2)
# validation-NLL gap prompt-first minus raster at the end of the 50-epoch and 200-epoch runs (same seeds), and its peak
def _vg(tag, seeds):
    g = []
    for sd_ in seeds:
        a_, b_ = f"{RES}/logs/ar_pfirst{tag}_s{sd_}.csv", f"{RES}/logs/ar_raster{tag}_s{sd_}.csv"
        if os.path.exists(a_) and os.path.exists(b_):
            va = [float(r["val_nll"]) for r in _csv.DictReader(open(a_))]; vb = [float(r["val_nll"]) for r in _csv.DictReader(open(b_))]
            if len(va) == len(vb) and len(va) >= 50: g.append(np.array(va) - np.array(vb))
    return np.array(g) if g else None
_g50, _g200 = _vg("", SEEDS), _vg("_e200", (42, 43))
if _g50 is not None: put("gapValFifty", float(_g50[:, -1].mean()), 3); put("gapValPeak", float(_g50.mean(0).max()), 2); put("gapValPeakEpoch", int(_g50.mean(0).argmax()) + 1, 0)
if _g200 is not None and _g200.shape[1] >= 200: put("gapValTwoHundred", float(_g200[:, -1].mean()), 3); put("gapValHundred", float(_g200[:, 99].mean()), 3)
# language study at T = 0.7 (three seeds)
for k, d in (S.get("lang_T07") or {}).items():
    if d:
        mod, L = k.split("/")
        for m, (n, dg) in LMK.items():
            if m in d: put(f"langT{MN[mod]}{LK[L]}{n}", mean(d[m]), dg)
# three-seed confirmation of the selected temperature configurations
cf = S.get("confirm", {}); sel = S.get("confirm_selection")
if sel:
    put("tempConfirmFixT", int(sel["best_fixed"][1:]) / 10, 1)
    tg = sel["best_adaptive"]; par = {"aA": (2.5, 3.0, 0.6), "aB": (2.5, 3.0, 0.4), "aC": (4.0, 3.0, 0.4)}.get(tg) or (lambda p: (float(p[0]), float(p[2]) if len(p) > 2 else 3.0, float(p[1])))(tg[1:].split("_"))
    put("tempConfirmAdaTzero", par[0], 1); put("tempConfirmAdaAlpha", par[1], 1); put("tempConfirmAdaTheta", par[2], 1)
for nm, tag in (("cfix", "Fix"), ("cada", "Ada")):
    if nm in cf:
        for L in LANGS:
            put(f"tempConfirm{tag}{LK[L]}Rec", mean(cf[nm][L]["attr_recall"]), 3); put(f"tempConfirm{tag}{LK[L]}RecSd", sd(cf[nm][L]["attr_recall"]), 3)
            put(f"tempConfirm{tag}{LK[L]}FID", mean(cf[nm][L]["fid"]), 1); put(f"tempConfirm{tag}{LK[L]}FIDSd", sd(cf[nm][L]["fid"]), 1)
_sds = [sd(cf[nm][L]["fid"]) for nm in ("cfix", "cada") if nm in cf for L in LANGS]      # seed standard deviations of the FID in the three-seed confirmation
if _sds: put("tempConfirmSdMin", min(_sds), 1); put("tempConfirmSdMax", max(_sds), 1)
# paired (same training seed) FID gain of the best entropy-adaptive schedule over the best fixed temperature in the three-seed confirmation:
# per seed, the mean over the three prompt languages of FID(fixed) - FID(adaptive); positive = the adaptive schedule has the lower FID
if "cfix" in cf and "cada" in cf:
    _g = [float(np.mean([cf["cfix"][L]["fid"][i] - cf["cada"][L]["fid"][i] for L in LANGS])) for i in range(min(len(cf["cfix"][LANGS[0]]["fid"]), len(cf["cada"][LANGS[0]]["fid"])))]
    put("tempConfirmAdaGainFID", float(np.mean(_g)), 1); put("tempConfirmAdaGainMinFID", min(_g), 1); put("tempConfirmAdaGainMaxFID", max(_g), 1)
open(f"{TAB}/numbers.tex", "w").write("% auto-generated by figsrc/build_numbers.py - do not edit\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(M.items())))
print(len(M), "macros written")
