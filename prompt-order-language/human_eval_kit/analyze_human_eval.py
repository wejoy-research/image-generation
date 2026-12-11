"""Analyse the answers of the human-evaluation kit (make_kit.py). Put the returned answers_*.csv files into answers/ and run: python3 analyze_human_eval.py
Part A: human attribute recall per condition (share of the attributes stated in the caption that a rater sees; "can't tell" counts as not seen), false-positive rate on
        the non-gender attributes the caption does not state, the probe's recall on the same images, agreement between raters; 95% intervals by a bootstrap over prompts.
Part B: per language, mean adequacy (1-5), share of gender kept, of meaning-changing errors, of stated attributes conveyed, and of "blond" conveyed (10 extra captions).
Writes results_human_eval.json and, for the supplement, tab_human_eval.tex."""
import csv, glob, json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); KA = json.load(open(f"{HERE}/key_part_a.json"))["items"]
rows = [r for f in sorted(glob.glob(f"{HERE}/answers/answers_*.csv")) for r in csv.DictReader(open(f, encoding="utf-8"))]
A = [r for r in rows if r["part"] == "A"]; out = {}
NG = ("smile", "glasses", "hat", "beard", "blond")
if A:
    raters = sorted(set(r["rater"] for r in A)); ans = {(r["rater"], r["item"], r["question"]): r["answer"] for r in A}
    conds = ["M1-en", "M1-hi", "M1-bn", "M2-bn"]; prompts = sorted(set(v["test_pos"] for v in KA.values())); rng = np.random.default_rng(0)
    def seen(rt, it, a):
        x = ans.get((rt, it, "gender" if a in ("male", "female") else a))
        return None if x is None else (x == ("man" if a == "male" else "woman") if a in ("male", "female") else x == "yes")
    def stats(cond, sel_prompts):
        h = d = fp = fd = ph = 0
        for it, v in KA.items():
            if v["condition"] != cond: continue
            w = sel_prompts.count(v["test_pos"])
            if not w: continue
            for a in v["stated"]:
                ph += w * v["probe_pred"][a]
                for rt in raters:
                    s = seen(rt, it, a)
                    if s is not None: h += w * s; d += w
            for a in NG:
                if a in v["stated"]: continue
                for rt in raters:
                    s = seen(rt, it, a)
                    if s is not None: fp += w * s; fd += w
        n_st = sum(sel_prompts.count(v["test_pos"]) * len(v["stated"]) for v in KA.values() if v["condition"] == cond)
        return h / max(d, 1), fp / max(fd, 1), ph / max(n_st, 1)
    res = {}
    for c in conds:
        obs = stats(c, prompts); bs = [stats(c, list(rng.choice(prompts, len(prompts)))) for _ in range(2000)]
        res[c] = {"human_recall": obs[0], "human_recall_ci95": [float(np.percentile([b[0] for b in bs], q)) for q in (2.5, 97.5)], "false_positive_rate": obs[1], "probe_recall_same_images": obs[2]}
    # agreement: share of (item, question) pairs on which two raters give the same answer, averaged over rater pairs
    pairs = [(a, b) for i, a in enumerate(raters) for b in raters[i + 1:]]; agr = []
    for a, b in pairs:
        ks = [(it, q) for (rt, it, q) in ans if rt == a and (b, it, q) in ans]; agr += [np.mean([ans[(a, it, q)] == ans[(b, it, q)] for it, q in ks])] if ks else []
    out["part_A"] = {"raters": len(raters), "conditions": res, "pairwise_agreement": float(np.mean(agr)) if agr else None}
for lang in ("hi", "bn"):
    Bl = [r for r in rows if r["part"] == "B" + lang]
    if not Bl: continue
    ad = [int(r["answer"][0]) for r in Bl if r["question"] == "adequacy"]; g = [r["answer"] for r in Bl if r["question"] == "gender" and r["answer"] != "not stated"]
    er = [r["answer"] for r in Bl if r["question"] == "error" and r["answer"] != "unsure"]; at = [r["answer"] for r in Bl if r["question"].startswith("attr:") and r["answer"] != "unsure"]
    bl = [r["answer"] for r in Bl if r["question"] == "blond" and r["answer"] != "unsure"]
    out["part_B_" + lang] = {"raters": len(set(r["rater"] for r in Bl)), "adequacy_mean": float(np.mean(ad)) if ad else None, "gender_kept": float(np.mean([x == "yes" for x in g])) if g else None,
                             "meaning_error_share": float(np.mean([x == "yes" for x in er])) if er else None, "stated_attribute_conveyed": float(np.mean([x == "yes" for x in at])) if at else None,
                             "blond_conveyed": float(np.mean([x == "yes" for x in bl])) if bl else None, "notes": [r["answer"] for r in Bl if r["question"] == "note" and r["answer"].strip()]}
json.dump(out, open(f"{HERE}/results_human_eval.json", "w"), indent=1, ensure_ascii=False)
if "part_A" in out:
    L = {"M1-en": "M1, English", "M1-hi": "M1, Hindi (zero-shot)", "M1-bn": "M1, Bengali (zero-shot)", "M2-bn": "M2, Bengali"}; R = out["part_A"]["conditions"]
    t = "\n".join(f"{L[c]} & {R[c]['human_recall']:.2f} [{R[c]['human_recall_ci95'][0]:.2f}, {R[c]['human_recall_ci95'][1]:.2f}] & {R[c]['false_positive_rate']:.2f} & {R[c]['probe_recall_same_images']:.2f} \\\\" for c in R)
    open(f"{HERE}/tab_human_eval.tex", "w").write("\\begin{tabular}{@{}lccc@{}}\n\\toprule\nCondition & human recall [$95\\%$] & false positives & probe recall \\\\\n\\midrule\n" + t + "\n\\bottomrule\n\\end{tabular}\n")
print(json.dumps({k: (v if not isinstance(v, dict) or k != "part_A" else {"raters": v["raters"], "agreement": v["pairwise_agreement"], "recall": {c: round(x["human_recall"], 3) for c, x in v["conditions"].items()}}) for k, v in out.items()}, indent=1, ensure_ascii=False)[:2000] if out else "no answers in answers/ yet")
