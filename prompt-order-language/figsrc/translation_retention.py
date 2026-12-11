"""How much of each attribute survives machine translation? Round-trip control: English -> Hindi/Bengali -> English (NLLB-200 600M); an attribute
'survives' if the same English keyword pattern (the one used to derive the attribute labels) is found in the back-translated caption."""
import sys, csv, random
sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
en = jload(f"{RES}/data/captions.json"); sp = jload(f"{RES}/data/split.json"); fl = attr_flags(en)
out = {"n_captions": len(en), "per_lang": {}}
def tok(s): return re.findall(r"[a-z]+", s.lower())
for L in ["hi", "bn"]:
    p = f"{RES}/data/captions_{L}2en.json"
    if not os.path.exists(p): print("missing", p); continue
    bt = jload(p); fb = attr_flags(bt); r = {"retention": {}, "insertion": {}, "n_with_attr": {}, "retention_test": {}}
    te = np.array(sp["test"])
    for a in RELI:
        pos = fl[a]; r["n_with_attr"][a] = int(pos.sum()); r["retention"][a] = float(fb[a][pos].mean()); r["insertion"][a] = float(fb[a][~pos].mean())
        pt = pos[te]; r["retention_test"][a] = float(fb[a][te][pt].mean()) if pt.sum() else None
    # gender confusion: caption says man but back-translation says woman (and vice versa)
    r["man_to_woman"] = float((fb["female"] & fl["male"]).sum() / max(fl["male"].sum(), 1)); r["woman_to_man"] = float(((fb["male"] & ~fb["female"]) & fl["female"]).sum() / max(fl["female"].sum(), 1))
    # crude lexical fidelity: unigram F1 between original and back-translated caption
    f1 = []
    for a_, b_ in zip(en, bt):
        A, B = set(tok(a_)), set(tok(b_)); inter = len(A & B); f1.append(0 if not inter else 2 * inter / (len(A) + len(B)))
    r["unigram_f1"] = float(np.mean(f1)); r["exact_match"] = float(np.mean([a_.strip().lower() == b_.strip().lower() for a_, b_ in zip(en, bt)]))
    # how 'blond' is rendered in the back-translation (a synonym such as 'golden' is counted as lost by the keyword proxy; 'white' is a genuine shift)
    low = [bt[i].lower() for i in np.where(fl["blond"])[0]]
    r["blond_rendering"] = {"kept": float(np.mean([bool(re.search("blond", x)) for x in low])), "golden": float(np.mean([("gold" in x) for x in low])), "white": float(np.mean([("white" in x) for x in low])), "n": len(low)}
    out["per_lang"][L] = r
    print(L, {k: round(v, 3) for k, v in r["retention"].items()}, "F1", round(r["unigram_f1"], 3), "man->woman", round(r["man_to_woman"], 3))
json.dump(out, open(f"{RES}/retention.json", "w"), indent=1)
# ---- 30 test captions (fixed seed, stratified: no cherry-picking) for the authors' native-reader spot check
hi, bn = jload(f"{RES}/data/captions_hi.json"), jload(f"{RES}/data/captions_bn.json")
hi2, bn2 = (jload(f"{RES}/data/captions_hi2en.json"), jload(f"{RES}/data/captions_bn2en.json")) if os.path.exists(f"{RES}/data/captions_bn2en.json") else (None, None)
random.seed(0); pick = random.sample(sp["test"], 30)
os.makedirs(f"{ROOT}/notes", exist_ok=True)
with open(f"{ROOT}/notes/translation_spotcheck.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["test_idx", "english", "hindi", "hindi_back_to_english", "hindi_adequate(Y/N)", "hindi_note", "bengali", "bengali_back_to_english", "bengali_adequate(Y/N)", "bengali_note"])
    for i in pick: w.writerow([i, en[i], hi[i], hi2[i] if hi2 else "", "", "", bn[i], bn2[i] if bn2 else "", "", ""])
print("spot-check sheet written")
