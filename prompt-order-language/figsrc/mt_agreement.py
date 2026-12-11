"""Agreement between the two machine-translation systems on the TEST captions (NLLB-200 distilled 600M = main pipeline, 1.3B = second system):
sentence-level chrF (character n-grams 1-6, beta=2) between the two forward translations, and round-trip keyword retention under the second system.
Needs results/data/captions_alt_test.json (written by the server job translate_alt.py). Writes results/mt_agreement.json."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from common import *
from collections import Counter
p = f"{RES}/data/captions_alt_test.json"
if not os.path.exists(p): print("captions_alt_test.json not available yet"); sys.exit(0)
alt = jload(p); caps = jload(f"{RES}/data/captions.json"); te = jload(f"{RES}/data/split.json")["test"]; uniq = sorted(set(caps[i] for i in te))
main = {"hi": jload(f"{RES}/data/captions_hi.json"), "bn": jload(f"{RES}/data/captions_bn.json"), "hi2en": jload(f"{RES}/data/captions_hi2en.json"), "bn2en": jload(f"{RES}/data/captions_bn2en.json")}
idx_of = {}
for i in range(len(caps)): idx_of.setdefault(caps[i], i)
def ngrams(s, n): s = "".join(s.split()); return Counter(s[i:i + n] for i in range(len(s) - n + 1))
def chrf(hyp, ref, N=6, beta=2.0):
    ps, rs = [], []
    for n in range(1, N + 1):
        h, r = ngrams(hyp, n), ngrams(ref, n)
        if not h or not r: continue
        ov = sum((h & r).values()); ps.append(ov / sum(h.values())); rs.append(ov / sum(r.values()))
    if not ps: return 0.0
    P, R_ = float(np.mean(ps)), float(np.mean(rs))
    return 0.0 if P + R_ == 0 else (1 + beta ** 2) * P * R_ / (beta ** 2 * P + R_)
out = {"n_distinct_test_captions": len(uniq)}
for L in ("hi", "bn"):
    sc = [100 * chrf(alt[L][u], main[L][idx_of[u]]) for u in uniq]; out[f"chrf_{L}"] = float(np.mean(sc))
    same = float(np.mean([alt[L][u].strip() == main[L][idx_of[u]].strip() for u in uniq])); out[f"identical_{L}"] = same
    # round-trip retention of the keyword under each system, for the seven reported attributes
    ret = {}
    for a in RELI:
        pat = re.compile(ATTR_RE[a]); has = [u for u in uniq if pat.search(u.lower())]
        if not has: continue
        ret[a] = {"main": float(np.mean([bool(pat.search(main[L + "2en"][idx_of[u]].lower())) for u in has])), "alt": float(np.mean([bool(pat.search(alt[L + "2en"][u].lower())) for u in has])), "n": len(has)}
    out[f"retention_{L}"] = ret
json.dump(out, open(f"{RES}/mt_agreement.json", "w"), indent=1)
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items() if not k.startswith("retention")})
for L in ("hi", "bn"): print(L, {a: (round(v["main"], 3), round(v["alt"], 3)) for a, v in out[f"retention_{L}"].items()})
