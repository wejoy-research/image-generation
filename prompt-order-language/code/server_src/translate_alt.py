"""Second, independent translation system for the TEST prompts only: NLLB-200 distilled 1.3B (the paper's main pipeline uses distilled 600M for training captions, test prompts and back-translations).
Translates the distinct test captions en->hi/bn and back to English with the 1.3B model, then builds multilingual-CLIP embedding files for the alternative test prompts."""
import json, sys, time, numpy as np, torch, torch.nn.functional as F, open_clip
R = "$ROOT/"; dev = "cuda"
caps = json.load(open(R + "data/captions.json")); sp = json.load(open(R + "data/split.json")); te = sp["test"]; uniq = sorted(set(caps[i] for i in te)); print("distinct test captions", len(uniq), flush=True)
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
name = "facebook/nllb-200-distilled-1.3B"; m = AutoModelForSeq2SeqLM.from_pretrained(name, torch_dtype=torch.float16).to(dev).eval()
def translate(texts, src, tgt):
    tok = AutoTokenizer.from_pretrained(name, src_lang=src); out = []
    for i in range(0, len(texts), 32):
        enc = tok(texts[i:i + 32], return_tensors="pt", padding=True, truncation=True, max_length=96).to(dev)
        with torch.no_grad(): g = m.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(tgt), num_beams=4, max_new_tokens=64)
        out += tok.batch_decode(g, skip_special_tokens=True)
    return out
alt = {}
for lang, code in [("hi", "hin_Deva"), ("bn", "ben_Beng")]:
    t0 = time.time(); fw = translate(uniq, "eng_Latn", code); bw = translate(fw, code, "eng_Latn"); alt[lang] = dict(zip(uniq, fw)); alt[lang + "2en"] = dict(zip(uniq, bw)); print(lang, round(time.time() - t0), "s", flush=True)
json.dump(alt, open(R + "data/captions_alt_test.json", "w"), ensure_ascii=False)
for s in uniq[:5]: print(repr(s), "|", alt["hi"][s], "|", alt["hi2en"][s], "|", alt["bn"][s], "|", alt["bn2en"][s])
del m; torch.cuda.empty_cache()
mm, _, _ = open_clip.create_model_and_transforms("xlm-roberta-base-ViT-B-32", pretrained="laion5b_s13b_b90k", cache_dir=R + "hf_cache"); mm = mm.to(dev).eval(); tk = open_clip.get_tokenizer("xlm-roberta-base-ViT-B-32")
def emb(texts):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 250): out.append(F.normalize(mm.encode_text(tk(texts[i:i + 250]).to(dev)), dim=-1).cpu())
    return torch.cat(out).numpy()
E = np.load(R + "data/ml_text_emb.npy").copy(); E3 = np.load(R + "data/ml_text_emb_m3.npy").copy()        # defaults for non-test indices (unused)
for L, k in (("hi", 1), ("bn", 2)):
    e_f = dict(zip(uniq, emb([alt[L][u] for u in uniq]))); e_b = dict(zip(uniq, emb([alt[L + "2en"][u] for u in uniq])))
    for i in te: E[k][i] = e_f[caps[i]]; E3[k][i] = e_b[caps[i]]
np.save(R + "data/ml_text_emb_alt.npy", E); np.save(R + "data/ml_text_emb_alt_m3.npy", E3)
cos = lambda a, b: float((a[te] * b[te]).sum(-1).mean())
print("cos(en, alt hi)", cos(E[0], E[1]), "cos(en, alt bn)", cos(E[0], E[2]), "| main pipeline:", cos(E[0], np.load(R + "data/ml_text_emb.npy")[1]), cos(E[0], np.load(R + "data/ml_text_emb.npy")[2]), "ALT_DONE")
