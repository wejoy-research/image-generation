"""Back-translate the machine-translated Hindi/Bengali captions to English with NLLB-200 (distilled 600M).
Usage: python translate_back.py hi|bn   ->  data/captions_{lang}2en.json (aligned with captions.json)"""
import json, sys, time, torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
R = "$ROOT/"; dev = "cuda"
LANGS = {"hi": "hin_Deva", "bn": "ben_Beng"}
lang = sys.argv[1]; code = LANGS[lang]
tr = json.load(open(R + f"data/captions_{lang}.json")); uniq = sorted(set(tr)); print("unique translated captions", len(uniq), flush=True)
name = "facebook/nllb-200-distilled-600M"
tok = AutoTokenizer.from_pretrained(name, src_lang=code)
m = AutoModelForSeq2SeqLM.from_pretrained(name, torch_dtype=torch.float32).to(dev).eval()
out = {}; t0 = time.time()
for i in range(0, len(uniq), 24):
    b = uniq[i:i + 24]; enc = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=96).to(dev)
    with torch.no_grad():
        g = m.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids("eng_Latn"), num_beams=4, max_new_tokens=64)
    for s, t in zip(b, tok.batch_decode(g, skip_special_tokens=True)): out[s] = t
    if (i // 24) % 40 == 0: print(lang, i, len(uniq), round(time.time() - t0), flush=True)
json.dump([out[t] for t in tr], open(R + f"data/captions_{lang}2en.json", "w"), ensure_ascii=False)
print("saved", lang, flush=True)
for s in uniq[:8]: print(repr(s), "->", out[s], flush=True)
print("BACKTRANSLATE_DONE")
