import json, sys, time, torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
R="$ROOT/"; dev="cuda"
caps=json.load(open(R+"data/captions.json")); uniq=sorted(set(caps)); print("unique",len(uniq),flush=True)
name="facebook/nllb-200-distilled-600M"
tok=AutoTokenizer.from_pretrained(name,src_lang="eng_Latn"); m=AutoModelForSeq2SeqLM.from_pretrained(name,torch_dtype=torch.float32).to(dev).eval()
LANGS=[("hi","hin_Deva"),("bn","ben_Beng")]
LANGS=[l for l in LANGS if l[0] in sys.argv[1:]] or LANGS
for lang,code in LANGS:
    out={}; t0=time.time()
    for i in range(0,len(uniq),24):
        b=uniq[i:i+24]; enc=tok(b,return_tensors="pt",padding=True).to(dev)
        with torch.no_grad(): g=m.generate(**enc,forced_bos_token_id=tok.convert_tokens_to_ids(code),num_beams=4,max_new_tokens=64)
        for s,t in zip(b,tok.batch_decode(g,skip_special_tokens=True)): out[s]=t
        if (i//24)%40==0: print(lang,i,len(uniq),round(time.time()-t0),flush=True)
    json.dump([out[c] for c in caps],open(R+f"data/captions_{lang}.json","w"),ensure_ascii=False); print("saved",lang,flush=True)
    for s in uniq[:5]: print(repr(s),"->",out[s],flush=True)
print("TRANSLATE_DONE")
