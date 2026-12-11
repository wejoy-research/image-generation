"""Builds the optional human-evaluation kit asked for in review point W4 (offline, self-contained HTML files; answers are saved by the rater as a CSV file).
  Part A  blinded attribute check of generated faces (any rater): 12 test prompts drawn at random from those stating glasses, hat, beard, blond, smile (2 each) and any of them (2),
          4 conditions (M1 English, M1 Hindi, M1 Bengali, M2 Bengali; seed-42 samples at T=1, the samples of the paper's figures), 48 images in random order.
          The rater sees only the image and answers the same six questions for every image; the condition and the caption are never shown.
  Part B  translation check by native readers (Hindi file, Bengali file): the 30 random test captions of the prepared spot-check sheet
          (adequacy 1-5, gender, meaning-changing error, every stated attribute), plus 10 random captions stating "blond" (is blond hair conveyed?).
The unblinding key (key_part_a.json) stays with the authors. Run: python3 make_kit.py (from this folder)."""
import base64, csv, io, json, os, re, numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")   # results/ of this archive; needs the full logs/ml_samples_T1.0.npz (with images, from code/server_src/ml_samples.py)
caps = json.load(open(f"{RES}/data/captions.json")); sp = json.load(open(f"{RES}/data/split.json"))
hi = json.load(open(f"{RES}/data/captions_hi.json")); bn = json.load(open(f"{RES}/data/captions_bn.json"))
ATTR_RE = {"smile": r"\bsmil", "glasses": r"glasses", "hat": r"\bhat\b|\bcap\b", "beard": r"beard|mustache", "blond": r"blond", "male": r"\bman\b", "female": r"\bwoman\b"}
has = lambda c, a: bool(re.search(ATTR_RE[a], c.lower()))
rng = np.random.default_rng(2026)
# ---------------- Part A ----------------
z = np.load(f"{RES}/logs/ml_samples_T1.0.npz"); conds = [str(c) for c in z["conds"]]; ti = list(z["test_idx"])
pool = [k for k, i in enumerate(ti) if any(has(caps[i], a) for a in ("smile", "glasses", "hat", "beard", "blond"))]
pick = []   # stratified by caption only (fixed seed, images never looked at): 2 prompts stating each of the five non-gender attributes, then 2 more from the pool
for at in ("glasses", "hat", "beard", "blond", "smile"):
    cand = [k for k in pool if has(caps[ti[k]], at) and k not in pick]; pick += rng.choice(cand, 2, replace=False).tolist()
pick += rng.choice([k for k in pool if k not in pick], 2, replace=False).tolist(); pick = sorted(int(k) for k in pick)
CA = ["M1-en", "M1-hi", "M1-bn", "M2-bn"]
items = [(k, c) for k in pick for c in CA]; order = rng.permutation(len(items))
def png64(a):
    b = io.BytesIO(); Image.fromarray(a.transpose(1, 2, 0)).save(b, "PNG"); return base64.b64encode(b.getvalue()).decode()
A, key = [], {}
for n, j in enumerate(order):
    k, c = items[j]; iid = f"A{n + 1:02d}"; A.append({"id": iid, "img": png64(z["imgs"][conds.index(c), k])})
    key[iid] = {"condition": c, "test_pos": int(k), "image_index": int(ti[k]), "caption": caps[ti[k]],
                "stated": [a for a in ATTR_RE if has(caps[ti[k]], a)], "probe_pred": {a: bool(z["pred"][conds.index(c), k, list(z["attr_names"]).index(a)]) for a in ATTR_RE}}
json.dump({"seed": 2026, "conditions": CA, "prompts_test_pos": pick, "items": key}, open(f"{HERE}/key_part_a.json", "w"), indent=1)
QA = [("gender", "Does the face look like a man or a woman?", ["man", "woman", "can't tell"]), ("smile", "Is the person smiling?", ["yes", "no", "can't tell"]),
      ("glasses", "Is the person wearing glasses?", ["yes", "no", "can't tell"]), ("hat", "Is the person wearing a hat or cap?", ["yes", "no", "can't tell"]),
      ("beard", "Does the person have a beard or moustache?", ["yes", "no", "can't tell"]), ("blond", "Does the person have blond hair?", ["yes", "no", "can't tell"])]
# ---------------- Part B ----------------
rows = list(csv.DictReader(open(os.path.join(HERE, "..", "notes", "translation_spotcheck.csv"), encoding="utf-8")))
te = sp["test"]; blond_pool = sorted(set(i for i in te if has(caps[i], "blond")) - set(int(r["test_idx"]) for r in rows))
blond_pick = sorted(rng.choice(blond_pool, 10, replace=False).tolist())
LABEL = {"smile": "smiling", "glasses": "glasses", "hat": "hat / cap", "beard": "beard / moustache", "blond": "blond hair", "male": "man", "female": "woman"}
def part_b(lang):
    tr = hi if lang == "hi" else bn; out = []
    for n, r in enumerate(rows):
        i = int(r["test_idx"]); st = [LABEL[a] for a in ("smile", "glasses", "hat", "beard", "blond") if has(caps[i], a)]
        out.append({"id": f"B{n + 1:02d}", "en": caps[i], "tr": tr[i], "attrs": st, "kind": "full"})
    for n, i in enumerate(blond_pick): out.append({"id": f"C{n + 1:02d}", "en": caps[i], "tr": tr[i], "attrs": [], "kind": "blond"})
    return out
B = {"hi": part_b("hi"), "bn": part_b("bn")}
json.dump({"spotcheck_rows": [int(r["test_idx"]) for r in rows], "blond_extra": blond_pick}, open(f"{HERE}/key_part_b.json", "w"), indent=1)
CSS = """body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;max-width:860px;margin:0 auto;padding:16px;color:#222;line-height:1.45}
h1{font-size:1.35em}.card{border:1px solid #ccc;border-radius:8px;padding:12px 14px;margin:14px 0}.card.done{border-color:#2e7d32;background:#f6fbf6}
.q{margin:6px 0}.q b{display:inline-block;min-width:330px;font-weight:500}label{margin-right:14px;white-space:nowrap;cursor:pointer}
.img{float:left;margin:0 18px 8px 0;width:192px;height:192px;image-rendering:auto;border:1px solid #999}.clear{clear:both}
#bar{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd;z-index:2}button{font-size:1em;padding:6px 14px;margin-right:8px}
.en{color:#555}.tr{font-size:1.25em;margin:6px 0 10px}.note{width:100%;box-sizing:border-box}.small{font-size:.9em;color:#555}"""
JS = r"""
const KEY='vilama_he_'+PART; let ans=JSON.parse(localStorage.getItem(KEY)||'{}');
function save(){localStorage.setItem(KEY,JSON.stringify(ans));prog();}
function prog(){let n=0;document.querySelectorAll('.card').forEach(c=>{const need=c.querySelectorAll('.q[data-req]').length;let got=0;
 c.querySelectorAll('.q[data-req]').forEach(q=>{if(ans[q.dataset.k]!==undefined&&ans[q.dataset.k]!=='')got++;});c.classList.toggle('done',got==need);if(got==need)n++;});
 document.getElementById('prog').textContent=n+' / '+document.querySelectorAll('.card').length+' items complete';}
function radio(k,opts){return opts.map(o=>`<label><input type="radio" name="${k}" value="${o}" ${ans[k]===o?'checked':''} onchange="ans['${k}']=this.value;save()"> ${o}</label>`).join('');}
function dl(){const r=document.getElementById('rater').value.trim();if(!r){alert('Please enter your initials or a code first.');return;}
 let lines=['rater,part,item,question,answer'];for(const k of Object.keys(ans).sort()){const [it,q]=k.split('|');lines.push([r,PART,it,q,'"'+String(ans[k]).replace(/"/g,'""')+'"'].join(','));}
 const b=new Blob([lines.join('\n')],{type:'text/csv'});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='answers_'+PART+'_'+r.replace(/[^A-Za-z0-9_-]/g,'')+'.csv';a.click();}
"""
def page(title, intro, part, body_js):
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{CSS}</style></head>
<body><h1>{title}</h1>{intro}<div id="bar">Your initials or code: <input id="rater" size="8"> <button onclick="dl()">Download my answers (CSV)</button><span id="prog" class="small"></span></div>
<div id="items"></div><p><button onclick="dl()">Download my answers (CSV)</button></p><p class="small">Your answers are kept in this browser until you download them. Nothing is sent anywhere.</p>
<script>const PART={json.dumps(part)};{JS}{body_js}prog();</script></body></html>"""
introA = """<p>You will see 48 small, blurry face images made by a computer program. For each image, answer the six questions from what you see in the image only.
There are no right or wrong answers and you do not need any background. Choose <i>can't tell</i> when the image does not let you decide. It takes about 10 minutes.</p>
<p>When you have finished, enter your initials or a code, press <b>Download my answers</b> and send the downloaded file back.</p>"""
jsA = f"""const IT={json.dumps(A)};const QA={json.dumps(QA)};
document.getElementById('items').innerHTML=IT.map((it,n)=>`<div class="card"><img class="img" src="data:image/png;base64,${{it.img}}" alt="image ${{n+1}}"><div><b>Image ${{n+1}} of ${{IT.length}}</b>`+
 QA.map(q=>`<div class="q" data-req="1" data-k="${{it.id}}|${{q[0]}}"><b>${{q[1]}}</b> ${{radio(it.id+'|'+q[0],q[2])}}</div>`).join('')+`</div><div class="clear"></div></div>`).join('');"""
open(f"{HERE}/part_A_image_attributes.html", "w").write(page("Face attributes: a short image check", introA, "A", jsA))
for lang, nm in (("hi", "Hindi"), ("bn", "Bengali")):
    intro = f"""<p>This check is for native readers of {nm}. Each item shows an English sentence and its machine translation into {nm}. Please judge the {nm} sentence as a native reader would understand it.
The first 30 items ask four or more short questions; the last 10 items ask only whether the {nm} sentence describes blond hair. It takes about 15 minutes.</p>
<p>When you have finished, enter your initials or a code, press <b>Download my answers</b> and send the downloaded file back.</p>"""
    js = f"""const IT={json.dumps(B[lang], ensure_ascii=False)};const LN={json.dumps(nm)};
const yn=['yes','no','unsure'];
document.getElementById('items').innerHTML=IT.map((it,n)=>{{let h=`<div class="card"><b>Item ${{n+1}} of ${{IT.length}}</b><div class="en">English: ${{it.en}}</div><div class="tr">${{it.tr}}</div>`;
 if(it.kind=='full'){{h+=`<div class="q" data-req="1" data-k="${{it.id}}|adequacy"><b>How much of the English meaning does the ${{LN}} sentence convey?</b><br>`+radio(it.id+'|adequacy',['5 all','4 most','3 much','2 little','1 none'])+`</div>`;
  h+=`<div class="q" data-req="1" data-k="${{it.id}}|gender"><b>Is the person's gender (man / woman) the same as in English?</b> `+radio(it.id+'|gender',['yes','no','not stated'])+`</div>`;
  h+=`<div class="q" data-req="1" data-k="${{it.id}}|error"><b>Does the ${{LN}} sentence contain an error that changes the meaning?</b> `+radio(it.id+'|error',yn)+`</div>`;
  it.attrs.forEach(a=>{{h+=`<div class="q" data-req="1" data-k="${{it.id}}|attr:${{a}}"><b>Does it say: <i>${{a}}</i>?</b> `+radio(it.id+'|attr:'+a,yn)+`</div>`;}});
  h+=`<div class="q" data-k="${{it.id}}|note"><input class="note" placeholder="Optional: what is wrong?" value="${{(ans[it.id+'|note']||'').replace(/"/g,'&quot;')}}" oninput="ans['${{it.id}}|note']=this.value;save()"></div>`;}}
 else{{h+=`<div class="q" data-req="1" data-k="${{it.id}}|blond"><b>Does the ${{LN}} sentence describe blond (fair, golden-yellow) hair?</b> `+radio(it.id+'|blond',yn)+`</div>`;}}
 return h+`</div>`;}}).join('');"""
    open(f"{HERE}/part_B_translation_{lang}.html", "w", encoding="utf-8").write(page(f"{nm} translations: a native-reader check", intro, "B" + lang, js))
print("Part A:", len(A), "images from", len(pick), "prompts; Part B:", len(B["hi"]), "items per language (30 full + 10 blond)")
