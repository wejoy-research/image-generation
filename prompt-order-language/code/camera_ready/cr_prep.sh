#!/bin/bash
# Camera-ready rebuild, step 2: data, text embeddings, tokenizer, evaluation assets. Stops if the rebuilt captions or split differ from the paper's.
set -e
R=$ROOT; cd $R; source venv/bin/activate
mkdir -p $R/home; export HOME=$R/home MPLCONFIGDIR=$R/home/mpl
export HF_HOME=$R/hf_cache TORCH_HOME=$R/hf_cache/torch XDG_CACHE_HOME=$R/hf_cache/xdg TMPDIR=$R/tmp CUDA_VISIBLE_DEVICES=0
python src/prep_data.py > logs/prep_data.log 2>&1
python - > logs/prep_check.log 2>&1 <<'EOF'
import json
D = "$ROOT/data/"
a = json.load(open(D + "captions.json")); b = json.load(open(D + "ref/captions.json")); print("captions identical to the paper's:", a == b, len(a), flush=True)
s = json.load(open(D + "split.json")); t = json.load(open(D + "ref/split.json")); print("split identical to the paper's:", s == t, flush=True)
assert a == b and s == t
EOF
for f in captions_hi.json captions_bn.json captions_hi2en.json captions_bn2en.json captions_alt_test.json; do cp data/ref/$f data/$f; done
python src/clip_sal.py > logs/clip_sal.log 2>&1
python - >> logs/prep_check.log 2>&1 <<'EOF'
import numpy as np
D = "$ROOT/data/"
a = np.load(D + "saliency.npy"); b = np.load(D + "ref/saliency.npy"); print("CLIP relevance maps vs the paper's: max abs diff", float(np.abs(a - b).max()), "mean abs diff", float(np.abs(a - b).mean()))
EOF
cp data/ref/pred_sal.npy data/pred_sal.npy   # the paper's text-predicted relevance maps: every order is identical to the paper's
python - >> logs/prep_check.log 2>&1 <<'EOF'
import sys, json, collections, numpy as np, torch
sys.path.insert(0, "$ROOT/src"); import ar
P = torch.from_numpy(np.load(ar.R + "data/pred_sal.npy")).float(); caps = json.load(open(ar.R + "data/captions.json")); sp = json.load(open(ar.R + "data/split.json"))
g = collections.defaultdict(list)
for i, c in enumerate(caps): g[c].append(i)
pf, pc, pl, plc, ps = (ar.make_orders(k, P) for k in ("pfirst", "pshufc", "plast", "pshuflc", "pshuf"))
cons = all(bool((pc[v] == pc[v[0]]).all()) and bool((plc[v] == plc[v[0]]).all()) for v in g.values())
own = sum(bool((pc[v[0]] == pf[v[0]]).all()) for v in g.values()); ownl = sum(bool((plc[v[0]] == pl[v[0]]).all()) for v in g.values())
tr = sp["train"]; dist = lambda O: len({tuple(O[i].tolist()) for i in tr})
incons_img = sum(len({tuple(ps[i].tolist()) for i in v}) > 1 for v in g.values() if len(v) > 1)
print("caption-level control: one order per caption:", cons, "| captions keeping their own order:", own, ownl, "of", len(g))
print("distinct orders in training: prompt-first", dist(pf), "caption-shuffled", dist(pc), "image-shuffled", dist(ps), "| captions with >1 order under the image-level control:", incons_img)
assert cons and own < 0.01 * len(g) and ownl < 0.01 * len(g)
EOF
( CUDA_VISIBLE_DEVICES=1 python src/ml_embed.py > logs/ml_embed.log 2>&1 && CUDA_VISIBLE_DEVICES=1 python src/ml_embed_m3.py > logs/ml_embed_m3.log 2>&1 && python src/make_ctrl_emb.py > logs/make_ctrl_emb.log 2>&1 && echo ok > logs/ml_embed_done.txt ) &
python src/vqvae.py 30 > logs/vqvae.log 2>&1
python src/prep_eval.py > logs/prep_eval.log 2>&1
python src/vq_fid.py > logs/vq_fid.log 2>&1
wait
[ -f logs/ml_embed_done.txt ] || { echo "ml_embed failed" > logs/prep_failed.txt; exit 1; }
echo PREP_DONE > logs/prep_done.txt
