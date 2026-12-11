"""Teacher-forced NLL per generation step (i-th token in generation order) on the 1,000 test images, for the order-study checkpoints. CPU only (no GPU contention).
Usage: python src/order_pos_nll.py [name:order ...]   default: all main orders and the own-cell variants for seeds 42,43,44 -> logs/order_pos_nll.npz"""
import os, sys, json, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "$ROOT/src"); R = "$ROOT/"; torch.set_num_threads(6)
from ar import AR, make_orders, K, N
sp = json.load(open(R + "data/split.json")); te = torch.tensor(sp["test"]); tk = torch.from_numpy(np.load(R + "data/tokens.npy").astype(np.int64))
T = torch.from_numpy(np.load(R + "data/text_emb.npy")).float(); P = torch.from_numpy(np.load(R + "data/pred_sal.npy")).float()
specs = [s.split(":") for s in sys.argv[1:]] or [(o, o) for o in ["raster", "random", "centre", "pfirst", "plast", "pshuf", "prand"]] + [(o + "_dbl", o) for o in ["raster", "pfirst", "pshuf", "prand"]]
out_p = R + "logs/order_pos_nll.npz"; out = dict(np.load(out_p)) if os.path.exists(out_p) else {}
for name, kind in specs:
    perm_all = make_orders(kind, P)
    for seed in (42, 43, 44):
        ck = R + f"ckpt/ar_{name}_s{seed}.pt"
        if not os.path.exists(ck): continue
        os.environ["AR_DBL"] = "1" if name.endswith("_dbl") else "0"
        m = AR(); m.load_state_dict(torch.load(ck, map_location="cpu")); m.eval()
        with torch.no_grad():
            x = torch.gather(tk[te], 1, perm_all[te]); lg = m(x, perm_all[te], T[te])
            nll = F.cross_entropy(lg.reshape(-1, K), x.reshape(-1), reduction="none").reshape(len(te), N).mean(0).numpy()
        out[f"{name}_s{seed}"] = nll; print(name, seed, round(float(nll.mean()), 4), flush=True)
np.savez(out_p, **out); print("saved", len(out))
