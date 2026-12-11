"""FID of VQ-VAE reconstructions (tokenizer-only bound on achievable FID): reconstructions of 5,000 training images vs the real-image statistics (10,000 training images)."""
import json, sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "$ROOT/src"); R = "$ROOT/"; dev = "cuda"
from vqvae import VQVAE, load
from pytorch_fid.inception import InceptionV3
from scipy import linalg
X, sp = load(); tr = sp["train"]; vq = VQVAE().to(dev); vq.load_state_dict(torch.load(R + "ckpt/vqvae.pt")); vq.eval(); inc = InceptionV3([3]).to(dev).eval(); rr = np.load(R + "data/fid_real.npz")
def feats(u8):
    out = []
    with torch.no_grad():
        for i in range(0, len(u8), 250): out.append(inc(F.interpolate(u8[i:i + 250].to(dev).float() / 255, size=299, mode="bilinear", align_corners=False))[0].squeeze(-1).squeeze(-1).cpu().double())
    return torch.cat(out).numpy()
def fid(f):
    mu, sg = f.mean(0), np.cov(f, rowvar=False); cov, _ = linalg.sqrtm(sg.dot(rr["sigma"]), disp=False); cov = cov.real if np.iscomplexobj(cov) else cov
    return float(((mu - rr["mu"]) ** 2).sum() + np.trace(sg) + np.trace(rr["sigma"]) - 2 * np.trace(cov))
rec = []
with torch.no_grad():
    for i in range(0, 5000, 250):
        x = X[tr[10000 + i:10000 + i + 250]].to(dev).float() / 127.5 - 1; r = vq(x)[0]; rec.append(((r.clamp(-1, 1) + 1) * 127.5).round().byte().cpu())
real_other = torch.cat([X[tr[10000 + i:10000 + i + 250]] for i in range(0, 5000, 250)])   # different training images than those used for the reference statistics
out = {"fid_recon_5000": fid(feats(torch.cat(rec))), "fid_real_other_5000": fid(feats(real_other)), "note": "5,000 training images (indices 10000-14999 of the train split) vs reference stats of train[:10000]"}
json.dump(out, open(R + "logs/vq_fid.json", "w"), indent=1); print(out)
