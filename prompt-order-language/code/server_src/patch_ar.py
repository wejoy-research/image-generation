import shutil
p = "$ROOT/src/ar.py"
shutil.copy(p, p.replace("ar.py", "ar_orig.py"))
s = open(p).read()
reps = [
    ('    if kind=="pshuf":', '    if kind in ("prand","prand_dyn"):  # per-example random permutation (maximal order variability, unrelated to the prompt); fixed per example\n        return torch.argsort(torch.rand(n,N,generator=torch.Generator().manual_seed(seed_perm+1)),dim=1)\n    if kind=="pshuf":'),
    ('    def batch(idx):\n        p=perm[idx]; return torch.gather(tk[idx],1,p),p,T[idx]', '    def batch(idx,train=False):\n        p=torch.argsort(torch.rand(len(idx),N,device=dev),dim=1) if (train and a.order=="prand_dyn") else perm[idx]; return torch.gather(tk[idx],1,p),p,T[idx]'),
    ('x,p,t=batch(pr[i*bs:(i+1)*bs]);', 'x,p,t=batch(pr[i*bs:(i+1)*bs],train=True);'),
]
for a, b in reps:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open(p, "w").write(s); print("patched ar.py")
