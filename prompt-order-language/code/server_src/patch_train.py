import shutil
p = "$ROOT/src/ml_train.py"
shutil.copy(p, p.replace("ml_train.py", "ml_train_orig.py"))
s = open(p).read()
reps = [
    ('choices=["en","mixed","hi","bn"]', 'choices=["en","mixed","hi","bn","null"]'),
    ('def txt(idx):\n', 'def txt(idx):\n    if a.mode=="null": return torch.zeros(len(idx),512,device=dev)\n'),
    ('m(x,perm[idx],E[l][idx])', 'm(x,perm[idx],E[l][idx]*(0.0 if a.mode=="null" else 1.0))'),
]
for a, b in reps:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open(p, "w").write(s); print("patched ml_train")
