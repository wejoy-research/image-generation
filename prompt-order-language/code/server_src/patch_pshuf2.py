import shutil
p = "$ROOT/src/ar.py"; shutil.copy(p, p.replace("ar.py", "ar_orig3.py")); s = open(p).read()
a = '    if kind=="pshuf":'
b = '    if kind=="pshuf2":  # second, independent shuffle pairing (seed 8) to measure the variance due to the pairing\n        pi=torch.randperm(n,generator=torch.Generator().manual_seed(8)); return torch.argsort(sal[pi],dim=1,descending=True,stable=True)\n    if kind=="pshuf":'
assert s.count(a) == 1; open(p, "w").write(s.replace(a, b)); print("patched pshuf2")
