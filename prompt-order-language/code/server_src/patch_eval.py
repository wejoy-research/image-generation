import shutil
p = "$ROOT/src/evaluate.py"
shutil.copy(p, p.replace("evaluate.py", "evaluate_orig.py"))
s = open(p).read()
reps = [
    ('ap.add_argument("--reps",type=int,default=5)', 'ap.add_argument("--reps",type=int,default=5); ap.add_argument("--temp",type=float,default=1.0); ap.add_argument("--tag",default="")'),
    ('torch.multinomial(F.softmax(lg,-1),1)', 'torch.multinomial(F.softmax(lg/a.temp,-1),1)'),
    ('logs/eval_{a.name}.json', 'logs/eval_{a.name}{a.tag}.json'),
    ('figs/samples_{a.name}.png', 'figs/samples_{a.name}{a.tag}.png'),
]
for a, b in reps:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open(p, "w").write(s); print("patched")
