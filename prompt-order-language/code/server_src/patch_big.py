import shutil
R = "$ROOT/src/"
# ar.py: model size from environment variables (defaults unchanged)
p = R + "ar.py"; shutil.copy(p, R + "ar_orig2.py"); s = open(p).read()
a = "    def __init__(s,d=128,L=4,H=4,ff=512,dr=0.1,noposemb=False):"
b = "    def __init__(s,d=int(__import__('os').environ.get('AR_D',128)),L=int(__import__('os').environ.get('AR_L',4)),H=int(__import__('os').environ.get('AR_H',4)),ff=int(__import__('os').environ.get('AR_FF',512)),dr=0.1,noposemb=False):"
assert s.count(a) == 1; open(p, "w").write(s.replace(a, b))
# ml_train.py: --tag in the run name
p = R + "ml_train.py"; shutil.copy(p, R + "ml_train_orig2.py"); s = open(p).read()
reps = [('ap.add_argument("--seed",type=int,default=42);', 'ap.add_argument("--seed",type=int,default=42); ap.add_argument("--tag",default="");'),
        ('name=f"ml_{a.mode}_s{a.seed}"', 'name=f"ml_{a.mode}{a.tag}_s{a.seed}"')]
for x, y in reps:
    assert s.count(x) == 1, x; s = s.replace(x, y)
open(p, "w").write(s); print("patched")
