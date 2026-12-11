import shutil
R = "$ROOT/src/"
# ---------------- ar.py: own-cell embedding of the previous token (AR_DBL=1), new order kinds
p = R + "ar.py"; shutil.copy(p, R + "ar_orig4.py"); s = open(p).read()
a = '    raise ValueError(kind)'
b = '''    if kind.startswith("kord"):  # K distinct fixed random permutations assigned to images uniformly at random (variability sweep)
        K_=int(kind[4:]); g=torch.Generator().manual_seed(seed_perm+2); perms=torch.argsort(torch.rand(K_,N,generator=g),dim=1); return perms[torch.randint(0,K_,(n,),generator=g)]
    if kind=="mfirst":  # ONE fixed order: cells sorted by the MEAN predicted relevance over all prompts (text-independent relevance prior)
        return torch.argsort(sal.mean(0,keepdim=True),dim=1,descending=True,stable=True).repeat(n,1)
    if kind=="pshufl":  # prompt-LAST order of a randomly paired other prompt (control for prompt-last; pairing seed 7)
        pi=torch.randperm(n,generator=torch.Generator().manual_seed(7)); return torch.argsort(sal[pi],dim=1,descending=False,stable=True)
    raise ValueError(kind)'''
assert s.count(a) == 1; s = s.replace(a, b)
a = "        s.tok=nn.Embedding(K+1,d); s.cell=nn.Embedding(N,d); s.step=nn.Embedding(N+1,d); s.txt=nn.Linear(512,d)\n"
b = a + "        s.dbl=__import__('os').environ.get('AR_DBL','0')=='1'\n        if s.dbl: s.pcell=nn.Embedding(N+1,d)   # own-cell embedding of the previous token (sigma-GPT-style double position encoding); index N = start symbol\n"
assert s.count(a) == 1; s = s.replace(a, b)
a = "        if not s.noposemb: x=x+s.cell(perm)\n"
b = a + "        if s.dbl: x=x+s.pcell(torch.cat([torch.full((B,1),N,device=perm.device,dtype=perm.dtype),perm[:,:-1]],1))\n"
assert s.count(a) == 1; s = s.replace(a, b)
open(p, "w").write(s)
# ---------------- evaluate.py: independent sampling seed
p = R + "evaluate.py"; shutil.copy(p, R + "evaluate_orig2.py"); s = open(p).read()
a = 'ap.add_argument("--tag",default="")'
assert s.count(a) == 1; s = s.replace(a, a + '; ap.add_argument("--samp_seed",type=int,default=0)')
a = "a=ap.parse_args(); torch.manual_seed(0)"
assert s.count(a) == 1; s = s.replace(a, "a=ap.parse_args(); torch.manual_seed(a.samp_seed)")
open(p, "w").write(s)
print("patched ar.py and evaluate.py")
