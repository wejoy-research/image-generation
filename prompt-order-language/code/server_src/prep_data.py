import glob, io, json, numpy as np, pyarrow.parquet as pq
from PIL import Image
from multiprocessing import Pool
R="$ROOT/"
def dec(b):
    im=Image.open(io.BytesIO(b)).convert("RGB")
    return np.asarray(im.resize((64,64), Image.LANCZOS),dtype=np.uint8)
if __name__=="__main__":
    files=sorted(glob.glob(R+"data/celebahq_caption/data/*.parquet"))
    imgs=[];caps=[]
    with Pool(24) as p:
        for f in files:
            t=pq.read_table(f).to_pydict()
            if not imgs: print("columns",list(t.keys()), "img keys", list(t["image"][0].keys()))
            bs=[d["bytes"] for d in t["image"]]
            imgs+=p.map(dec,bs,chunksize=64); caps+=t["text"]
            print(f.split("/")[-1], len(imgs), flush=True)
    X=np.stack(imgs); print(X.shape,X.dtype)
    rng=np.random.RandomState(0); perm=rng.permutation(len(X))
    n=len(X); split={"test":perm[:1000].tolist(),"val":perm[1000:2000].tolist(),"train":perm[2000:].tolist()}
    np.save(R+"data/images64.npy",X)
    json.dump(caps,open(R+"data/captions.json","w")); json.dump(split,open(R+"data/split.json","w"))
    print({k:len(v) for k,v in split.items()})
    import statistics
    L=[len(c.split()) for c in caps]; print("caption words mean",statistics.mean(L),"min",min(L),"max",max(L))
    print("unique captions",len(set(caps)))
    for i in range(8): print(i,repr(caps[i]))
    # sample grid
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,8,figsize=(16,4.6))
    for k,a in enumerate(ax.flat): a.imshow(X[k]); a.set_title(caps[k][:38],fontsize=6); a.axis("off")
    plt.tight_layout(); plt.savefig(R+"figs/data_samples.png",dpi=90)
