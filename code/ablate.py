# Which difference from the authors' code explains the banknote gap? P: missingness logit W(x-b) with Glorot-style start (theirs) instead of Wx+b from 0/-1 (ours). G: Glorot layer weights, zero bias (Keras default). L: encoder log-variance clamp at +-10 and no variance floor.
import json,time,numpy as np,torch,torch.nn as nn,validate as v
Net0=v.NS["Net"]; T=v.NS["tensors"]
def make(flags):
    class N(Net0):
        def __init__(s,d,assume,cf):
            super().__init__(d,assume,cf)
            if "G" in flags:
                for m in s.modules():
                    if isinstance(m,nn.Linear): nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
            if "P" in flags:
                r=(6/(1+d))**.5; s.a.data.uniform_(-r,r); s.b.data.uniform_(-r,r)
        def miss_logit(s,x): return nn.functional.softplus(s.a)*(x-s.b) if "P" in flags and s.assume=="self+" else super().miss_logit(x)
    return N
def one(name,flags,sd):
    import inspect
    torch.set_num_threads(1); torch.set_flush_denormal(True); t0=time.time(); X=v.data(name); Z=(X-X.mean(0))/X.std(0); Z=Z[np.random.default_rng(0).permutation(len(Z))]; H=np.zeros(Z.shape,bool); q=Z.shape[1]//2; H[:,:q]=Z[:,:q]>0
    N=make(flags)
    if "L" in flags:
        src=inspect.getsource(v) and v.C[5]; ns=dict(v.NS); exec(src.replace("lv.clamp(-8, 4)","lv.clamp(-10, 10)"),ns); base=ns["Net"]; N.sample=base.sample
    v.NS["Net"]=N
    m=v.NS["Deep"]("self+",dict(v.NS["CF"],act="tanh",mask_in=False,batch=16,steps=100000,lr_miss=1e-3,floor=0. if "L" in flags else 1e-4)).fit(np.where(H,np.nan,Z),sd); x,o=T(np.where(H,np.nan,Z)); P=[]
    with torch.no_grad():
        for i in range(0,len(x),50): _,lw,mu=m.net.sample(x[i:i+50],o[i:i+50],2000,torch.ones_like(o[i:i+50])); P.append((torch.softmax(lw,0)[...,None]*mu).sum(0).numpy())
    v.NS["Net"]=Net0
    return dict(data=name,flags=flags or "ours",seed=sd,rmse=round(float(np.sqrt(((np.concatenate(P)-Z)[H]**2).mean())),3),slope=nn.functional.softplus(m.net.a).detach().numpy()[:q].round(1).tolist(),sec=round(time.time()-t0))
def main():
    from joblib import Parallel,delayed
    jobs=[("Banknote",f,s) for s in (0,1) for f in ("P","G","PG")]+[("Banknote","PGL",0),("Banknote","PG",2),("Banknote","",0)]; R=[]
    for r in Parallel(n_jobs=1,return_as="generator_unordered")(delayed(one)(*j) for j in jobs): R.append(r); json.dump(R,open("ablate.json","w")); print(r,flush=True)
