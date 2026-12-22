# Do the paper's results depend on our initialisation and mechanism form? Refit MIWAE, not-MIWAE high and linear with Glorot weights, zero bias and logit W(x-b); same data, splits and scores as stage 4.
# Rule, fixed 22 Dec 2026 before any result: conclusions are called robust if the usual check still costs at least 5% on average over these 15 runs and the weighted audit at k=100 costs at most 2%.
import json,time,os,numpy as np,torch,torch.nn as nn,stage4 as q
s=q.s; CF=s.CF; Net0=s.Net
class NetA(Net0):
    def __init__(v,d,assume,cf):
        super().__init__(d,assume,cf)
        for m in v.modules():
            if isinstance(m,nn.Linear): nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        r=(6/(1+d))**.5; v.a.data.uniform_(-r,r); v.b.data.uniform_(-r,r)
        if assume=="linear": nn.init.xavier_uniform_(v.W); nn.init.zeros_(v.b)
    def miss_logit(v,x): return x@v.W.T+v.b if v.assume=="linear" else nn.functional.softplus(v.a)*(x-v.b)
def one(nm,X,cond,seed):
    f=f"{q.HERE}/sens/{nm}_{cond}_{seed}.npz"
    if os.path.exists(f): return f
    torch.set_num_threads(1); torch.set_flush_denormal(True); CO=["rate 10","rate 50","threshold","low","mixed","weak","base"]
    rng=np.random.default_rng([seed,CO.index(cond),41]); X=X[rng.permutation(len(X))[:3000]]; Z=(X-X.mean(0))/X.std(0); H=q.mask(Z,cond,rng); n1,n2=(np.cumsum(CF["split"])[:2]*len(X)).astype(int); tr,ck,te=slice(0,n1),slice(n1,min(n2,n1+600)),slice(n2,n2+600)
    Xo=np.where(H,np.nan,X); mu,sd=np.nanmean(Xo[tr],0),np.nanstd(Xo[tr],0); T,Zo=(X-mu)/sd,(Xo-mu)/sd; ex=(rng.random(H[ck].shape)<.3)&~H[ck]; Zc=np.where(ex,np.nan,Zo[ck]); mt=H[te]; y,yc=T[te][mt],T[ck][ex]
    old=np.load(f"{q.HERE}/runs/{nm}_{cond}_{seed}.npz"); assert len(old["L"])==len(y); L=old["L"][:,:7].astype(float); ch=old["check"][:7].copy(); L0,ch0=L.copy(),ch.copy(); S={}; s.Net=NetA
    for n,a in [("MIWAE",None),("not-MIWAE high","self+"),("not-MIWAE linear","linear")]:
        v=s.Deep(a,CF).fit(Zo[tr],seed); D=np.sort(q.deep_draw(v,Zo[te],100)[0][:,mt].T.astype(float),1); C=np.sort(q.deep_draw(v,Zc,100)[0][:,ex].T.astype(float),1); j=s.NAMES.index(n); L[:,j]=s.emp_crps(D,y); ch[j]=s.emp_crps(C,yc).mean(); S[n]=D
    s.Net=Net0
    np.savez_compressed(f,L=L.astype(np.float32),L0=L0.astype(np.float32),check=ch,check0=ch0,est=s.gaps(S["MIWAE"],S["not-MIWAE high"])[0].mean(),est0=old["pert_est"][:,0].mean(),B0=old["B"][:,0]); return f
def main():
    from joblib import Parallel,delayed
    os.makedirs(q.HERE+"/sens",exist_ok=True)
    old=s.DATA; new=q.new_data(); D={**old,**new}; jobs=[(d,c,10) for c in ("rate 50","threshold") for d in old]+[(d,"base",10) for d in new]
    for i,(d,c,sd) in enumerate(jobs,1): f=one(d,D[d],c,sd); z=np.load(f); m,m0=z["L"].mean(0),z["L0"].mean(0); print(i,d,c,"deep CRPS ours",m0[4:].round(3),"authors' set-up",m[4:].round(3),"cost of check %.1f -> %.1f"%(100*(m0[z["check0"].argmin()]/m0.min()-1),100*(m[z["check"].argmin()]/m.min()-1)),flush=True)
