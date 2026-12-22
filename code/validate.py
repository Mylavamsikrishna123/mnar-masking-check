# V rules, fixed 22 Dec 2026 before any result of this script:
# V1 (published): RMSE within 0.10 of Ipsen et al. 2021 Table 1 (MIWAE; not-MIWAE self-masking, sign known), reported for every dataset whatever comes out. 1 seed, 2,000 importance samples (theirs: 5 runs, 10,000).
# V2 (known truth): on 5 correlated normals with logistic self-masking, not-MIWAE high is closer to the exact conditional law than MIWAE, and the error of the truth-free estimate stays inside the bound 2*sqrt(estimate*rho).
import json, os, io, sys, time, zipfile, numpy as np, pandas as pd, torch
os.environ["MPLBACKEND"]="Agg"
HERE=os.path.dirname(os.path.abspath(__file__)); RES=os.path.join(HERE,"..","notebooks")
nb=json.load(open(RES+"/stage1_masked_check_colab.ipynb")); C=["".join(c["source"]) for c in nb["cells"]]
NS={"__name__":"s1"}; exec(C[1].replace("USE_DRIVE = True","USE_DRIVE = False").replace('Path("stage1_results")','Path("%s/v")'%HERE),NS); exec(C[5],NS)
def uci(p):
    import urllib.request; f=f"{HERE}/{p.split('/')[0]}.zip"
    if not os.path.exists(f): open(f,"wb").write(urllib.request.urlopen(f"https://archive.ics.uci.edu/static/public/{p}.zip",timeout=180).read())
    return zipfile.ZipFile(f)
def data(n):
    if n=="Red wine": X=pd.read_csv(io.BytesIO(uci("186/wine+quality").read("winequality-red.csv")),sep=";").iloc[:,:11]
    if n=="Concrete": X=pd.read_excel(io.BytesIO(uci("165/concrete+compressive+strength").read("Concrete_Data.xls"))).iloc[:,:8]
    if n=="Banknote": X=pd.read_csv(io.BytesIO(uci("267/banknote+authentication").read("data_banknote_authentication.txt")),header=None).iloc[:,:4]
    if n=="Breast cancer":
        from sklearn.datasets import load_breast_cancer; return load_breast_cancer().data
    return X.astype(float).values
PUB={"Red wine":(1.62,1.07),"Concrete":(1.66,1.12),"Banknote":(1.19,.74),"Breast cancer":(1.20,.76)}
def published(n,assume,sd=0):
    torch.set_num_threads(1); torch.set_flush_denormal(True); t0=time.time(); X=data(n); Z=(X-X.mean(0))/X.std(0); Z=Z[np.random.default_rng(0).permutation(len(Z))]; H=np.zeros(Z.shape,bool); q=Z.shape[1]//2; H[:,:q]=Z[:,:q]>0
    v=NS["Deep"](assume,dict(NS["CF"],act="tanh",mask_in=False,batch=16,steps=100000,lr_miss=1e-3,floor=1e-4)).fit(np.where(H,np.nan,Z),sd); x,o=NS["tensors"](np.where(H,np.nan,Z)); P=[]
    with torch.no_grad():
        for i in range(0,len(x),50): _,lw,m=v.net.sample(x[i:i+50],o[i:i+50],2000,torch.ones_like(o[i:i+50])); P.append((torch.softmax(lw,0)[...,None]*m).sum(0).numpy())
    return dict(kind="published",data=n,model="not-MIWAE" if assume else "MIWAE",rmse=float(np.sqrt(((np.concatenate(P)-Z)[H]**2).mean())),published=PUB[n][1 if assume else 0],rows=len(Z),sec=time.time()-t0)
def oracle(seed,b=1.5,d=5,n=3000):
    import stage4 as q, s3code as s
    torch.set_num_threads(1); torch.set_flush_denormal(True); rng=np.random.default_rng([seed,77]); Sg=.5*np.ones((d,d))+.5*np.eye(d); Z=rng.multivariate_normal(np.zeros(d),Sg,n); A=np.array([q.brentq(lambda a:q.expit(b*Z[:,j]+a).mean()-.3,-60,60) for j in range(d)]); H=rng.random(Z.shape)<q.expit(b*Z+A)
    Xo=np.where(H,np.nan,Z); tr=slice(0,1500); te=slice(1500,2100); mu,sd=np.nanmean(Xo[tr],0),np.nanstd(Xo[tr],0); T,Zo=(Z-mu)/sd,(Xo-mu)/sd; X=Xo[te]; mt=H[te]; O=np.repeat(X[None],400,0)
    for i in range(len(X)):                                   # exact law of the missing cells: conditional normal, reweighted by the known mechanism
        u=np.where(mt[i])[0]; o=np.where(~mt[i])[0]
        if not len(u): continue
        K=Sg[np.ix_(u,o)]@np.linalg.inv(Sg[np.ix_(o,o)]) if len(o) else np.zeros((len(u),0)); m=K@X[i,o]; S=Sg[np.ix_(u,u)]-K@Sg[np.ix_(o,u)]; D=rng.multivariate_normal(m,S,20000); w=q.expit(b*D+A[u]).prod(1); O[:,i,u]=D[rng.choice(20000,400,p=w/w.sum())]
    y=T[te][mt]; S={"exact":np.sort(((O-mu)/sd)[:,mt].T,1)}
    for nm,a in [("MIWAE",None),("not-MIWAE high","self+"),("not-MIWAE linear","linear")]: S[nm]=np.sort(q.deep_draw(s.Deep(a,s.CF).fit(Zo[tr],seed),Zo[te],100)[0][:,mt].T.astype(float),1)
    L={k:s.emp_crps(v,y).mean() for k,v in S.items()}; gp=lambda a,c: s.gaps(S[a],S[c])[0].mean()
    r=dict(kind="oracle",seed=seed,**{"crps "+k:v for k,v in L.items()})
    for g in ("not-MIWAE high","not-MIWAE linear"): r.update({f"estimate {g}":gp("MIWAE",g),f"harm {g}":L["MIWAE"]-L[g],f"rho {g}":gp(g,"exact")})
    r["dist MIWAE to exact"]=gp("MIWAE","exact"); return r
def go(j): return published(*j[1:]) if j[0]=="p" else oracle(j[1])
def main():
    from joblib import Parallel,delayed
    jobs=[("o",i) for i in range(5)]+[("p",n,a) for n in PUB for a in (None,"self+")]+[("p",n,"self+",sd) for n in ("Concrete","Banknote") for sd in (1,2)]; R=[]
    for r in Parallel(n_jobs=2,return_as="generator_unordered")(delayed(go)(j) for j in jobs): R.append(r); json.dump(R,open(HERE+"/validate.json","w"),default=float); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
