
import sys,os,time,warnings,numpy as np,pandas as pd,torch
import stage4 as g; s=g.s; CF=g.CF; H=g.HERE; N=os.path.join(os.path.dirname(H),"nhanes")
SU=dict(zip(range(1999,2018,2),["","_B","_C","_D","_E","_F","_G","_H","_I","_J"]))
rd=lambda f,y: pd.read_sas(f"{N}/{f}{SU[y]}.xpt",format="xport")
def tables():
    A=[];B=[]
    for y in SU:
        d=rd("DEMO",y)[["SEQN","RIAGENDR","RIDAGEYR","RIDRETH1"]].merge(rd("BMX",y)[["SEQN","BMXWT","BMXHT","BMXBMI","BMXWAIST"]],on="SEQN").merge(rd("WHQ",y)[["SEQN","WHD010","WHD020"]],on="SEQN"); d["cycle"]=y; A.append(d)
        if y<2005 or y==2009: continue
        q=rd("DIQ",y)[["SEQN","DIQ280","DIQ300S","DIQ300D","DID320"]]; q=q[q.DIQ300S.notna()]
        e=q.merge(d.drop(columns=["WHD010","WHD020"]),on="SEQN").merge(rd("GHB",y)[["SEQN","LBXGH"]],on="SEQN",how="left").merge(rd("TRIGLY",y)[["SEQN","LBDLDL"]],on="SEQN",how="left")
        b=rd("BPX",y); 
        for n,c in(("SBP","BPXSY"),("DBP","BPXDI")): v=b[[f"{c}{i}" for i in(1,2,3)]].where(lambda t:t>1); b[n]=v.mean(axis=1)
        B.append(e.merge(b[["SEQN","SBP","DBP"]],on="SEQN",how="left"))
    A,B=pd.concat(A),pd.concat(B); A=A[(A.RIDAGEYR>=20)&A.BMXWT.notna()&A.BMXHT.notna()]; B=B[B.RIDAGEYR>=20]
    def cov(d,body): 
        c=[d.RIDAGEYR,(d.RIAGENDR==2)*1.]+[(d.RIDRETH1==k)*1. for k in(1,2,4,5)]+[d.cycle*1.]+([d.BMXBMI.fillna(d.BMXBMI.mean()),d.BMXWAIST.fillna(d.BMXWAIST.mean())] if body else []); return np.column_stack(c)
    dk=(777,999,5555,7777,9999,77777,99999); out={}
    def mk(d,pairs,body):
        ok=np.ones(len(d),bool)
        for t,q in pairs: ok&=(d[t].notna()&d[q].notna()&(d[q]!=6666)).values
        d=d[ok]; T=np.column_stack([d[t] for t,_ in pairs]+[cov(d,body)]).astype(float); m=np.zeros(T.shape,bool)
        for j,(_,q) in enumerate(pairs): m[:,j]=d[q].isin(dk).values
        return T,m,[t for t,_ in pairs]
    out["blood pressure"]=mk(B,[("SBP","DIQ300S"),("DBP","DIQ300D")],True); out["HbA1c"]=mk(B,[("LBXGH","DIQ280"),],True); out["LDL"]=mk(B,[("LBDLDL","DID320")],True); out["body"]=mk(A,[("BMXHT","WHD010"),("BMXWT","WHD020")],False); return out
NM=["MICE","MICE +0.5","MICE -0.5","Donors","CCMV","MIWAE","not-MIWAE high","not-MIWAE low","not-MIWAE linear"]
def run(nm,seed):
    f=f"{H}/s6/{nm.replace(' ','_')}_{seed}.npz"
    if os.path.exists(f): return f
    os.makedirs(H+"/s6",exist_ok=True); torch.set_num_threads(1); torch.set_flush_denormal(True); t0=time.time(); T,m,tg=tables()[nm]; rng=np.random.default_rng([seed,97]); p=rng.permutation(len(T)); T,m=T[p],m[p]; n=len(T); c=np.zeros(n,bool); c[:int(.3*n)]=True
    Xo=np.where(m,np.nan,T); mu,sd=np.nanmean(Xo[~c],0),np.nanstd(Xo[~c],0); T,Xo=(T-mu)/sd,(Xo-mu)/sd; tr=Xo[~c]; mr=np.where(m.any(1))[0]; blocks=[("true",None,Xo[mr],T[mr],m[mr])]
    for j in range(len(tg)):
        r=np.where(c&~m[:,j])[0][:1000]; Z=Xo[r].copy(); Z[:,j]=np.nan; h=np.zeros(Z.shape,bool); h[:,j]=True; blocks.append(("check",j,Z,T[r],h))
    D={k:[] for k in NM}
    M=s.Mice().fit(tr,seed)
    dt=tr[np.random.default_rng(seed).permutation(len(tr))[:8000]]; CF["donors"]=30; dn=s.Donors().fit(dt,seed); cc=g.CCMV().fit(tr,seed)
    for b in blocks:
        q=g.mice_draw(M,b[2],100); D["MICE"].append(q); D["MICE +0.5"].append(q+.5); D["MICE -0.5"].append(q-.5); D["Donors"].append(dn.draw(b[2],100)); D["CCMV"].append(cc.draw(b[2],100))
    for k,a,sg in(("MIWAE",None,1),("not-MIWAE high","self+",1),("not-MIWAE low","self+",-1),("not-MIWAE linear","linear",1)):
        v=s.Deep(a,CF).fit(sg*tr,seed)
        for b in blocks: D[k].append(sg*g.deep_draw(v,sg*b[2],100)[0])
    o={}
    for i,b in enumerate(blocks):
        for j in(range(len(tg)) if b[1] is None else [b[1]]):
            r=b[4][:,j]; L=np.column_stack([s.emp_crps(np.sort(D[k][i][:,r,j].T.astype(float),1),b[3][r,j]) for k in NM]); o[f"{b[0]}_{tg[j]}"]=L.astype(np.float32)
            if b[0]=="true": o["y_"+tg[j]]=b[3][r,j]
    np.savez_compressed(f,**o,sec=time.time()-t0); return f
def main():
    from joblib import Parallel,delayed
    J=[(d,x) for x in range(30,35) for d in("blood pressure","HbA1c","LDL","body")]; t0=time.time()
    for i,_ in enumerate(Parallel(n_jobs=2,return_as="generator_unordered")(delayed(run)(*j) for j in J),1): print(i,len(J),round((time.time()-t0)/60,1),flush=True)
if __name__=="__main__": print("import and call main()")
