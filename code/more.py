import stage4 as q, time
from joblib import Parallel, delayed
old=q.s.DATA; new=q.new_data(); D={**old,**new}
jobs=[(d,c,sd) for sd in (12,13,14) for c in ["rate 10","rate 50","threshold","low","mixed","weak"] for d in old]+[(d,c,sd) for sd in (12,13,14) for d in new for c in ["base","mixed"]]
jobs.sort(key=lambda j:j[2]); t0=time.time()
def main():
    for i,_ in enumerate(Parallel(n_jobs=2,return_as="generator_unordered")(delayed(q.run)(d,D[d],c,sd) for d,c,sd in jobs),1): print(f"{i}/{len(jobs)} {(time.time()-t0)/60:.1f} min",flush=True)
