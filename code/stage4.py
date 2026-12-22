
import sys, os, time, io, zipfile, warnings, urllib.request
import numpy as np, pandas as pd, torch
from scipy.special import expit
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import contextlib
with contextlib.redirect_stdout(io.StringIO()): import s3code as s
HERE = os.path.dirname(os.path.abspath(__file__)); CF = s.CF
def uci(path):
    p = f"{HERE}/{path.split('/')[0]}.zip"
    if not os.path.exists(p): open(p, "wb").write(urllib.request.urlopen(f"https://archive.ics.uci.edu/static/public/{path}.zip", timeout=180).read())
    return zipfile.ZipFile(p)
def new_data():
    from scipy.io import arff
    from sklearn.datasets import load_breast_cancer
    b = pd.DataFrame(arff.loadarff(io.StringIO(uci("602/dry+bean+dataset").read("DryBeanDataset/Dry_Bean_Dataset.arff").decode("utf8", "ignore")))[0]).iloc[:, :16].astype(float)
    c = pd.read_excel(io.BytesIO(uci("165/concrete+compressive+strength").read("Concrete_Data.xls"))).iloc[:, :8].astype(float)
    return {"Dry bean": b.drop_duplicates().values, "Breast cancer": load_breast_cancer().data, "Concrete": c.drop_duplicates().values}
def cal(z, f, rate): return expit(f + brentq(lambda a: expit(f+a).mean()-rate, -80, 80))
def mask(Z, cond, rng):
    n, d = Z.shape; R = {"rate 10": .1, "rate 50": .5}.get(cond, .3); P = np.empty((n, d))
    for j in range(d):
        z = Z[:, j]
        if cond == "threshold": hi = z > np.quantile(z, .7); q = hi.mean(); P[:, j] = np.where(hi, .9, max(0, (.3-.9*q)/(1-q)))
        elif cond == "mixed":
            t = j % 5; P[:, j] = [lambda: cal(z, 1.5*z, R), lambda: cal(z, -1.5*z, R), lambda: cal(z, 2*np.abs(z), R), lambda: np.full(n, R), lambda: cal(z, z+Z[:, (j+1) % d], R)][t]()
        else: P[:, j] = cal(z, {"low": -1.5, "weak": .25}.get(cond, 1.5)*z, R)
    return rng.random(Z.shape) < P
class CCMV(s.CCMV):
    def fit(v, X, seed):
        C = X[~np.isnan(X).any(1)]; d = X.shape[1]; v.n_complete = len(C); v.rng = np.random.default_rng(seed)
        if len(C) >= 2*d: v.mu, v.S = C.mean(0), np.cov(C, rowvar=False)+1e-6*np.eye(d)
        else: v.mu, v.S = np.nanmean(X, 0), np.diag(np.nanvar(X, 0)+1e-6)       # too few complete rows: independent normals from observed values
        return v
def mice_draw(m, X, M):
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); return m.m.transform(np.tile(X, (M, 1))).reshape(M, *X.shape).astype(np.float32)
def deep_draw(v, X, M):
    # as in stage 3, in small chunks for speed
    x, o = s.tensors(X); kn = torch.ones_like(o); out = np.empty((M, *X.shape), np.float32); ess = np.zeros(len(x))
    @torch.no_grad()
    def go(idx, L, size):
        for i in range(0, len(idx), size):
            j = idx[i:i+size]; t = torch.tensor(j); xs, lw = v.net.sample(x[t], o[t], L, kn[t]); w = torch.softmax(lw, 0); ess[j] = (1/(w**2).sum(0)).numpy()
            out[:, j] = xs.gather(0, torch.multinomial(w.T, M, replacement=True).T[..., None].expand(-1, -1, v.net.d)).numpy()
    go(np.arange(len(x)), 1000, 8); e1 = ess.copy(); low = np.where(ess < 100)[0]
    if len(low): go(low, 10000, 1)
    return out, e1, ess
S7 = s.NAMES
S12 = S7 + ["MICE +0.25", "MICE +1", "MIWAE +0.5", "Donors 5", "MIWAE again"]
S24 = S12 + ["MICE -0.5", "MICE +0.75", "MIWAE -0.5", "MIWAE +0.25", "MIWAE +1", "Donors 100", "Donors +0.5", "CCMV +0.5", "MIWAE wide 1.5", "not-MIWAE high wide 1.5", "not-MIWAE high narrow 0.5", "not-MIWAE high -0.25"]
PERT = [(1., 0.), (.25, 0.), (.5, 0.), (.75, 0.), (1.5, 0.), (2., 0.), (1., -.5), (1., -.25), (1., .25), (1., .5)]       # spread factor, shift (SD) applied to not-MIWAE high
def spread(S, c, b): m = np.median(S, 1, keepdims=True); return m + c*(S-m) + b
def run(nm, X, cond, seed):
    f = f"{HERE}/runs/{nm}_{cond}_{seed}.npz"
    if os.path.exists(f): return f
    torch.set_num_threads(1); torch.set_flush_denormal(True); t0 = time.time(); CO = ["rate 10", "rate 50", "threshold", "low", "mixed", "weak", "base"]
    rng = np.random.default_rng([seed, CO.index(cond), 41]); X = X[rng.permutation(len(X))[:3000]]; Z = (X-X.mean(0))/X.std(0); H = mask(Z, cond, rng)
    n1, n2 = (np.cumsum(CF["split"])[:2]*len(X)).astype(int); tr, ck, te = slice(0, n1), slice(n1, min(n2, n1+600)), slice(n2, n2+600)
    Xo = np.where(H, np.nan, X); mu, sd = np.nanmean(Xo[tr], 0), np.nanstd(Xo[tr], 0); T, Zo = (X-mu)/sd, (Xo-mu)/sd
    ex = (rng.random(H[ck].shape) < .3) & ~H[ck]; Zc = np.where(ex, np.nan, Zo[ck]); mt = H[te]; y, yc = T[te][mt], T[ck][ex]; S, Sc, E = {}, {}, {}
    def keep(n, Dt, Dc): S[n] = np.sort(Dt[:, mt].T.astype(np.float64), 1); Sc[n] = np.sort(Dc[:, ex].T.astype(np.float64), 1)
    def der(n, base, c=1., b=0.): S[n], Sc[n] = spread(S[base], c, b), spread(Sc[base], c, b)
    m = s.Mice().fit(Zo[tr], seed); keep("MICE", mice_draw(m, Zo[te], 100), mice_draw(m, Zc, 100)); der("MICE shifted", "MICE", 1, .5)
    for n, k in [("Donors", 30), ("Donors 5", 5), ("Donors 100", 100)]:
        CF["donors"] = k; v = s.Donors().fit(Zo[tr], seed); keep(n, v.draw(Zo[te], 100), v.draw(Zc, 100))
    CF["donors"] = 30; v = CCMV().fit(Zo[tr], seed); nc = v.n_complete; keep("CCMV", v.draw(Zo[te], 100), v.draw(Zc, 100))
    for n, a in [("MIWAE", None), ("not-MIWAE high", "self+"), ("not-MIWAE linear", "linear")]:
        v = s.Deep(a, CF).fit(Zo[tr], seed); (Dt, e1, e2), (Dc, _, _) = deep_draw(v, Zo[te], 100), deep_draw(v, Zc, 100); keep(n, Dt, Dc); E[n] = (e1, e2)
        if n == "MIWAE": keep("MIWAE again", deep_draw(v, Zo[te], 100)[0], deep_draw(v, Zc, 100)[0])
    for n, b, c, d in [("MICE +0.25", "MICE", 1, .25), ("MICE +1", "MICE", 1, 1), ("MIWAE +0.5", "MIWAE", 1, .5), ("MICE -0.5", "MICE", 1, -.5), ("MICE +0.75", "MICE", 1, .75), ("MIWAE -0.5", "MIWAE", 1, -.5), ("MIWAE +0.25", "MIWAE", 1, .25),
                       ("MIWAE +1", "MIWAE", 1, 1), ("Donors +0.5", "Donors", 1, .5), ("CCMV +0.5", "CCMV", 1, .5), ("MIWAE wide 1.5", "MIWAE", 1.5, 0), ("not-MIWAE high wide 1.5", "not-MIWAE high", 1.5, 0), ("not-MIWAE high narrow 0.5", "not-MIWAE high", .5, 0), ("not-MIWAE high -0.25", "not-MIWAE high", 1, -.25)]: der(n, b, c, d)
    L = np.column_stack([s.emp_crps(S[n], y) for n in S24]); chk = np.array([s.emp_crps(Sc[n], yc).mean() for n in S24]); A = np.stack([S[n] for n in S24]).astype(np.float32); B = np.zeros((len(y), 3))
    for i in range(24):                                        # equal draw counts: W1 is the mean gap between sorted draws
        for j in range(i): w = 2*np.abs(A[i]-A[j]).mean(1); g = 0 if i < 7 else 1 if i < 12 else 2; B[:, g] = np.maximum(B[:, g], w)
    B = np.maximum.accumulate(B, 1)
    G = S["not-MIWAE high"]; est = {n: s.gaps(S["MIWAE"], S[n])[0] for n in ["not-MIWAE linear", "MICE shifted", "CCMV"]}
    pe = np.column_stack([s.gaps(S["MIWAE"], spread(G, c, b))[0] for c, b in PERT]); pl = np.column_stack([s.emp_crps(spread(G, c, b), y) for c, b in PERT])
    pit = np.column_stack([(S[n] <= y[:, None]).mean(1) for n in S7])
    np.savez_compressed(f, L=L.astype(np.float32), B=B.astype(np.float32), check=chk, est_lin=est["not-MIWAE linear"].astype(np.float32), pert_est=pe.astype(np.float32), pert_loss=pl.astype(np.float32), pit=pit.astype(np.float32),
                        var=np.where(mt)[1], row=np.where(mt)[0], n_complete=nc, rate=H.mean(), ess1=np.stack([E[n][0] for n in E]).astype(np.float32), ess2=np.stack([E[n][1] for n in E]).astype(np.float32), sec=time.time()-t0)
    return f
def main():
    from joblib import Parallel, delayed
    old = s.DATA; new = new_data(); D = {**old, **new}
    jobs = [(d, c, sd) for sd in (10, 11) for c in ["rate 10", "rate 50", "threshold", "low", "mixed", "weak"] for d in old] ; jobs += [(d, c, sd) for sd in (10, 11) for d in new for c in ["base", "mixed"]]
    jobs.sort(key=lambda j: j[2]); t0 = time.time()
    for i, _ in enumerate(Parallel(n_jobs=2, return_as="generator_unordered")(delayed(run)(d, D[d], c, sd) for d, c, sd in jobs), 1): print(f"{i}/{len(jobs)} {(time.time()-t0)/60:.1f} min", flush=True)
