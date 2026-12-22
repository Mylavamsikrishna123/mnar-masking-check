# 1. Settings
QUICK = False      #@param {type:"boolean"}
USE_DRIVE = False   #@param {type:"boolean"}
import os, io, math, time, json, zipfile, warnings, urllib.request
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib.pyplot as plt
from scipy.special import expit
from scipy.stats import norm, spearmanr
from scipy.optimize import brentq
from joblib import Parallel, delayed
from sklearn.metrics.pairwise import nan_euclidean_distances
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge

OUT = (Path(__file__).resolve().parent/"stage3_results")
if USE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive"); OUT = Path("/content/drive/MyDrive/stage3_results")
    except Exception as e: print("Google Drive not used:", type(e).__name__)
if QUICK: OUT = OUT.with_name("stage3_quick")
(OUT/"runs").mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

CF = dict(rate=.30, rehide=.30, split=(.5, .2, .3), rows=6000, seeds=[5, 6, 7, 8, 9], M=100, hidden=128, batch=256, steps=2000, lr=1e-3, lr_miss=1e-2,
          K=20, L=1000, L2=10000, ess_min=100, floor=.1, shift=.5, donors=30, audit=[10, 30, 100, 300])
TRUTHS = {"MCAR": 0., "MNAR 0.75": .75, "MNAR 1.5": 1.5, "MNAR 3": 3.}        # slope of the logistic missingness, per SD of the variable
if QUICK: CF.update(rows=700, seeds=[5, 6], steps=20, L=100, L2=200)
print("results go to", OUT, "| device:", DEV, "| CPU cores:", os.cpu_count())
# 2. Download and prepare
def get(url, name):
    p = OUT/name
    if not p.exists(): p.write_bytes(urllib.request.urlopen(url, timeout=180).read())
    return zipfile.ZipFile(p)
uci = lambda path: get(f"https://archive.ics.uci.edu/static/public/{path}.zip", path.split("/")[0]+".zip")
def table(path, file, cols, **kw): return pd.read_csv(io.BytesIO(uci(path).read(file)), **kw).iloc[:, cols]
D0 = {
    "Abalone": table("1/abalone", "abalone.data", slice(1, 9), header=None),
    "Telescope": table("159/magic+gamma+telescope", "magic04.data", slice(0, 10), header=None),
    "Pulsar": table("372/htru2", "HTRU_2.csv", slice(0, 8), header=None),
    "Gas turbine": table("551/gas+turbine+co+and+nox+emission+data+set", "gt_2015.csv", slice(0, 11)),
    "Banknote": table("267/banknote+authentication", "data_banknote_authentication.txt", slice(0, 4), header=None),
    "Protein": table("265/physicochemical+properties+of+protein+tertiary+structure", "CASP.csv", slice(0, 10)),
}
DATA = {k: v.astype(float).drop_duplicates().values for k, v in D0.items()}
for n, X in DATA.items(): print(f"{n:12s} {X.shape}  missing in the source: {int(np.isnan(X).sum())}")
# 3. Missingness, imputers and scores
def make_mask(Z, b, rng, rate):
    if b == 0: return rng.random(Z.shape) < rate
    P = np.column_stack([expit(b*z + brentq(lambda a: expit(b*z+a).mean()-rate, -60, 60)) for z in Z.T]); return rng.random(Z.shape) < P

class Net(nn.Module):
    def __init__(s, d, assume, cf):
        super().__init__(); h, q = cf["hidden"], max(d-1, 1); s.d, s.assume, s.cf = d, assume, cf
        s.enc = nn.Sequential(nn.Linear(2*d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2*q)); s.dec = nn.Sequential(nn.Linear(q, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2*d))
        s.a = nn.Parameter(torch.zeros(d)); s.W = nn.Parameter(torch.zeros(d, d)); s.b = nn.Parameter(torch.full((d,), -1.))
    def miss_logit(s, x): return x @ s.W.T + s.b if s.assume == "linear" else nn.functional.softplus(s.a)*x + s.b
    def sample(s, x, o, K, known):
        # K joint draws with log importance weights. o: 1 = observed. known: 0 = hidden on purpose, so its status says nothing.
        mu, lv = s.enc(torch.cat([x*o, o], 1)).chunk(2, 1); lv = lv.clamp(-8, 4); e = torch.randn((K, *mu.shape), device=x.device)
        z = mu + (.5*lv).exp()*e; m, r = s.dec(z).chunk(2, 2); sd = nn.functional.softplus(r) + s.cf["floor"]
        lw = ((-.5*((x-m)/sd)**2 - sd.log() - .5*math.log(2*math.pi))*o).sum(2) + (-.5*z**2 + .5*e**2 + .5*lv).sum(2); xs = x*o + (m + sd*torch.randn_like(m))*(1-o)
        if s.assume: lw = lw - (nn.functional.softplus((2*o-1)*s.miss_logit(xs))*known).sum(2)
        return xs, lw
def tensors(X): return torch.tensor(np.nan_to_num(X), dtype=torch.float32, device=DEV), torch.tensor(~np.isnan(X), dtype=torch.float32, device=DEV)
class Deep:
    def __init__(s, assume, cf): s.assume, s.cf = assume, cf
    def fit(s, X, seed):
        cf = s.cf; torch.manual_seed(seed); x, o = tensors(X); s.net = Net(X.shape[1], s.assume, cf).to(DEV); miss = [s.net.a, s.net.W, s.net.b]; ids = {id(p) for p in miss}
        opt = torch.optim.Adam([dict(params=[p for p in s.net.parameters() if id(p) not in ids], lr=cf["lr"]), dict(params=miss, lr=cf["lr_miss"])]); n = len(x); bs = min(cf["batch"], n); p = torch.randperm(n, device=DEV); i = 0
        for step in range(cf["steps"]):
            if i + bs > n: p = torch.randperm(n, device=DEV); i = 0
            j = p[i:i+bs]; i += bs; _, lw = s.net.sample(x[j], o[j], cf["K"], torch.ones_like(o[j])); l = -(torch.logsumexp(lw, 0) - math.log(cf["K"])).mean()
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(s.net.parameters(), 100.); opt.step()
        s.loss = l.item(); return s
    @torch.no_grad()
    def draw(s, X, M, on_purpose=None):
        x, o = tensors(X); kn = torch.ones_like(o) if on_purpose is None else torch.tensor(~on_purpose, dtype=torch.float32, device=DEV); out = np.empty((M, *X.shape), np.float32); ess = np.zeros(len(x))
        def go(idx, L, size):
            for i in range(0, len(idx), size):
                j = idx[i:i+size]; t = torch.tensor(j, device=DEV); xs, lw = s.net.sample(x[t], o[t], L, kn[t]); w = torch.softmax(lw, 0); ess[j] = (1/(w**2).sum(0)).cpu().numpy()
                out[:, j] = xs.gather(0, torch.multinomial(w.T, M, replacement=True).T[..., None].expand(-1, -1, s.net.d)).cpu().numpy()
        go(np.arange(len(x)), s.cf["L"], 200); low = np.where(ess < s.cf["ess_min"])[0]
        if len(low): go(low, s.cf["L2"], 20)
        s.ess = ess; return out
class Mice:
    def fit(s, X, seed):
        s.m = IterativeImputer(BayesianRidge(), sample_posterior=True, max_iter=10, random_state=seed)
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); s.m.fit(X)
        return s
    def draw(s, X, M): return np.stack([s.m.transform(X) for _ in range(M)]).astype(np.float32)
class Donors:                                                      # each gap is filled by a random one of the nearest training rows in which that variable is observed
    def fit(s, X, seed): s.X, s.rng = X, np.random.default_rng(seed); return s
    def draw(s, X, M):
        out = np.repeat(X[None].astype(np.float32), M, 0); D = np.nan_to_num(nan_euclidean_distances(X, s.X), nan=1e9)
        for j in range(X.shape[1]):
            r = np.where(np.isnan(X[:, j]))[0]; c = np.where(~np.isnan(s.X[:, j]))[0]
            if len(r): near = c[np.argpartition(D[np.ix_(r, c)], CF["donors"], 1)[:, :CF["donors"]]]; out[:, r, j] = s.X[near[np.arange(len(r)), s.rng.integers(0, CF["donors"], (M, len(r)))], j]
        return out

def score(D, T, m):
    # one row per variable on the cells m: coverage and width of 90% intervals, RMSE of the mean, CRPS. Also CRPS for every cell.
    M = len(D); S = np.sort(D, 0); lo, hi = np.quantile(S, [.05, .95], axis=0, method="weibull"); w = (2*np.arange(1, M+1)-M-1)[:, None, None]; crps = np.abs(D-T).mean(0) - (w*S).sum(0)/(M*(M-1)); mean = D.mean(0)
    return pd.DataFrame([dict(cover=((T[q,j]>=lo[q,j])&(T[q,j]<=hi[q,j])).mean(), width=(hi-lo)[q,j].mean(), rmse=np.sqrt(((mean[q,j]-T[q,j])**2).mean()), crps=crps[q,j].mean()) for j in range(T.shape[1]) for q in [m[:, j]]]), crps

def predicted_gap(s, b=1.5, r=.30):
    # Coverage gap (points) of a model that ignores the reason, for a normal variable whose spread given the others is s (total spread 1). Exact up to the grid.
    s = min(max(s, .03), .999); x = np.linspace(-7, 7, 4001); u = np.linspace(-4, 4, 161); m = u*np.sqrt(1-s*s); a = brentq(lambda a: (norm.pdf(x)*expit(a+b*x)).sum()/norm.pdf(x).sum()-r, -60, 60)
    n = norm.pdf((x[None]-m[:, None])/s); n /= n.sum(1, keepdims=True); pi = expit(a+b*x); p0, p1 = n*(1-pi), n*pi; wt = norm.pdf(u)*p1.sum(1); F0 = np.cumsum(p0/p0.sum(1, keepdims=True), 1); F1 = np.cumsum(p1/p1.sum(1, keepdims=True), 1)
    c = np.array([np.interp(np.interp(.95, F0[i], x), x, F1[i]) - np.interp(np.interp(.05, F0[i], x), x, F1[i]) for i in range(len(m))]); return 90 - 100*(wt*c).sum()/wt.sum()
# 3. Runs
class CCMV:                    # pattern-mixture assumption used by Emputation: missing values behave as in complete rows (Gaussian version)
    def fit(s, X, seed):
        C = X[~np.isnan(X).any(1)]; s.n_complete = len(C); s.mu, s.S = C.mean(0), np.cov(C, rowvar=False) + 1e-6*np.eye(X.shape[1]); s.rng = np.random.default_rng(seed); return s
    def draw(s, X, M):
        out = np.repeat(X[None].astype(np.float32), M, 0); pat = np.isnan(X)
        for key in np.unique(pat, axis=0):
            if not key.any(): continue
            rows = np.where((pat == key).all(1))[0]; u, o = np.where(key)[0], np.where(~key)[0]
            if len(o): B = s.S[np.ix_(u, o)] @ np.linalg.inv(s.S[np.ix_(o, o)]); mean = s.mu[u] + (X[np.ix_(rows, o)]-s.mu[o]) @ B.T; cov = s.S[np.ix_(u, u)] - B @ s.S[np.ix_(o, u)]
            else: mean = np.repeat(s.mu[u][None], len(rows), 0); cov = s.S[np.ix_(u, u)]
            Lc = np.linalg.cholesky(cov + 1e-9*np.eye(len(u))); out[:, rows[:, None], u[None, :]] = (mean[None] + s.rng.standard_normal((M, len(rows), len(u))) @ Lc.T).astype(np.float32)
        return out
NAMES = ["MICE", "MICE shifted", "Donors", "CCMV", "MIWAE", "not-MIWAE high", "not-MIWAE linear"]
def emp_crps(S, y): M = S.shape[1]; return np.abs(S-y[:, None]).mean(1) - (S*((2*np.arange(1, M+1)-M-1)/M**2)).sum(1)      # S sorted draws, one row per cell
def gaps(A, B):   # per row: integral of (F_A-F_B)^2 and of |F_A-F_B| for the two samples' empirical laws
    na, nb = A.shape[1], B.shape[1]; Z = np.concatenate([A, B], 1); o = np.argsort(Z, 1); z = np.take_along_axis(Z, o, 1)
    c = np.cumsum(np.concatenate([np.full(na, 1/na), np.full(nb, -1/nb)])[o], 1)[:, :-1]; dz = np.diff(z, axis=1); return (c**2*dz).sum(1), (np.abs(c)*dz).sum(1)
def run3(nm, X, truth, seed):
    f = OUT/"runs"/f"{nm}_{truth}_{seed}.npz"
    if f.exists(): return
    torch.set_num_threads(1); rng = np.random.default_rng([seed, list(TRUTHS).index(truth), 23]); X = X[rng.permutation(len(X))[:CF["rows"]]]; Z = (X-X.mean(0))/X.std(0); H = make_mask(Z, TRUTHS[truth], rng, CF["rate"])
    n1, n2 = (np.cumsum(CF["split"])[:2]*len(X)).astype(int); tr, ck, te = slice(0, n1), slice(n1, n2), slice(n2, None); Xo = np.where(H, np.nan, X); mu, sd = np.nanmean(Xo[tr], 0), np.nanstd(Xo[tr], 0); T, Zo = (X-mu)/sd, (Xo-mu)/sd
    ex = (rng.random(H[ck].shape) < CF["rehide"]) & ~H[ck]; Zc = np.where(ex, np.nan, Zo[ck]); mt = H[te]; y, yc = T[te][mt], T[ck][ex]; S, check, told = {}, {}, {}
    def keep(name, Dt, Dc, Dk=None):
        S[name] = np.sort(Dt[:, mt].T.astype(np.float64), 1); check[name] = emp_crps(np.sort(Dc[:, ex].T, 1), yc).mean(); told[name] = check[name] if Dk is None else emp_crps(np.sort(Dk[:, ex].T, 1), yc).mean()
    m = Mice().fit(Zo[tr], seed); Dt, Dc = m.draw(Zo[te], CF["M"]), m.draw(Zc, CF["M"]); keep("MICE", Dt, Dc); sh = np.float32(CF["shift"]); keep("MICE shifted", Dt+sh*H[te], Dc+sh*np.isnan(Zc), Dc)
    v = Donors().fit(Zo[tr], seed); keep("Donors", v.draw(Zo[te], CF["M"]), v.draw(Zc, CF["M"]))
    v = CCMV().fit(Zo[tr], seed); keep("CCMV", v.draw(Zo[te], CF["M"]), v.draw(Zc, CF["M"]))
    for name, a in [("MIWAE", None), ("not-MIWAE high", "self+"), ("not-MIWAE linear", "linear")]:
        v = Deep(a, CF).fit(Zo[tr], seed); keep(name, v.draw(Zo[te], CF["M"]), v.draw(Zc, CF["M"]), None if a is None else v.draw(Zc, CF["M"], on_purpose=ex))
    L = np.column_stack([emp_crps(S[n], y) for n in NAMES]); B = np.zeros(len(y))
    for i in range(6):
        for j in range(i+1, 6): B = np.maximum(B, 2*gaps(S[NAMES[i]], S[NAMES[j]])[1])
    G = np.concatenate([S["not-MIWAE high"], S["not-MIWAE linear"]], 1); Dg = np.column_stack([gaps(S[n], G)[0] for n in NAMES])          # surrogate for prediction-powered estimates
    np.savez_compressed(f, L=L.astype(np.float32), B=B.astype(np.float32), Dg=Dg.astype(np.float32), H_high=gaps(S["MIWAE"], S["not-MIWAE high"])[0].astype(np.float32),
                        H_lin=gaps(S["MIWAE"], S["not-MIWAE linear"])[0].astype(np.float32), var=np.where(mt)[1], check=[check[n] for n in NAMES], told=[told[n] for n in NAMES])
