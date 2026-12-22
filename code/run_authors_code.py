
# Needs the authors' files beside it, renamed a_notMIWAE.py, a_trainer.py and a_utils.py, with 'import tensorflow.compat.v1 as tf; tf.disable_v2_behavior()', 'import tf_keras as keras' and np.float changed to float.
# Usage: python run_authors_code.py Banknote 0 100000
# The authors' not-MIWAE code (github.com/nbip/notMIWAE) run on their protocol (task01.py). Changes: TensorFlow 1 calls through compat.v1, np.float, silent progress, other datasets, a seed.
import os,sys,io,json,time,zipfile
os.environ.update(TF_USE_LEGACY_KERAS="1",CUDA_VISIBLE_DEVICES="",TF_CPP_MIN_LOG_LEVEL="3",OMP_NUM_THREADS="1",TF_NUM_INTRAOP_THREADS="1",TF_NUM_INTEROP_THREADS="1")
import numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
import a_notMIWAE as N,a_trainer as T,a_utils as U
import tensorflow.compat.v1 as tf
name,seed,it=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); S4=H+"/"
if name=="Concrete": X=pd.read_excel(io.BytesIO(zipfile.ZipFile(S4+"165.zip").read("Concrete_Data.xls"))).iloc[:,:8]
if name=="Concrete9": X=pd.read_excel(io.BytesIO(zipfile.ZipFile(S4+"165.zip").read("Concrete_Data.xls"))).iloc[:,:9]
if name=="Banknote": X=pd.read_csv(io.BytesIO(zipfile.ZipFile(S4+"267.zip").read("data_banknote_authentication.txt")),header=None).iloc[:,:4]
X=X.astype(float).values; n,d=X.shape; X=(X-X.mean(0))/X.std(0); np.random.seed(seed); X=X[np.random.permutation(n)]
Xn=X.copy(); q=int(d/2); Xn[:,:q][Xn[:,:q]>X[:,:q].mean(0)]=np.nan; Xz=np.nan_to_num(Xn); S=(~np.isnan(Xn)).astype(float)
g=tf.reset_default_graph
def r(*a,**k): g(*a,**k); tf.set_random_seed(seed)
N.tf.reset_default_graph=r
t=time.time(); out=f"/tmp/auth/{name}_{seed}/m"; os.makedirs(out,exist_ok=True)
m=N.notMIWAE(Xn,Xn.copy(),n_latent=d-1,n_samples=20,n_hidden=128,missing_process="selfmasking_known",name=out)
T.train(m,batch_size=16,max_iter=it,name=out)
rm=float(U.not_imputationRMSE(m,X,Xz,Xn,S,10000 if it>1000 else 200)[0]); w,b=m.sess.run([m.W,m.b])
print("RESULT",json.dumps(dict(data=name,seed=seed,iters=it,rmse=rm,W=w.ravel()[:q].round(2).tolist(),b=b.ravel()[:q].round(2).tolist(),sec=time.time()-t)),flush=True)
