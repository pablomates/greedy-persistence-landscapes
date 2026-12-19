import numpy as np
from sklearn.linear_model import orthogonal_mp
from tdagreedy import *
rng=np.random.default_rng(0)
D=rng.normal(size=(60,200)); D/=np.linalg.norm(D,axis=0)
X=rng.normal(size=(60,7))
r=greedy(X,D,"OGA",15,record=[15])
ref=orthogonal_mp(D,X,n_nonzero_coefs=15)
print("OGA vs sklearn OMP err diff", np.abs(np.linalg.norm(X-D@ref,axis=0)-r.errors[15]).max(),
      "codes diff", np.abs(r.codes[15].toarray().T-ref).max())
for m in ["PGA","WGA","WCGA","GAFR"]:
    rr=greedy(X,D,m,15,tau=0.7,record=[15]); c=rr.codes[15].toarray().T
    print(m,"monotone",np.all(np.diff(rr.errors,axis=0)<=1e-12) if m!="WGA" else "-", "code-recon consistency",np.abs(np.linalg.norm(X-D@c,axis=0)-rr.errors[15]).max())
# exact A1 case: dictionary containing exact bar tents -> check bounds
grid=np.linspace(0,2,201); dt=grid[1]-grid[0]
bars=[np.sort(rng.uniform(0,2,(rng.integers(1,15),2)),axis=1) for _ in range(50)]
Xs=np.stack([np.sqrt(dt)*aggregate_landscape(b,grid) for b in bars],1)
cols=[np.sqrt(dt)*tent(grid,*p) for b in bars for p in b]; Dd=np.column_stack([c/np.linalg.norm(c) for c in cols if np.linalg.norm(c)>0])
M=np.array([A1_bound(b,grid) for b in bars])
for m in ["OGA","RGA","GAFR","PGA"]:
    rr=greedy(Xs,Dd,m,40,M=M); mm=np.arange(1,41)[:,None]
    bound={"OGA":M/np.sqrt(1+mm),"RGA":2*M/np.sqrt(mm),"GAFR":2*M/np.sqrt(mm),"PGA":M*mm**(-1/6)}[m]
    print(m,"max err/bound",(rr.errors[1:]/bound).max())
for m in ["COGA","CGAFR"]:
    rr=greedy(Xs,Dd,m,40,record=[40]); mm=np.arange(1,41)[:,None]
    c=rr.codes[40].toarray()
    print(m,"max err/(2M/sqrt m)",(rr.errors[1:]/(2*M/np.sqrt(mm))).max(),"min coef",c.min(),"monotone",np.all(np.diff(rr.errors,axis=0)<=1e-12),
          "consistency",np.abs(np.linalg.norm(Xs-Dd@c.T,axis=0)-rr.errors[40]).max())
