import numpy as np
from itertools import combinations_with_replacement as cwr
def _feats(Z, deg):
    n,d = Z.shape; cols=[np.ones(n)]; terms=[()]
    for k in range(1,deg+1):
        for t in cwr(range(d),k):
            cols.append(np.prod(Z[:,list(t)],axis=1)); terms.append(t)
    return np.column_stack(cols), terms
def _grad(Z, terms, coef, sd):
    n,d=Z.shape; G=np.zeros((n,d))
    for c,t in zip(coef,terms):
        if not t: continue
        for i in set(t):
            k=t.count(i); rest=list(t); rest.remove(i)
            G[:,i]+= c*k*np.prod(Z[:,rest],axis=1) if rest else c*k
    return G/sd   # dy/dlog x
def sym_svd(X, y, deg=4, rows=40000, anchors=1500, seed=0):
    rng=np.random.default_rng(seed); n,d=X.shape
    r=np.sort(rng.choice(n,min(n,rows),replace=False)); L=np.log(X[r]); yy=y[r]
    mu,sd=L.mean(0),L.std(0); Z=(L-mu)/sd
    F,terms=_feats(Z,deg); coef,*_=np.linalg.lstsq(F,yy,rcond=None)
    a=rng.choice(len(r),min(len(r),anchors),replace=False)
    G=_grad(Z[a],terms,coef,sd); Y=F[a]@coef
    A=np.c_[G,-Y]; A/=np.linalg.norm(A,axis=1,keepdims=True)
    _,sv,Vt=np.linalg.svd(A,full_matrices=False)
    fit_rmse=float(np.sqrt(np.mean((F@coef-yy)**2))/np.sqrt(np.mean(yy**2)))
    return sv/sv[0], Vt, fit_rmse
