"""One-to-one domain correspondence, retaining unmatched and spatial diagnostics."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def match(fingerprints_a, fingerprints_b, threshold):
    a=np.asarray(fingerprints_a,dtype=float);b=np.asarray(fingerprints_b,dtype=float)
    norm=np.linalg.norm(a,axis=1)[:,None]*np.linalg.norm(b,axis=1)[None,:]
    similarities=np.divide(a@b.T,norm,out=np.zeros((len(a),len(b))),where=norm>0)
    scores=np.where(similarities>=threshold,similarities,-1e6)
    # A dummy column per reference allows unmatched identities without consuming
    # a real candidate needed for a valid correspondence elsewhere.
    scores=np.concatenate([scores,np.zeros((len(a),len(a)))],axis=1)
    rows,cols=linear_sum_assignment(scores,maximize=True)
    return similarities,{int(r):int(c) for r,c in zip(rows,cols) if c<len(b) and similarities[r,c]>=threshold}


def fingerprints(cube,coords,labels):
    ids=np.unique(labels[labels>=0]);counts=np.array([(labels==i).sum() for i in ids])
    sums=np.zeros((len(ids),cube.shape[-1]),dtype=np.float64)
    for start in range(0,len(labels),250_000):
        xy=coords[start:start+250_000]; vals=cube[xy[:,0],xy[:,1]]
        local=labels[start:start+250_000]
        for j,key in enumerate(ids):
            sums[j]+=vals[local==key].sum(0,dtype=np.float64)
    return ids,sums/counts[:,None],counts
