"""Descriptive cross-run pattern similarity. Place next to decode.py and experiment.py."""
from itertools import combinations
import numpy as np
from decode import base, files, blocks
from experiment import save, position

def compare(a,order):
    n=len(a)
    x=a.reshape(n*8,-1).astype(float)
    x-=x.mean(axis=1,keepdims=True)
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    r=(x@x.T).reshape(n,8,n,8)
    pos=np.argsort(order,axis=1)
    same=np.eye(8,dtype=bool)
    vals=[]
    for i,j in combinations(range(n),2):
        c=r[i,:,j,:]
        moved=pos[i,:,None]!=pos[j,None,:]
        vals.append([c[same].mean(),c[~same].mean(),c[moved&same].mean(),c[moved&~same].mean()])
    vals=np.asarray(vals)
    assert np.isfinite(vals).all()
    return [len(vals),*vals.mean(0)]

def main():
    rows=[]
    for s in range(1,7):
        paths=[p for p in files if p.name.startswith(f'sub-{s}_') and p.name.endswith('.gz')]
        assert len(paths)==(11 if s==5 else 12)
        pairs=[blocks(p) for p in paths]
        labels=pairs[0][1]
        assert all(l==labels for _,l in pairs)
        order=np.stack([position(p,labels) for p in paths])
        a=np.stack([v[:,1,:] for v,_ in pairs])
        del pairs
        rows.append([s,*compare(a,order)])
        print(rows[-1],flush=True)
    print('Equal weight:',np.mean(np.array(rows)[:,2:],axis=0))
    save(base,'similarity','subject pairs same different same_moved different_moved',rows)
if __name__=='__main__':main()
