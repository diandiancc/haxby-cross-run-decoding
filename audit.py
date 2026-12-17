"""Independent chronological scoring and an intact-schedule negative control."""
import csv
from pathlib import Path
import numpy as np
from experiment import save,position
from decode import files,blocks,base
D=base/'adaptive'
labels=['bottle','cat','chair','face','house','scissors','scrambledpix','shoe']
with (D/'selection.csv').open() as f:
    chosen={r['run']:int(r['selected']) for r in csv.DictReader(f) if r['model']=='both'}
with (D/'predictions.csv').open() as f:
    expected={(r['run'],r['actual']):r['predicted'] for r in csv.DictReader(f) if r['model']=='both' and r['k']=='adaptive'}
def predict(z,y,q,k):
    # y is available only for training rows. q is in time order.
    x=z.reshape(-1,z.shape[-1])
    hot=np.eye(8)[y.ravel()]
    c=hot.T@x/len(z)
    W=(x-c[y.ravel()])
    f=c.var(0)/((W*W).mean(0)+1e-6)
    idx=np.argpartition(-f,k-1)[:k]
    z=z[:,:,idx]
    z=z-z.mean(1,keepdims=True)
    t=q[:,idx]
    t=t-t.mean(0)
    c=hot.T@z.reshape(-1,k)/len(z)
    R=z.reshape(-1,k)-c[y.ravel()]
    # Use SVD instead of the main implementation's matrix inverse identity.
    _,sing,V=np.linalg.svd(R,full_matrices=False)
    factor=sing**2/(sing**2+np.sum(sing**2)/k)
    delta=(t[:,None,:]-c[None,:,:]).reshape(-1,k)
    dist=(delta**2).sum(1)-((delta@V.T)**2)@factor
    return dist.reshape(8,8).argmin(1)
rows=[]
for s in range(1,7):
    paths=[p for p in files if p.name.startswith(f'sub-{s}_') and p.name.endswith('.gz')]
    y=np.stack([position(p,labels) for p in paths])
    a=np.stack([blocks(p)[0][ix,1] for p,ix in zip(paths,y)])
    a=a[:,:,np.any(a!=0,axis=(0,1))].astype(float)
    rng=np.random.default_rng(90110+s)
    for rep in range(4):
        yy=y if not rep else y[rng.permutation(len(y))]
        hits=0
        for i,p in enumerate(paths):
            train=np.arange(len(y))!=i
            k=chosen[p.name] if not rep else 500
            g=predict(a[train],yy[train],a[i],k)
            if not rep:
                assert all(labels[j]==expected[p.name,labels[l]] for l,j in zip(y[i],g))
            hits+=int((g==yy[i]).sum())
        rows.append([s,rep,'adaptive' if not rep else 'fixed500_shuffled',hits,8*len(y),hits/(8*len(y))])
        print(rows[-1],flush=True)
save(D,'audit','subject repeat model correct total accuracy',rows)
